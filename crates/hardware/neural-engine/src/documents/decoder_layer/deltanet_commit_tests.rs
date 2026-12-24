use std::time::{SystemTime, UNIX_EPOCH};

use super::{
    DeltaNetCommitScratch, commit_verified_deltanet_chunk_state,
    extract_accepted_convolution_window,
};
use crate::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram, compile_model_to};
use crate::documents::decoder_layer::attention_layer::{
    AttentionLayerWeights, ROTARY_COSINES_NAME, ROTARY_SINES_NAME,
};
use crate::documents::decoder_layer::attention_mixer::AttentionMixerWeights;
use crate::documents::decoder_layer::causal_attention::{CONTEXT_MASK_NAME, MASKED_SCORE};
use crate::documents::decoder_layer::decoder_mlp::DecoderMlpWeights;
use crate::documents::decoder_layer::deltanet_layer::{
    DeltaNetLayerWeights, HIDDEN_STATES_NAME, LAYER_OUTPUTS_NAME, LayerStageOutputs,
};
use crate::documents::decoder_layer::deltanet_mixer::DeltaNetMixerWeights;
use crate::documents::decoder_layer::layer_shape::{
    AttentionMixerShape, DecoderLayerShape, DeltaNetMixerShape,
};
use crate::documents::decoder_layer::residual_scale::ResidualStreamScale;
use crate::documents::decoder_layer::stacked_decoder::{
    StackedAttentionLayer, StackedDecoderLayer, StackedDeltaNetLayer,
};
use crate::documents::decoder_layer::stateful_decoder::{
    ChunkFunctionWithOptions, DRAFT_TAPS_OUTPUT_NAME, DecoderLayerKind, SLOT_START_NAME,
    StatefulChunkInterfaceOptions, StatefulChunkOptions,
    stateful_chunk_function_interface_with_options, stateful_multifunction_chunk_with_options,
};
use crate::documents::gated_delta_layout::GatedDeltaHeads;
use crate::documents::package_layout::write_ml_package;
use crate::documents::vocabulary_head::{
    VocabularyHeadFunctionSpec, VocabularyHeadWeights, vocabulary_head_multifunction_package,
};
use crate::weights::half_precision::{f16_bits_to_f32, f32_slice_to_f16_bits, f32_to_f16_bits};
use crate::weights::shared_lookup_tables::SharedLookupTables;

const ANE_HIDDEN: usize = 512;
const ANE_INTERMEDIATE: usize = 1024;
const ANE_CONTEXT_SLOTS: usize = 128;
const VERIFY_WIDTH: usize = 8;

const ANE_DELTANET_HEADS: GatedDeltaHeads = GatedDeltaHeads {
    head_count: 16,
    key_dimension: 128,
    value_dimension: 128,
};

const ANE_DELTANET_SHAPE: DeltaNetMixerShape = DeltaNetMixerShape {
    heads: ANE_DELTANET_HEADS,
    key_head_count: 16,
    convolution_kernel_width: 4,
    recurrence_chunk_token_count: 8,
};

const ANE_ATTENTION_SHAPE: AttentionMixerShape = AttentionMixerShape {
    query_head_count: 8,
    key_value_head_count: 2,
    head_dimension: 64,
    rotary_dimension: 32,
    context_token_count: ANE_CONTEXT_SLOTS,
};

fn ane_layer_shape(token_count: usize) -> DecoderLayerShape {
    DecoderLayerShape {
        hidden_channels: ANE_HIDDEN,
        intermediate_channels: ANE_INTERMEDIATE,
        rotation_block_size: 64,
        rms_norm_epsilon: 1.0e-6,
        token_count,
    }
}

fn synthetic_tables(
    output_channels: usize,
    input_channels: usize,
    seed: usize,
) -> SharedLookupTables {
    let mut values = Vec::with_capacity(output_channels * input_channels);
    for idx in 0..output_channels * input_channels {
        let code = ((idx.wrapping_mul(37).wrapping_add(seed * 13)) % 3) as f32 - 1.0;
        values.push(0.25 * code);
    }
    SharedLookupTables::from_fp16_weights(
        &f32_slice_to_f16_bits(&values),
        output_channels,
        input_channels,
        output_channels,
    )
    .expect("synthetic ternary tables encode")
}

struct AneTestChunkWeights {
    unit_gains: Vec<f32>,
    hidden_signs: Vec<f32>,
    intermediate_signs: Vec<f32>,
    value_signs: Vec<f32>,
    attn_out_signs: Vec<f32>,
    head_values: Vec<f32>,
    gate_weights: Vec<f32>,
    decay_weights: Vec<f32>,
    conv_weight: Vec<f32>,
    head_norm_gain: Vec<f32>,
    dn_qkvz: Vec<SharedLookupTables>,
    dn_out: Vec<SharedLookupTables>,
    dn_gate_up: Vec<SharedLookupTables>,
    dn_down: Vec<SharedLookupTables>,
    attn_qkv: Vec<SharedLookupTables>,
    attn_out: Vec<SharedLookupTables>,
    attn_gate_up: Vec<SharedLookupTables>,
    attn_down: Vec<SharedLookupTables>,
}

impl AneTestChunkWeights {
    fn new() -> Self {
        let dn_heads = ANE_DELTANET_SHAPE.heads;
        let conv_channels = ANE_DELTANET_SHAPE.convolution_channels();
        let attn_q_gate = ANE_ATTENTION_SHAPE.query_channels() * 2;
        let attn_kv = ANE_ATTENTION_SHAPE.key_value_channels();
        let signs = |len: usize| -> Vec<f32> {
            (0..len)
                .map(|i| if (i * 7 + 3) % 2 == 0 { 1.0 } else { -1.0 })
                .collect()
        };
        let mut gate_weights = Vec::with_capacity(dn_heads.head_count * ANE_HIDDEN);
        let mut decay_weights = Vec::with_capacity(dn_heads.head_count * ANE_HIDDEN);
        for i in 0..dn_heads.head_count * ANE_HIDDEN {
            gate_weights.push(0.05 * (((i % 5) as f32) - 2.0));
            decay_weights.push(0.04 * (((i % 7) as f32) - 3.0));
        }
        let conv_weight = (0..conv_channels * ANE_DELTANET_SHAPE.convolution_kernel_width)
            .map(|i| 0.25 * (((i % 5) as f32) - 1.5))
            .collect();
        Self {
            unit_gains: vec![1.0; ANE_HIDDEN],
            hidden_signs: signs(ANE_HIDDEN),
            intermediate_signs: signs(ANE_INTERMEDIATE),
            value_signs: signs(dn_heads.value_channels()),
            attn_out_signs: signs(ANE_ATTENTION_SHAPE.query_channels()),
            head_values: (0..16).map(|i| -0.15 - 0.03 * (i as f32)).collect(),
            gate_weights,
            decay_weights,
            conv_weight,
            head_norm_gain: vec![1.0; dn_heads.value_dimension],
            dn_qkvz: vec![synthetic_tables(
                conv_channels + dn_heads.value_channels(),
                ANE_HIDDEN,
                1,
            )],
            dn_out: vec![synthetic_tables(ANE_HIDDEN, dn_heads.value_channels(), 2)],
            dn_gate_up: vec![synthetic_tables(2 * ANE_INTERMEDIATE, ANE_HIDDEN, 3)],
            dn_down: vec![synthetic_tables(ANE_HIDDEN, ANE_INTERMEDIATE, 4)],
            attn_qkv: vec![synthetic_tables(attn_q_gate + 2 * attn_kv, ANE_HIDDEN, 5)],
            attn_out: vec![synthetic_tables(
                ANE_HIDDEN,
                ANE_ATTENTION_SHAPE.query_channels(),
                6,
            )],
            attn_gate_up: vec![synthetic_tables(2 * ANE_INTERMEDIATE, ANE_HIDDEN, 7)],
            attn_down: vec![synthetic_tables(ANE_HIDDEN, ANE_INTERMEDIATE, 8)],
        }
    }

    fn stacked_layers(&self) -> Vec<StackedDecoderLayer<'_>> {
        let deltanet = DeltaNetLayerWeights {
            input_norm_gain: &self.unit_gains,
            mixer: DeltaNetMixerWeights {
                query_key_value_and_gate: &self.dn_qkvz,
                update_logit_weight: &self.gate_weights,
                decay_input_weight: &self.decay_weights,
                decay_rate_logarithm: &self.head_values,
                decay_interval_bias: &self.head_values,
                convolution_weight: &self.conv_weight,
                head_norm_gain: &self.head_norm_gain,
                output_projection: &self.dn_out,
                hidden_signs: &self.hidden_signs,
                value_signs: &self.value_signs,
            },
            mlp: DecoderMlpWeights {
                post_mixer_norm_gain: &self.unit_gains,
                gate_and_up: &self.dn_gate_up,
                down: &self.dn_down,
                hidden_signs: &self.hidden_signs,
                intermediate_signs: &self.intermediate_signs,
            },
        };
        let attention = AttentionLayerWeights {
            input_norm_gain: &self.unit_gains,
            mixer: AttentionMixerWeights {
                query_key_value: &self.attn_qkv,
                query_norm_gain: &self.head_norm_gain[..ANE_ATTENTION_SHAPE.head_dimension],
                key_norm_gain: &self.head_norm_gain[..ANE_ATTENTION_SHAPE.head_dimension],
                output_projection: &self.attn_out,
                hidden_signs: &self.hidden_signs,
                attended_signs: &self.attn_out_signs,
            },
            mlp: DecoderMlpWeights {
                post_mixer_norm_gain: &self.unit_gains,
                gate_and_up: &self.attn_gate_up,
                down: &self.attn_down,
                hidden_signs: &self.hidden_signs,
                intermediate_signs: &self.intermediate_signs,
            },
        };
        vec![
            StackedDecoderLayer::DeltaNet(StackedDeltaNetLayer {
                mixer_shape: ANE_DELTANET_SHAPE,
                weights: deltanet,
                publish_recurrence_output: false,
                stage_outputs: LayerStageOutputs::LayerOnly,
            }),
            StackedDecoderLayer::Attention(StackedAttentionLayer {
                mixer_shape: ANE_ATTENTION_SHAPE,
                weights: attention,
            }),
        ]
    }
}

fn cosine_similarity(left: &[f32], right: &[f32]) -> f32 {
    let mut dot = 0.0_f64;
    let mut left_norm = 0.0_f64;
    let mut right_norm = 0.0_f64;
    for (&lhs, &rhs) in left.iter().zip(right.iter()) {
        dot += f64::from(lhs) * f64::from(rhs);
        left_norm += f64::from(lhs) * f64::from(lhs);
        right_norm += f64::from(rhs) * f64::from(rhs);
    }
    (dot / (left_norm.sqrt() * right_norm.sqrt()).max(1e-12)) as f32
}

fn token_column_fp16(token_seed: usize) -> Vec<u16> {
    (0..ANE_HIDDEN)
        .map(|ch| {
            let phase = ((token_seed * 29 + ch * 11) % 31) as f32 / 15.0 - 1.0;
            f32_to_f16_bits(0.5 * phase)
        })
        .collect()
}

fn pack_channel_major(columns: &[Vec<u16>]) -> Vec<u16> {
    let width = columns.len();
    let mut packed = vec![0_u16; ANE_HIDDEN * width];
    for (col_idx, col) in columns.iter().enumerate() {
        for (ch, &bits) in col.iter().enumerate() {
            packed[ch * width + col_idx] = bits;
        }
    }
    packed
}

fn rotary_tables_for_positions(positions: &[usize]) -> (Vec<u16>, Vec<u16>) {
    let pair_count = ANE_ATTENTION_SHAPE.rotary_pair_count();
    let width = positions.len();
    let mut cosines = vec![0_u16; pair_count * width];
    let mut sines = vec![0_u16; pair_count * width];
    for (col, &pos) in positions.iter().enumerate() {
        for pair in 0..pair_count {
            let freq = 10_000.0_f32.powf(-((2 * pair) as f32) / ((2 * pair_count) as f32));
            let angle = (pos as f32) * freq;
            cosines[pair * width + col] = f32_to_f16_bits(angle.cos());
            sines[pair * width + col] = f32_to_f16_bits(angle.sin());
        }
    }
    (cosines, sines)
}

fn context_mask_for_valid_count(valid_slots: usize) -> Vec<u16> {
    let mut mask = vec![f32_to_f16_bits(MASKED_SCORE); ANE_CONTEXT_SLOTS];
    for slot in &mut mask[..valid_slots] {
        *slot = f32_to_f16_bits(0.0);
    }
    mask
}

fn unique_temp_dir(tag: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    std::env::temp_dir().join(format!("astro-{tag}-{nanos}"))
}

#[test]
fn should_extract_exact_convolution_window_for_accepted_prefix() {
    // 2 channels, conv_window=3, verify_width=4 -> seq_stride=7
    let seq: Vec<u16> = (0_u16..14).collect();
    let mut out = vec![0_u16; 6];
    extract_accepted_convolution_window(&seq, 2, 3, 4, 2, &mut out);
    assert_eq!(out, vec![2, 3, 4, 9, 10, 11]);
}

fn build_verify_and_reply_options(
    scale: ResidualStreamScale,
) -> (StatefulChunkOptions, StatefulChunkOptions) {
    let reply_options = StatefulChunkOptions {
        use_convolution_projections: true,
        draft_tap_layer_mask: 0b01,
        residual_scale: scale,
        ..StatefulChunkOptions::default()
    };
    let verify_options = StatefulChunkOptions {
        use_convolution_projections: true,
        defer_deltanet_state_commit: true,
        draft_tap_layer_mask: 0b01,
        residual_scale: scale,
        ..StatefulChunkOptions::default()
    };
    (reply_options, verify_options)
}

fn find_interface<'a>(
    interfaces: &'a crate::documents::mil_multi_function::MultiFunctionInterfaces,
    name: &str,
) -> Option<&'a crate::graph_interface::GraphInterface> {
    interfaces
        .functions()
        .iter()
        .find(|(fn_name, _)| fn_name == name)
        .map(|(_, interface)| interface)
}

#[test]
fn should_match_reconstructed_interfaces_for_verify_commit_and_draft_taps() {
    let weights = AneTestChunkWeights::new();
    let layers = weights.stacked_layers();
    let layer_kinds = [DecoderLayerKind::DeltaNet, DecoderLayerKind::Attention];
    let verify_options = StatefulChunkOptions {
        defer_deltanet_state_commit: true,
        draft_tap_layer_mask: 0b01,
        residual_scale: ResidualStreamScale::new(0.5).expect("scale"),
        ..StatefulChunkOptions::default()
    };
    let reply_options = StatefulChunkOptions {
        draft_tap_layer_mask: 0b01,
        residual_scale: ResidualStreamScale::new(0.5).expect("scale"),
        ..StatefulChunkOptions::default()
    };
    let specs = [
        ChunkFunctionWithOptions {
            name: "reply_1",
            token_count: 1,
            options: reply_options,
        },
        ChunkFunctionWithOptions {
            name: "verify_8",
            token_count: VERIFY_WIDTH,
            options: verify_options,
        },
    ];
    let (interfaces, _package) =
        stateful_multifunction_chunk_with_options(ane_layer_shape(1), &specs, "reply_1", &layers)
            .expect("multifunction chunk with verify builds");

    let expected_verify = stateful_chunk_function_interface_with_options(
        ane_layer_shape(VERIFY_WIDTH),
        ANE_DELTANET_SHAPE,
        ANE_ATTENTION_SHAPE,
        &layer_kinds,
        StatefulChunkInterfaceOptions {
            defer_deltanet_state_commit: true,
            draft_tap_layer_mask: 0b01,
            ..StatefulChunkInterfaceOptions::default()
        },
    )
    .expect("reconstructed verify interface");
    assert_eq!(
        find_interface(&interfaces, "verify_8"),
        Some(&expected_verify)
    );
}

fn load_verified_ane_reply_and_verify_programs(
    temp_dir: &std::path::Path,
) -> (CoreMlGraphProgram, CoreMlGraphProgram) {
    let weights = AneTestChunkWeights::new();
    let layers = weights.stacked_layers();
    let scale = ResidualStreamScale::new(0.5).expect("scale");
    let (reply_options, verify_options) = build_verify_and_reply_options(scale);
    let specs = [
        ChunkFunctionWithOptions {
            name: "reply_1",
            token_count: 1,
            options: reply_options,
        },
        ChunkFunctionWithOptions {
            name: "verify_8",
            token_count: VERIFY_WIDTH,
            options: verify_options,
        },
    ];
    let (interfaces, package) =
        stateful_multifunction_chunk_with_options(ane_layer_shape(1), &specs, "reply_1", &layers)
            .expect("build chunk");
    let package_path = write_ml_package(temp_dir, &package).expect("write mlpackage");
    let compiled_path = temp_dir.join("chunk.mlmodelc");
    compile_model_to(&package_path, &compiled_path).expect("compile mlmodelc");

    let mut reply_program = CoreMlGraphProgram::load_function(
        &compiled_path,
        Some("reply_1"),
        find_interface(&interfaces, "reply_1").unwrap().clone(),
        CoreMlComputeUnits::CpuAndNeuralEngine,
    )
    .expect("load reply_1");
    let mut verify_program = CoreMlGraphProgram::load_function(
        &compiled_path,
        Some("verify_8"),
        find_interface(&interfaces, "verify_8").unwrap().clone(),
        CoreMlComputeUnits::CpuAndNeuralEngine,
    )
    .expect("load verify_8");
    for (name, program) in [
        ("reply_1", &mut reply_program),
        ("verify_8", &mut verify_program),
    ] {
        let report = program.placement_report().expect("placement report");
        assert_eq!(
            report.operations_off_neural_engine().len(),
            0,
            "function {name} had ops off ANE: {report:?}"
        );
    }
    (reply_program, verify_program)
}

struct VerifyParityTokens<'a> {
    prefix: &'a [Vec<u16>],
    accepted: &'a [Vec<u16>],
    junk: &'a [Vec<u16>],
    probe: &'a [u16],
}

fn run_chunk_step(
    program: &mut CoreMlGraphProgram,
    state: &mut crate::core_ml::CoreMlState,
    start_pos: usize,
    hidden_fp16: &[u16],
    width: usize,
) -> Vec<u16> {
    let positions: Vec<usize> = (start_pos..start_pos + width).collect();
    let (cosines, sines) = rotary_tables_for_positions(&positions);
    program
        .write_input(HIDDEN_STATES_NAME, hidden_fp16)
        .expect("write hidden");
    program
        .write_input(ROTARY_COSINES_NAME, &cosines)
        .expect("write cos");
    program
        .write_input(ROTARY_SINES_NAME, &sines)
        .expect("write sin");
    program
        .write_input(CONTEXT_MASK_NAME, &context_mask_for_valid_count(start_pos))
        .expect("write mask");
    program
        .write_int32_input(SLOT_START_NAME, &[start_pos as i32])
        .expect("write slot_start");
    program.predict_with_state(state).expect("run chunk step");
    let mut outputs = vec![0_u16; ANE_HIDDEN * width];
    program
        .read_output(LAYER_OUTPUTS_NAME, &mut outputs)
        .expect("read layer_outputs");
    outputs
}

fn run_verify_8_on_state(
    verify_program: &mut CoreMlGraphProgram,
    state: &mut crate::core_ml::CoreMlState,
    verify_start: usize,
    verify_cols: &[Vec<u16>],
) -> Vec<u16> {
    run_chunk_step(
        verify_program,
        state,
        verify_start,
        &pack_channel_major(verify_cols),
        VERIFY_WIDTH,
    )
}

fn assert_verify_commit_parity_for_accepted_count(
    reply_program: &mut CoreMlGraphProgram,
    verify_program: &mut CoreMlGraphProgram,
    layer_kinds: &[DecoderLayerKind],
    commit_scratch: &mut DeltaNetCommitScratch,
    accepted_count: usize,
    tokens: &VerifyParityTokens<'_>,
) {
    let mut ref_state = reply_program.new_state().expect("ref state");
    let mut ref_step_outputs = Vec::new();
    for (pos, tok) in tokens.prefix.iter().enumerate() {
        run_reply_1(reply_program, &mut ref_state, pos, tok);
    }
    for (offset, tok) in tokens.accepted.iter().take(accepted_count).enumerate() {
        ref_step_outputs.push(run_reply_1(
            reply_program,
            &mut ref_state,
            tokens.prefix.len() + offset,
            tok,
        ));
    }
    let probe_pos = tokens.prefix.len() + accepted_count;
    let ref_probe_out = run_reply_1(reply_program, &mut ref_state, probe_pos, tokens.probe);

    let mut spec_state = reply_program.new_state().expect("spec state");
    for (pos, tok) in tokens.prefix.iter().enumerate() {
        run_reply_1(reply_program, &mut spec_state, pos, tok);
    }
    let verify_cols: Vec<Vec<u16>> = (0..VERIFY_WIDTH)
        .map(|offset| {
            if offset < accepted_count {
                tokens.accepted[offset].clone()
            } else {
                tokens.junk[offset].clone()
            }
        })
        .collect();
    let verify_out_raw = run_verify_8_on_state(
        verify_program,
        &mut spec_state,
        tokens.prefix.len(),
        &verify_cols,
    );
    for (offset, ref_output) in ref_step_outputs.iter().enumerate().take(accepted_count) {
        let spec_col: Vec<f32> = (0..ANE_HIDDEN)
            .map(|ch| f16_bits_to_f32(verify_out_raw[ch * VERIFY_WIDTH + offset]))
            .collect();
        let cos = cosine_similarity(ref_output, &spec_col);
        assert!(
            cos > 0.999,
            "verify_8 col {offset} (accepted={accepted_count}) cos={cos}"
        );
    }

    let mut taps_raw = vec![0_u16; ANE_HIDDEN * VERIFY_WIDTH];
    verify_program
        .read_output(DRAFT_TAPS_OUTPUT_NAME, &mut taps_raw)
        .expect("read draft_taps");
    assert!(taps_raw.iter().all(|&b| f16_bits_to_f32(b).is_finite()));

    commit_verified_deltanet_chunk_state(
        verify_program,
        &mut spec_state,
        ANE_DELTANET_SHAPE,
        layer_kinds,
        VERIFY_WIDTH,
        accepted_count,
        commit_scratch,
    )
    .expect("commit verified deltanet state");
    let spec_probe_out = run_reply_1(reply_program, &mut spec_state, probe_pos, tokens.probe);
    let probe_cos = cosine_similarity(&ref_probe_out, &spec_probe_out);
    assert!(
        probe_cos > 0.999,
        "post-commit probe mismatch for accepted={accepted_count}: cos={probe_cos}"
    );
}

#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "requires macOS Core ML / ANE")]
fn should_match_sequential_reply_1_after_verify_and_algebraic_deltanet_commit_on_ane() {
    if !crate::core_ml::compute_device_report::report_compute_devices().has_neural_engine() {
        return;
    }
    let temp_dir = unique_temp_dir("deltanet-commit");
    let (mut reply_program, mut verify_program) =
        load_verified_ane_reply_and_verify_programs(&temp_dir);
    let layer_kinds = [DecoderLayerKind::DeltaNet, DecoderLayerKind::Attention];
    let mut commit_scratch = DeltaNetCommitScratch::new(ANE_DELTANET_SHAPE, VERIFY_WIDTH);

    let mut check_state = reply_program.new_state().expect("check state");
    for invalid_accepted in [0_usize, VERIFY_WIDTH + 1] {
        assert!(
            commit_verified_deltanet_chunk_state(
                &verify_program,
                &mut check_state,
                ANE_DELTANET_SHAPE,
                &layer_kinds,
                VERIFY_WIDTH,
                invalid_accepted,
                &mut commit_scratch,
            )
            .is_err()
        );
    }

    let prefix_tokens: Vec<Vec<u16>> = (0..3).map(token_column_fp16).collect();
    let accepted_tokens: Vec<Vec<u16>> = (10..18).map(token_column_fp16).collect();
    let junk_tokens: Vec<Vec<u16>> = (100..108).map(token_column_fp16).collect();
    let probe_token = token_column_fp16(250);
    let tokens = VerifyParityTokens {
        prefix: &prefix_tokens,
        accepted: &accepted_tokens,
        junk: &junk_tokens,
        probe: &probe_token,
    };
    for accepted_count in [1_usize, 3, 5, 8] {
        assert_verify_commit_parity_for_accepted_count(
            &mut reply_program,
            &mut verify_program,
            &layer_kinds,
            &mut commit_scratch,
            accepted_count,
            &tokens,
        );
    }

    let _ = std::fs::remove_dir_all(&temp_dir);
}

fn run_reply_1(
    program: &mut CoreMlGraphProgram,
    state: &mut crate::core_ml::CoreMlState,
    position: usize,
    token_fp16: &[u16],
) -> Vec<f32> {
    run_chunk_step(program, state, position, token_fp16, 1)
        .into_iter()
        .map(f16_bits_to_f32)
        .collect()
}

#[test]
#[cfg_attr(not(target_os = "macos"), ignore = "requires macOS Core ML / ANE")]
fn should_compile_multifunction_output_head_with_verify_and_draft_functions_on_ane() {
    if !crate::core_ml::compute_device_report::report_compute_devices().has_neural_engine() {
        return;
    }
    let norm_gain = vec![1.0_f32; ANE_HIDDEN];
    let hidden_signs: Vec<f32> = (0..ANE_HIDDEN)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let slices = vec![
        vec![synthetic_tables(1024, ANE_HIDDEN, 11)],
        vec![synthetic_tables(1024, ANE_HIDDEN, 12)],
    ];
    let head_weights = VocabularyHeadWeights {
        final_norm_gain: &norm_gain,
        hidden_signs: &hidden_signs,
        lexicon_slices: &slices,
    };
    let specs = [
        VocabularyHeadFunctionSpec {
            name: "main",
            token_count: 1,
            apply_final_norm: true,
        },
        VocabularyHeadFunctionSpec {
            name: "verify_8",
            token_count: 8,
            apply_final_norm: true,
        },
        VocabularyHeadFunctionSpec {
            name: "draft_7",
            token_count: 7,
            apply_final_norm: false,
        },
    ];
    let (interfaces, package) = vocabulary_head_multifunction_package(
        ane_layer_shape(1),
        &head_weights,
        &specs,
        "main",
        false,
    )
    .expect("build multifunction output head");
    let temp_dir = unique_temp_dir("multifunction-head");
    let package_path = write_ml_package(&temp_dir, &package).expect("write head package");
    let compiled_path = temp_dir.join("output_head.mlmodelc");
    compile_model_to(&package_path, &compiled_path).expect("compile head");
    for name in ["main", "verify_8", "draft_7"] {
        let mut program = CoreMlGraphProgram::load_function(
            &compiled_path,
            Some(name),
            find_interface(&interfaces, name).unwrap().clone(),
            CoreMlComputeUnits::CpuAndNeuralEngine,
        )
        .expect("load head function");
        let report = program.placement_report().expect("placement report");
        for op in &report.operations {
            assert!(
                op.is_neural_engine_supported,
                "head function {name} op not ANE-supported: {op:?}"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&temp_dir);
}
