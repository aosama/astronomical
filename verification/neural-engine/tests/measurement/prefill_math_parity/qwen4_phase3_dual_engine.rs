//! Phase 3 (#3662) real-checkpoint Qwen4-35B-A3B Dual-Engine Prefill proof on
//! Apple Silicon:
//! 1. Builds, compiles, warm-loads, and placement-verifies (`off_ane == 0`,
//!    `gpu == 0`, loaded slots <= 80 < 90) four multifunction `.mlpackage`
//!    bundles at `T = 512`:
//!    - `shared_expert.mlpackage` (40L FP16, `2,048 -> 512 -> 2,048 + gate`)
//!    - `in_proj_z.mlpackage` (30L PreScaledW8A8 GDN output gate, `2,048 -> 4,096`)
//!    - `attn_in.mlpackage` (40L PreScaledW8A8 heterogeneous: `2,048 -> 12,352`
//!      GDN `[qkv; b; a; z]` + `2,048 -> 9,216` Full-Attn `[q; k; v]`)
//!    - `mixer_out.mlpackage` (40L PreScaledW8A8, `4,096 -> 2,048`)
//! 2. Verifies full 40-layer chained mathematical parity (`T = 512`, coding
//!    fixture) across all candidate dual-engine combinations (`non_finite == 0`,
//!    hidden/logit cosine, 32-position greedy argmax contract).
//! 3. Runs same-sitting A-B-A `4,096`-token prefill benchmarks (with
//!    `fuse_shared_input_projections()` enabled) plus single-token decode
//!    overhead check across GPU-only, `concurrent_overlap`, and
//!    `thermal_offload` combinations.

use std::path::{Path, PathBuf};
use std::time::Instant;

use neural_engine::core_ml::{compile_model_to, system_wired_bytes};
use neural_engine::documents::mixer_out::MixerOutShape;
use neural_engine::documents::package_layout::write_named_ml_package;
use qwen35::Qwen3_5TextModel;
use qwen35::qwen3_5_core::model_math::decoder_layer_weights::{
    Qwen3_5AttentionWeights, Qwen3_5DecoderFeedForwardWeights,
};
use qwen35::qwen3_5_core::neural_engine::neural_engine_attention_in_offload::{
    NeuralEngineAttentionInOffload, NeuralEngineAttnGateOverlap,
};
use qwen35::qwen3_5_core::neural_engine::neural_engine_mixer_out_offload::NeuralEngineMixerOutOffload;
use qwen35::qwen3_5_core::neural_engine::neural_engine_shared_expert_overlap::NeuralEngineSharedExpertOverlap;

use super::qwen4_phase0_model::{
    dequantize_affine_f32, dequantize_projection_f32, encode_coding_fixture_tokens,
    load_qwen4_audit_model,
};
use super::qwen4_phase2_mixer_out::{
    assert_chained_parity_and_report, run_full_40_layer_forward_with_sync,
};
use super::qwen4_phase3_checks::{
    benchmark_all_modes_aba, build_all_phase3_mlpackages, verify_isolated_layer_cosines,
    verify_zero_decode_overhead,
};

pub(super) const BYTES_PER_GIB: f64 = 1_073_741_824.0;
pub(super) const TILE_TOKENS: usize = 512;
const PARITY_TOKEN_COUNT: usize = 512;
const CHUNK_BENCH_TOKEN_COUNT: usize = 4_096;
const TAIL_LOGIT_POSITIONS: usize = 32;

pub(super) struct CompiledPhase3Packages {
    pub(super) hidden_size: usize,
    pub(super) layer_count: usize,
    pub(super) gdn_slot_by_decoder_layer: Vec<Option<usize>>,
    pub(super) all_layer_gate_slots: Vec<Option<usize>>,
    pub(super) gdn_gate_width: usize,
    pub(super) attn_in_output_channels: Vec<usize>,
    pub(super) mixer_in_channels: usize,
    pub(super) shared_expert_compiled: PathBuf,
    pub(super) shared_expert_blob_bytes: usize,
    pub(super) in_proj_z_compiled: PathBuf,
    pub(super) in_proj_z_blob_bytes: usize,
    pub(super) in_proj_z_40l_compiled: PathBuf,
    pub(super) in_proj_z_40l_blob_bytes: usize,
    pub(super) attn_in_compiled: PathBuf,
    pub(super) attn_in_blob_bytes: usize,
    pub(super) mixer_out_compiled: PathBuf,
    pub(super) mixer_out_blob_bytes: usize,
}

#[derive(Clone, Copy)]
pub(super) enum Phase3Mode {
    SharedExpertOnly,
    ConcurrentOverlap,
    ConcurrentOverlap40L,
    MixerOutOnly,
    AttentionInOnly,
    ThermalOffloadDeep,
    AttentionInPlusSharedExpert,
}

impl Phase3Mode {
    pub(super) const ALL: [Self; 7] = [
        Self::SharedExpertOnly,
        Self::ConcurrentOverlap,
        Self::ConcurrentOverlap40L,
        Self::MixerOutOnly,
        Self::AttentionInOnly,
        Self::ThermalOffloadDeep,
        Self::AttentionInPlusSharedExpert,
    ];

    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::SharedExpertOnly => "SharedExpert (40L FP16)",
            Self::ConcurrentOverlap => "ConcurrentOverlap (40L SE + 30L Z)",
            Self::ConcurrentOverlap40L => "ConcurrentOverlap40L (40L SE + 40L Z+q)",
            Self::MixerOutOnly => "MixerOUT (40L PreW8)",
            Self::AttentionInOnly => "AttentionIN (40L PreW8)",
            Self::ThermalOffloadDeep => "ThermalDeep (40L AttnIN + 40L MixOUT)",
            Self::AttentionInPlusSharedExpert => "Hybrid (40L AttnIN + 40L SE)",
        }
    }

    const fn expected_slots(self, layer_count: usize, gdn_count: usize) -> usize {
        match self {
            Self::SharedExpertOnly | Self::MixerOutOnly | Self::AttentionInOnly => layer_count,
            Self::ConcurrentOverlap => layer_count + gdn_count,
            Self::ConcurrentOverlap40L
            | Self::ThermalOffloadDeep
            | Self::AttentionInPlusSharedExpert => layer_count * 2,
        }
    }
}

pub(super) fn run_qwen4_phase3_dual_engine_proof(scratch_directory: &Path) {
    let mut loaded = load_qwen4_audit_model();
    let layer_count = loaded.model.config.layer_count() as usize;
    eprintln!(
        "[qwen4-phase3] Loaded Qwen4 ({layer_count}L, hidden={}) for Dual-Engine #3662 proof",
        loaded.model.config.hidden_size()
    );
    let packages = build_and_compile_all_packages(&loaded.model, scratch_directory);
    let parity_tokens = encode_coding_fixture_tokens(&loaded.tokenizer, PARITY_TOKEN_COUNT);
    verify_isolated_layer_cosines(&loaded.model, &packages, &parity_tokens);
    let (gpu_hidden, gpu_logits, vocab_size, gpu_parity_ms) = run_full_40_layer_forward_with_sync(
        &loaded.model,
        &parity_tokens,
        TAIL_LOGIT_POSITIONS,
        false,
    );
    eprintln!(
        "[qwen4-phase3] GPU reference (T={PARITY_TOKEN_COUNT}): {gpu_parity_ms:.1} ms ({:.1} tok/s)",
        PARITY_TOKEN_COUNT as f64 / (gpu_parity_ms / 1_000.0)
    );
    for mode in Phase3Mode::ALL {
        verify_mode_chained_parity(
            &mut loaded.model,
            &packages,
            mode,
            &parity_tokens,
            &gpu_hidden,
            &gpu_logits,
            vocab_size,
            true,
        );
    }
    let _ = loaded.model.fuse_shared_input_projections();
    // Re-verify 40-layer de-interleaved zero-copy prefix + GATE_COL_OFFSET=-1 parity after fusion.
    verify_mode_chained_parity(
        &mut loaded.model,
        &packages,
        Phase3Mode::ConcurrentOverlap40L,
        &parity_tokens,
        &gpu_hidden,
        &gpu_logits,
        vocab_size,
        false,
    );
    let bench_tokens = encode_coding_fixture_tokens(&loaded.tokenizer, CHUNK_BENCH_TOKEN_COUNT);
    benchmark_all_modes_aba(&mut loaded.model, &packages, &bench_tokens);
    verify_zero_decode_overhead(&mut loaded.model, &packages, &bench_tokens[..64]);
}

pub(super) struct ExtractedPhase3Weights {
    pub(super) layer_count: usize,
    pub(super) hidden_size: usize,
    pub(super) shared_inter: usize,
    pub(super) se_gates: Vec<Vec<f32>>,
    pub(super) se_ups: Vec<Vec<f32>>,
    pub(super) se_downs: Vec<Vec<f32>>,
    pub(super) se_out_gates: Vec<Vec<f32>>,
    pub(super) gdn_slot_by_decoder_layer: Vec<Option<usize>>,
    pub(super) in_proj_z_weights: Vec<Vec<f32>>,
    pub(super) all_layer_gate_weights: Vec<Vec<f32>>,
    pub(super) gdn_gate_width: usize,
    pub(super) attn_in_weights: Vec<Vec<f32>>,
    pub(super) attn_in_output_channels: Vec<usize>,
    pub(super) mixer_out_weights: Vec<Vec<f32>>,
    pub(super) mixer_in_channels: usize,
}

fn extract_phase3_weights(model: &Qwen3_5TextModel) -> ExtractedPhase3Weights {
    let layer_count = model.config.layer_count() as usize;
    let hidden_size = model.config.hidden_size() as usize;
    let shared_inter = model.config.shared_expert_intermediate_size() as usize;
    let mut extracted = ExtractedPhase3Weights {
        layer_count,
        hidden_size,
        shared_inter,
        se_gates: Vec::with_capacity(layer_count),
        se_ups: Vec::with_capacity(layer_count),
        se_downs: Vec::with_capacity(layer_count),
        se_out_gates: Vec::with_capacity(layer_count),
        gdn_slot_by_decoder_layer: vec![None; layer_count],
        in_proj_z_weights: Vec::new(),
        all_layer_gate_weights: Vec::with_capacity(layer_count),
        gdn_gate_width: 0,
        attn_in_weights: Vec::with_capacity(layer_count),
        attn_in_output_channels: Vec::with_capacity(layer_count),
        mixer_out_weights: Vec::with_capacity(layer_count),
        mixer_in_channels: 0,
    };
    for layer_index in 0..layer_count {
        append_layer_phase3_weights(model, layer_index, &mut extracted);
    }
    extracted
}

fn append_layer_phase3_weights(
    model: &Qwen3_5TextModel,
    layer_index: usize,
    out: &mut ExtractedPhase3Weights,
) {
    let guard = model
        .forward_layer_weights(layer_index)
        .expect("layer weights");
    let layer = guard.decoder_layer_weights();
    let Qwen3_5DecoderFeedForwardWeights::MixtureOfExperts(moe) = &layer.mlp_weights else {
        panic!("expected MoE layer {layer_index}");
    };
    out.se_gates
        .push(dequantize_affine_f32(model.runtime(), &moe.shared_expert_gate_projection).0);
    out.se_ups
        .push(dequantize_affine_f32(model.runtime(), &moe.shared_expert_up_projection).0);
    out.se_downs
        .push(dequantize_affine_f32(model.runtime(), &moe.shared_expert_down_projection).0);
    out.se_out_gates
        .push(dequantize_affine_f32(model.runtime(), &moe.shared_expert_output_gate_projection).0);
    match &layer.attention_weights {
        Qwen3_5AttentionWeights::Linear(linear) => {
            let (qkv, qkv_out, _) = dequantize_projection_f32(
                model.runtime(),
                &linear.input_queries_keys_values_projection,
            );
            let (b, b_out, _) =
                dequantize_projection_f32(model.runtime(), &linear.update_rate_projection);
            let (a, a_out, _) =
                dequantize_projection_f32(model.runtime(), &linear.decay_interval_projection);
            let (z, z_out, _) =
                dequantize_projection_f32(model.runtime(), &linear.output_gate_projection);
            let (out_w, _, out_in) =
                dequantize_projection_f32(model.runtime(), &linear.output_projection);
            out.mixer_in_channels = out_in;
            out.mixer_out_weights.push(out_w);
            out.gdn_gate_width = z_out;
            out.gdn_slot_by_decoder_layer[layer_index] = Some(out.in_proj_z_weights.len());
            out.in_proj_z_weights.push(z.clone());
            out.all_layer_gate_weights.push(z.clone());
            out.attn_in_output_channels
                .push(qkv_out + b_out + a_out + z_out);
            out.attn_in_weights.push([qkv, b, a, z].concat());
        }
        Qwen3_5AttentionWeights::Full(full) => {
            let (q, q_out, q_in) =
                dequantize_projection_f32(model.runtime(), &full.query_projection);
            let (k, k_out, _) = dequantize_projection_f32(model.runtime(), &full.key_projection);
            let (v, v_out, _) = dequantize_projection_f32(model.runtime(), &full.value_projection);
            let (out_w, _, out_in) =
                dequantize_projection_f32(model.runtime(), &full.output_projection);
            out.mixer_in_channels = out_in;
            out.mixer_out_weights.push(out_w);
            let head_dim = model.config.head_dimension() as usize;
            let q_heads = q_out / (2 * head_dim);
            let mut q_gate = Vec::with_capacity((q_out / 2) * q_in);
            for head in 0..q_heads {
                let row_start = head * 2 * head_dim + head_dim;
                q_gate.extend_from_slice(&q[row_start * q_in..(row_start + head_dim) * q_in]);
            }
            out.all_layer_gate_weights.push(q_gate);
            out.attn_in_output_channels.push(q_out + k_out + v_out);
            out.attn_in_weights.push([q, k, v].concat());
        }
    }
}

fn build_and_compile_all_packages(
    model: &Qwen3_5TextModel,
    scratch: &Path,
) -> CompiledPhase3Packages {
    let w = extract_phase3_weights(model);
    let (se_pkg, z_pkg, z40_pkg, attn_in_pkg, mixer_pkg) = build_all_phase3_mlpackages(&w);
    let (shared_expert_compiled, shared_expert_blob_bytes) =
        write_and_compile(scratch, "shared_expert", &se_pkg);
    let (in_proj_z_compiled, in_proj_z_blob_bytes) =
        write_and_compile(scratch, "in_proj_z", &z_pkg);
    let (in_proj_z_40l_compiled, in_proj_z_40l_blob_bytes) =
        write_and_compile(scratch, "in_proj_z_40l", &z40_pkg);
    let (attn_in_compiled, attn_in_blob_bytes) =
        write_and_compile(scratch, "attn_in", &attn_in_pkg);
    let (mixer_out_compiled, mixer_out_blob_bytes) =
        write_and_compile(scratch, "mixer_out", &mixer_pkg);

    CompiledPhase3Packages {
        hidden_size: w.hidden_size,
        layer_count: w.layer_count,
        gdn_slot_by_decoder_layer: w.gdn_slot_by_decoder_layer,
        all_layer_gate_slots: (0..w.layer_count).map(Some).collect(),
        gdn_gate_width: w.gdn_gate_width,
        attn_in_output_channels: w.attn_in_output_channels,
        mixer_in_channels: w.mixer_in_channels,
        shared_expert_compiled,
        shared_expert_blob_bytes,
        in_proj_z_compiled,
        in_proj_z_blob_bytes,
        in_proj_z_40l_compiled,
        in_proj_z_40l_blob_bytes,
        attn_in_compiled,
        attn_in_blob_bytes,
        mixer_out_compiled,
        mixer_out_blob_bytes,
    }
}

fn write_and_compile(
    scratch: &Path,
    stem: &str,
    contents: &neural_engine::documents::package_layout::MlProgramPackageContents,
) -> (PathBuf, usize) {
    let blob_bytes = contents.weight_blob_file.len();
    let pkg_path = write_named_ml_package(scratch, stem, contents).expect("write package");
    let compiled_path = scratch.join(format!("{stem}.mlmodelc"));
    let started = Instant::now();
    compile_model_to(&pkg_path, &compiled_path).expect("compile package");
    eprintln!(
        "[qwen4-phase3] Compiled {stem}: blob={:.3} GB | cold_compile={:.2}s",
        blob_bytes as f64 / BYTES_PER_GIB,
        started.elapsed().as_secs_f64(),
    );
    (compiled_path, blob_bytes)
}

pub(super) fn attach_mode(
    model: &mut Qwen3_5TextModel,
    packages: &CompiledPhase3Packages,
    mode: Phase3Mode,
    verify_placement: bool,
) -> f64 {
    detach_all_ane_prefill_engines(model);
    let wired_before = system_wired_bytes() as i64;
    let started = Instant::now();
    let gdn_count = packages
        .gdn_slot_by_decoder_layer
        .iter()
        .filter(|s| s.is_some())
        .count();
    let expected_slots = mode.expected_slots(packages.layer_count, gdn_count);
    assert!(
        expected_slots < 90,
        "slot budget violated: {expected_slots} >= 90"
    );
    let (total_off_ane, total_gpu_layers);

    match mode {
        Phase3Mode::SharedExpertOnly => {
            let (se, off, gpu) = load_shared_expert(model, packages, verify_placement);
            (total_off_ane, total_gpu_layers) = (off, gpu);
            model
                .base
                .optional_accelerators
                .shared_expert_overlap_engine = Some(Box::new(se));
        }
        Phase3Mode::ConcurrentOverlap | Phase3Mode::ConcurrentOverlap40L => {
            let (se, off_se, gpu_se) = load_shared_expert(model, packages, false);
            let (z, off_z, gpu_z) = if matches!(mode, Phase3Mode::ConcurrentOverlap40L) {
                load_in_proj_z_40l(model, packages, verify_placement)
            } else {
                load_in_proj_z(model, packages, verify_placement)
            };
            (total_off_ane, total_gpu_layers) = (off_se + off_z, gpu_se + gpu_z);
            model
                .base
                .optional_accelerators
                .shared_expert_overlap_engine = Some(Box::new(se));
            model.base.optional_accelerators.attention_in_engine = Some(Box::new(z));
        }
        Phase3Mode::MixerOutOnly => {
            let (mix, off, gpu) = load_mixer_out(model, packages, verify_placement);
            (total_off_ane, total_gpu_layers) = (off, gpu);
            model.base.optional_accelerators.mixer_out_engine = Some(Box::new(mix));
        }
        Phase3Mode::AttentionInOnly => {
            let (attn, off, gpu) = load_attn_in(model, packages, verify_placement);
            (total_off_ane, total_gpu_layers) = (off, gpu);
            model.base.optional_accelerators.attention_in_engine = Some(Box::new(attn));
        }
        Phase3Mode::ThermalOffloadDeep => {
            let (attn, off_a, gpu_a) = load_attn_in(model, packages, false);
            let (mix, off_m, gpu_m) = load_mixer_out(model, packages, false);
            (total_off_ane, total_gpu_layers) = (off_a + off_m, gpu_a + gpu_m);
            model.base.optional_accelerators.attention_in_engine = Some(Box::new(attn));
            model.base.optional_accelerators.mixer_out_engine = Some(Box::new(mix));
        }
        Phase3Mode::AttentionInPlusSharedExpert => {
            let (attn, off_a, gpu_a) = load_attn_in(model, packages, false);
            let (se, off_se, gpu_se) = load_shared_expert(model, packages, false);
            (total_off_ane, total_gpu_layers) = (off_a + off_se, gpu_a + gpu_se);
            model.base.optional_accelerators.attention_in_engine = Some(Box::new(attn));
            model
                .base
                .optional_accelerators
                .shared_expert_overlap_engine = Some(Box::new(se));
        }
    }
    let load_seconds = started.elapsed().as_secs_f64();
    let wired_delta = system_wired_bytes() as i64 - wired_before;
    eprintln!(
        "[qwen4-phase3] Loaded {}: slots={expected_slots} | warm_load={load_seconds:.2}s | wired_delta={:+.3} GB | off_ane={total_off_ane} | gpu={total_gpu_layers}",
        mode.label(),
        wired_delta as f64 / BYTES_PER_GIB,
    );
    assert_eq!(total_off_ane, 0, "fail-closed: all ops must run on ANE");
    assert_eq!(total_gpu_layers, 0, "fail-closed: zero GPU ops allowed");
    load_seconds
}

fn verify_slot_range<F>(count: usize, verify_placement: bool, mut check: F) -> (usize, usize)
where
    F: FnMut(usize) -> Result<(usize, bool), String>,
{
    if !verify_placement {
        return (0, 0);
    }
    let (mut off, mut gpu) = (0, 0);
    for idx in 0..count {
        let (o, g) = check(idx).expect("verify ANE placement");
        off += o;
        gpu += usize::from(g);
    }
    (off, gpu)
}

pub(super) fn load_shared_expert(
    model: &Qwen3_5TextModel,
    packages: &CompiledPhase3Packages,
    verify_placement: bool,
) -> (NeuralEngineSharedExpertOverlap, usize, usize) {
    let se = NeuralEngineSharedExpertOverlap::open_compiled(
        model.runtime(),
        packages.shared_expert_compiled.clone(),
        packages.hidden_size,
        TILE_TOKENS,
        packages.layer_count,
        true,
    )
    .expect("open shared_expert");
    se.load_all_layers().expect("load shared_expert");
    let (off, gpu) = verify_slot_range(packages.layer_count, verify_placement, |idx| {
        se.verify_layer_placement(idx)
    });
    (se, off, gpu)
}

pub(super) fn load_in_proj_z(
    model: &Qwen3_5TextModel,
    packages: &CompiledPhase3Packages,
    verify_placement: bool,
) -> (NeuralEngineAttnGateOverlap, usize, usize) {
    load_gate_engine(
        model,
        &packages.in_proj_z_compiled,
        packages,
        &packages.gdn_slot_by_decoder_layer,
        verify_placement,
    )
}

pub(super) fn load_in_proj_z_40l(
    model: &Qwen3_5TextModel,
    packages: &CompiledPhase3Packages,
    verify_placement: bool,
) -> (NeuralEngineAttnGateOverlap, usize, usize) {
    load_gate_engine(
        model,
        &packages.in_proj_z_40l_compiled,
        packages,
        &packages.all_layer_gate_slots,
        verify_placement,
    )
}

fn load_gate_engine(
    model: &Qwen3_5TextModel,
    compiled_path: &Path,
    packages: &CompiledPhase3Packages,
    slot_map: &[Option<usize>],
    verify_placement: bool,
) -> (NeuralEngineAttnGateOverlap, usize, usize) {
    let z = NeuralEngineAttnGateOverlap::open_compiled(
        model.runtime(),
        compiled_path.to_path_buf(),
        packages.hidden_size,
        packages.gdn_gate_width,
        TILE_TOKENS,
        slot_map.to_vec(),
        true,
        true,
    )
    .expect("open in_proj_z");
    z.load_all_layers().expect("load in_proj_z");
    let slot_count = slot_map.iter().filter(|s| s.is_some()).count();
    let (off, gpu) = verify_slot_range(slot_count, verify_placement, |slot| {
        z.verify_gdn_slot_placement(slot)
    });
    (z, off, gpu)
}

pub(super) fn load_attn_in(
    model: &Qwen3_5TextModel,
    packages: &CompiledPhase3Packages,
    verify_placement: bool,
) -> (NeuralEngineAttentionInOffload, usize, usize) {
    let attn = NeuralEngineAttentionInOffload::open_compiled(
        model.runtime(),
        packages.attn_in_compiled.clone(),
        packages.hidden_size,
        TILE_TOKENS,
        packages.attn_in_output_channels.clone(),
        true,
        true,
    )
    .expect("open attn_in");
    attn.load_all_layers().expect("load attn_in");
    let (off, gpu) = verify_slot_range(packages.layer_count, verify_placement, |idx| {
        attn.verify_layer_placement(idx)
    });
    (attn, off, gpu)
}

fn load_mixer_out(
    model: &Qwen3_5TextModel,
    packages: &CompiledPhase3Packages,
    verify_placement: bool,
) -> (NeuralEngineMixerOutOffload, usize, usize) {
    let mix = NeuralEngineMixerOutOffload::open_compiled(
        model.runtime(),
        packages.mixer_out_compiled.clone(),
        MixerOutShape::new(
            packages.mixer_in_channels,
            packages.hidden_size,
            TILE_TOKENS,
        ),
        packages.layer_count,
        true,
        true,
    )
    .expect("open mixer_out");
    mix.load_all_layers().expect("load mixer_out");
    let (off, gpu) = verify_slot_range(packages.layer_count, verify_placement, |idx| {
        mix.verify_layer_placement(idx)
    });
    (mix, off, gpu)
}

pub(super) fn detach_all_ane_prefill_engines(model: &mut Qwen3_5TextModel) {
    model.base.optional_accelerators.mixer_out_engine = None;
    model
        .base
        .optional_accelerators
        .shared_expert_overlap_engine = None;
    model.base.optional_accelerators.attention_in_engine = None;
}

#[allow(clippy::too_many_arguments)]
fn verify_mode_chained_parity(
    model: &mut Qwen3_5TextModel,
    packages: &CompiledPhase3Packages,
    mode: Phase3Mode,
    parity_tokens: &[u32],
    gpu_hidden: &[f32],
    gpu_logits: &[f32],
    vocab_size: usize,
    verify_placement: bool,
) {
    let load_seconds = attach_mode(model, packages, mode, verify_placement);
    let (ane_hidden, ane_logits, _, wall_ms) =
        run_full_40_layer_forward_with_sync(model, parity_tokens, TAIL_LOGIT_POSITIONS, false);
    let (ane_predict_ms, invocations) = summarize_and_assert_invocations(model, packages, mode);
    detach_all_ane_prefill_engines(model);

    eprintln!(
        "[qwen4-phase3] PARITY {}: wall={wall_ms:.1} ms | invocations={invocations} | ane_predict={ane_predict_ms:.2} ms",
        mode.label(),
    );
    assert_chained_parity_and_report(
        gpu_hidden,
        gpu_logits,
        &ane_hidden,
        &ane_logits,
        vocab_size,
        ane_predict_ms,
        load_seconds,
    );
}

fn summarize_and_assert_invocations(
    model: &Qwen3_5TextModel,
    packages: &CompiledPhase3Packages,
    mode: Phase3Mode,
) -> (f64, u64) {
    let se_t = model
        .base
        .optional_accelerators
        .shared_expert_overlap_engine
        .as_ref()
        .map(|e| e.telemetry_snapshot());
    let attn_t = model
        .base
        .optional_accelerators
        .attention_in_engine
        .as_ref()
        .map(|e| e.telemetry_snapshot());
    let mix_t = model
        .base
        .optional_accelerators
        .mixer_out_engine
        .as_ref()
        .map(|e| e.telemetry_snapshot());
    let gdn_count = packages
        .gdn_slot_by_decoder_layer
        .iter()
        .filter(|s| s.is_some())
        .count() as u64;
    let l = packages.layer_count as u64;
    match mode {
        Phase3Mode::SharedExpertOnly => assert_eq!(se_t.unwrap().offloaded_layer_invocations, l),
        Phase3Mode::ConcurrentOverlap => {
            assert_eq!(se_t.unwrap().offloaded_layer_invocations, l);
            assert_eq!(attn_t.unwrap().offloaded_layer_invocations, gdn_count);
        }
        Phase3Mode::ConcurrentOverlap40L => {
            assert_eq!(se_t.unwrap().offloaded_layer_invocations, l);
            assert_eq!(attn_t.unwrap().offloaded_layer_invocations, l);
        }
        Phase3Mode::MixerOutOnly => assert_eq!(mix_t.unwrap().offloaded_layer_invocations, l),
        Phase3Mode::AttentionInOnly => assert_eq!(attn_t.unwrap().offloaded_layer_invocations, l),
        Phase3Mode::ThermalOffloadDeep => {
            assert_eq!(attn_t.unwrap().offloaded_layer_invocations, l);
            assert_eq!(mix_t.unwrap().offloaded_layer_invocations, l);
        }
        Phase3Mode::AttentionInPlusSharedExpert => {
            assert_eq!(attn_t.unwrap().offloaded_layer_invocations, l);
            assert_eq!(se_t.unwrap().offloaded_layer_invocations, l);
        }
    }
    let predict_us = se_t.map_or(0, |t| t.total_ane_predict_microseconds)
        + attn_t.map_or(0, |t| t.total_ane_predict_microseconds)
        + mix_t.map_or(0, |t| t.total_ane_predict_microseconds);
    let invocations = se_t.map_or(0, |t| t.offloaded_layer_invocations)
        + attn_t.map_or(0, |t| t.offloaded_layer_invocations)
        + mix_t.map_or(0, |t| t.offloaded_layer_invocations);
    (predict_us as f64 / 1_000.0, invocations)
}
