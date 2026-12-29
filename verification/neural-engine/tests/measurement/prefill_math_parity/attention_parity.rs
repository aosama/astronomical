//! Family 1: Weightless Causal Scaled Dot-Product Attention (SDPA) on ANE vs MLX GPU.
//!
//! Tests both CoreML8's native `scaled_dot_product_attention` MIL op and
//! manual channel-major GQA (`causal_attention::attended_values`) across
//! self-prefill (`L = S`) and chunk-over-KV-context (`L < S`) shapes matching
//! Astronomical's Qwen3.5 / Qwen4 / Bonsai full-attention layers.

use std::path::Path;
use std::time::Duration;

use mlx_bridge::{MlxArray, MlxDtype};
use neural_engine::documents::decoder_layer::causal_attention::{
    AttentionContext, AttentionOperands, MASKED_SCORE, attended_values,
};
use neural_engine::documents::decoder_layer::layer_shape::AttentionMixerShape;
use neural_engine::documents::mil_graph::{GraphValue, MilGraph};
use neural_engine::graph_interface::GraphFeature;
use neural_engine::mlx_hand_off::write_graph_input_fp16;
use neural_engine::weights::half_precision::f32_slice_to_f16_bits;
use runtime_integration::MlxRuntime;

use super::parity_harness::{
    self as harness, ParityBenchmarkRow, compare_mlx_against_reference,
    materialize_contiguous_fp16_2d,
};
use crate::support::graph_program_loading::loaded_on_the_neural_engine;
use crate::support::mlx_projection::upload;

const COMPILE_BUDGET: Duration = Duration::from_secs(30);

#[derive(Clone, Copy)]
struct AttentionCase {
    label: &'static str,
    query_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    query_tokens: usize,
    total_key_tokens: usize,
}

const ATTENTION_CASES: [AttentionCase; 7] = [
    AttentionCase {
        label: "GQA 16x4 D128 L512 S512",
        query_heads: 16,
        kv_heads: 4,
        head_dim: 128,
        query_tokens: 512,
        total_key_tokens: 512,
    },
    AttentionCase {
        label: "GQA 16x4 D128 L2048 S2048",
        query_heads: 16,
        kv_heads: 4,
        head_dim: 128,
        query_tokens: 2048,
        total_key_tokens: 2048,
    },
    AttentionCase {
        label: "GQA 16x4 D256 L512 S512 (Qwen9B/35B)",
        query_heads: 16,
        kv_heads: 4,
        head_dim: 256,
        query_tokens: 512,
        total_key_tokens: 512,
    },
    AttentionCase {
        label: "GQA 16x4 D256 L2048 S2048 (Qwen9B/35B)",
        query_heads: 16,
        kv_heads: 4,
        head_dim: 256,
        query_tokens: 2048,
        total_key_tokens: 2048,
    },
    AttentionCase {
        label: "GQA 16x4 D256 L512 S4096 (ctx 4K)",
        query_heads: 16,
        kv_heads: 4,
        head_dim: 256,
        query_tokens: 512,
        total_key_tokens: 4096,
    },
    AttentionCase {
        label: "GQA 16x4 D256 L512 S8192 (ctx 8K)",
        query_heads: 16,
        kv_heads: 4,
        head_dim: 256,
        query_tokens: 512,
        total_key_tokens: 8192,
    },
    AttentionCase {
        label: "GQA 24x4 D256 L512 S4096 (27B ctx 4K)",
        query_heads: 24,
        kv_heads: 4,
        head_dim: 256,
        query_tokens: 512,
        total_key_tokens: 4096,
    },
];

pub(super) fn measure_attention_family(
    runtime: &MlxRuntime,
    directory: &Path,
) -> Vec<ParityBenchmarkRow> {
    let mut rows = Vec::new();
    for case in ATTENTION_CASES {
        rows.push(measure_coreml8_sdpa_case(runtime, directory, case));
        if case.total_key_tokens <= 4096 && case.query_tokens <= 512 {
            rows.push(measure_manual_gqa_case(runtime, directory, case));
        }
    }
    rows
}

fn build_causal_mask_bits(query_tokens: usize, total_key_tokens: usize) -> Vec<u16> {
    let prefix_tokens = total_key_tokens - query_tokens;
    let mut mask_f32 = vec![0.0_f32; query_tokens * total_key_tokens];
    for query_index in 0..query_tokens {
        let max_allowed_key = prefix_tokens + query_index;
        for key_index in (max_allowed_key + 1)..total_key_tokens {
            mask_f32[query_index * total_key_tokens + key_index] = MASKED_SCORE;
        }
    }
    f32_slice_to_f16_bits(&mask_f32)
}

fn expand_kv_heads_for_sdpa(
    graph: &mut MilGraph,
    kv_bhsd: &GraphValue,
    kv_heads: usize,
    queries_per_group: usize,
) -> GraphValue {
    if queries_per_group == 1 {
        return kv_bhsd.clone();
    }
    let mut repeated_heads = Vec::with_capacity(kv_heads * queries_per_group);
    for kv_head_index in 0..kv_heads {
        let single_head = graph
            .slice_axis(kv_bhsd, 1, kv_head_index, 1)
            .expect("slice kv head");
        for _ in 0..queries_per_group {
            repeated_heads.push(single_head.clone());
        }
    }
    let head_refs: Vec<&GraphValue> = repeated_heads.iter().collect();
    graph
        .concat(&head_refs, 1)
        .expect("concat expanded kv heads")
}

fn build_coreml8_sdpa_graph(case: AttentionCase) -> MilGraph {
    let mut graph = MilGraph::new();
    let q_in = graph.input(
        GraphFeature::new(
            "queries",
            case.query_heads * case.head_dim,
            case.query_tokens,
        )
        .expect("valid q feature"),
    );
    let k_in = graph.input(
        GraphFeature::new("keys", case.kv_heads * case.head_dim, case.total_key_tokens)
            .expect("valid k feature"),
    );
    let v_in = graph.input(
        GraphFeature::new(
            "values",
            case.kv_heads * case.head_dim,
            case.total_key_tokens,
        )
        .expect("valid v feature"),
    );
    // Input surfaces are [1, H*D, 1, T]; reshape to [1, H, D, T] then transpose to [1, H, T, D].
    let q_bhd = graph
        .reshape(
            &q_in,
            &[1, case.query_heads, case.head_dim, case.query_tokens],
        )
        .expect("q reshape");
    let q_bhsd = graph.transpose(&q_bhd, &[0, 1, 3, 2]).expect("q transpose");
    let k_bhd = graph
        .reshape(
            &k_in,
            &[1, case.kv_heads, case.head_dim, case.total_key_tokens],
        )
        .expect("k reshape");
    let k_bhsd = graph.transpose(&k_bhd, &[0, 1, 3, 2]).expect("k transpose");
    let v_bhd = graph
        .reshape(
            &v_in,
            &[1, case.kv_heads, case.head_dim, case.total_key_tokens],
        )
        .expect("v reshape");
    let v_bhsd = graph.transpose(&v_bhd, &[0, 1, 3, 2]).expect("v transpose");
    let queries_per_group = case.query_heads / case.kv_heads;
    let k_expanded =
        expand_kv_heads_for_sdpa(&mut graph, &k_bhsd, case.kv_heads, queries_per_group);
    let v_expanded =
        expand_kv_heads_for_sdpa(&mut graph, &v_bhsd, case.kv_heads, queries_per_group);
    let mask_bits = build_causal_mask_bits(case.query_tokens, case.total_key_tokens);
    let mask = graph
        .fp16_constant(
            &[1, 1, case.query_tokens, case.total_key_tokens],
            &mask_bits,
        )
        .expect("causal mask constant");
    let attended_bhsd = graph
        .scaled_dot_product_attention(&q_bhsd, &k_expanded, &v_expanded, Some(&mask))
        .expect("coreml8 sdpa");
    let attended_bhd = graph
        .transpose(&attended_bhsd, &[0, 1, 3, 2])
        .expect("out transpose");
    let attended_flat = graph
        .reshape(
            &attended_bhd,
            &[1, case.query_heads * case.head_dim, 1, case.query_tokens],
        )
        .expect("out reshape");
    graph
        .output("attended", &attended_flat)
        .expect("register output");
    graph
}

struct MlxAttentionInputs {
    queries_bhsd: MlxArray,
    keys_bhsd: MlxArray,
    values_bhsd: MlxArray,
    scale: f32,
}

fn prepare_mlx_attention_inputs(
    runtime: &MlxRuntime,
    case: AttentionCase,
    dtype: MlxDtype,
) -> MlxAttentionInputs {
    let q_count = case.query_heads * case.query_tokens * case.head_dim;
    let kv_count = case.kv_heads * case.total_key_tokens * case.head_dim;
    let q_vals = harness::synthetic_values(101, q_count, 0.35);
    let k_vals = harness::synthetic_values(202, kv_count, 0.35);
    let v_vals = harness::synthetic_values(303, kv_count, 0.35);
    let q_shape = [
        1,
        case.query_heads as i32,
        case.query_tokens as i32,
        case.head_dim as i32,
    ];
    let kv_shape = [
        1,
        case.kv_heads as i32,
        case.total_key_tokens as i32,
        case.head_dim as i32,
    ];
    MlxAttentionInputs {
        queries_bhsd: upload(runtime, &q_vals, &q_shape, dtype),
        keys_bhsd: upload(runtime, &k_vals, &kv_shape, dtype),
        values_bhsd: upload(runtime, &v_vals, &kv_shape, dtype),
        scale: (case.head_dim as f32).sqrt().recip(),
    }
}

/// Converts `[1, H, T, D]` MLX array to `[H*D, T]` contiguous fp16 for ANE IOSurface.
fn bhsd_to_surface_2d(runtime: &MlxRuntime, tensor_bhsd: &MlxArray) -> MlxArray {
    let shape = tensor_bhsd.shape();
    let heads = shape[1];
    let tokens = shape[2];
    let dim = shape[3];
    let bhd = runtime
        .transpose_axes(tensor_bhsd, &[0, 1, 3, 2])
        .expect("transpose bhsd->bhdt");
    let flat_2d = runtime
        .reshape(&bhd, &[heads * dim, tokens])
        .expect("reshape to 2d");
    materialize_contiguous_fp16_2d(runtime, &flat_2d)
}

fn surface_2d_to_bhsd(
    runtime: &MlxRuntime,
    surface_2d: &MlxArray,
    heads: i32,
    tokens: i32,
    dim: i32,
) -> MlxArray {
    let bhd = runtime
        .reshape(surface_2d, &[1, heads, dim, tokens])
        .expect("reshape surface to bhdt");
    let bhsd = runtime
        .transpose_axes(&bhd, &[0, 1, 3, 2])
        .expect("transpose bhdt->bhsd");
    runtime.evaluate_arrays(&[&bhsd]).expect("evaluate bhsd");
    bhsd
}

fn time_gpu_causal_sdpa(
    runtime: &MlxRuntime,
    case: AttentionCase,
    inputs: &MlxAttentionInputs,
) -> (f64, Vec<f32>) {
    let run_sdpa = || {
        runtime
            .causal_scaled_dot_product_attention(
                &inputs.queries_bhsd,
                &inputs.keys_bhsd,
                &inputs.values_bhsd,
                inputs.scale,
            )
            .expect("mlx causal sdpa")
    };
    let gpu_ms = harness::time_mlx_gpu_milliseconds(runtime, case.label, || vec![run_sdpa()]);
    (
        gpu_ms,
        harness::read_mlx_reference_f32(runtime, &run_sdpa()),
    )
}

fn read_attended_bhsd(
    runtime: &MlxRuntime,
    program: &neural_engine::core_ml::CoreMlGraphProgram,
    case: AttentionCase,
) -> MlxArray {
    let out_2d =
        harness::read_surface_channel_major(runtime, program, "attended", MlxDtype::Float16);
    surface_2d_to_bhsd(
        runtime,
        &out_2d,
        case.query_heads as i32,
        case.query_tokens as i32,
        case.head_dim as i32,
    )
}

fn measure_attention_variant(
    runtime: &MlxRuntime,
    directory: &Path,
    case: AttentionCase,
    is_manual_gqa: bool,
) -> ParityBenchmarkRow {
    let inputs = prepare_mlx_attention_inputs(runtime, case, MlxDtype::Float16);
    let (gpu_ms, gpu_ref_f32) = time_gpu_causal_sdpa(runtime, case, &inputs);
    let (prefix, log_tag, graph, row_prefix) = if is_manual_gqa {
        (
            "sdpa_manual",
            "parity-sdpa-manual",
            build_manual_gqa_graph(case),
            "Manual ",
        )
    } else {
        (
            "sdpa_c8",
            "parity-sdpa",
            build_coreml8_sdpa_graph(case),
            "CoreML8",
        )
    };
    let program_name = format!(
        "{prefix}_{}_{}_{}_{}_{}",
        case.query_heads, case.kv_heads, case.head_dim, case.query_tokens, case.total_key_tokens
    );
    let mut program =
        loaded_on_the_neural_engine(graph, directory, &program_name, log_tag, COMPILE_BUDGET)
            .expect("load attention graph on ANE");
    let prefix_tokens = (case.total_key_tokens - case.query_tokens) as i32;
    let kv_channels = (case.kv_heads * case.head_dim) as i32;
    let total_tokens = case.total_key_tokens as i32;
    let ane_run = harness::measure_ane_graph_roundtrip(
        &mut program,
        &program_name,
        |graph_program| {
            let q_2d = bhsd_to_surface_2d(runtime, &inputs.queries_bhsd);
            let k_2d = bhsd_to_surface_2d(runtime, &inputs.keys_bhsd);
            let v_2d = bhsd_to_surface_2d(runtime, &inputs.values_bhsd);
            if is_manual_gqa {
                write_manual_gqa_surfaces(
                    runtime,
                    graph_program,
                    (&q_2d, &k_2d, &v_2d),
                    kv_channels,
                    prefix_tokens,
                    total_tokens,
                );
            } else {
                write_graph_input_fp16(&q_2d, graph_program, "queries").expect("write q");
                write_graph_input_fp16(&k_2d, graph_program, "keys").expect("write k");
                write_graph_input_fp16(&v_2d, graph_program, "values").expect("write v");
            }
        },
        |graph_program| read_attended_bhsd(runtime, graph_program, case),
    );
    let accuracy = compare_mlx_against_reference(runtime, &gpu_ref_f32, &ane_run.output);
    ane_run.to_row(
        "Causal SDPA",
        format!("{row_prefix} {}", case.label),
        true,
        gpu_ms,
        accuracy,
        "FP16",
    )
}

fn measure_coreml8_sdpa_case(
    runtime: &MlxRuntime,
    directory: &Path,
    case: AttentionCase,
) -> ParityBenchmarkRow {
    measure_attention_variant(runtime, directory, case, false)
}

fn build_manual_gqa_graph(case: AttentionCase) -> MilGraph {
    let prefix_tokens = case.total_key_tokens - case.query_tokens;
    let mixer_shape = AttentionMixerShape {
        query_head_count: case.query_heads,
        key_value_head_count: case.kv_heads,
        head_dimension: case.head_dim,
        rotary_dimension: case.head_dim,
        context_token_count: prefix_tokens,
    };
    let mut graph = MilGraph::new();
    let q_in = graph.input(
        GraphFeature::new(
            "queries",
            case.query_heads * case.head_dim,
            case.query_tokens,
        )
        .expect("valid q"),
    );
    let k_in = graph.input(
        GraphFeature::new("keys", case.kv_heads * case.head_dim, case.query_tokens)
            .expect("valid k"),
    );
    let v_in = graph.input(
        GraphFeature::new("values", case.kv_heads * case.head_dim, case.query_tokens)
            .expect("valid v"),
    );
    let context = if prefix_tokens > 0 {
        let context_keys = graph.input(
            GraphFeature::new("context_keys", case.kv_heads * case.head_dim, prefix_tokens)
                .expect("valid ck"),
        );
        let context_values = graph.input(
            GraphFeature::new(
                "context_values",
                case.kv_heads * case.head_dim,
                prefix_tokens,
            )
            .expect("valid cv"),
        );
        let zero_mask = graph
            .fp16_constant(&[1, prefix_tokens, 1, 1], &vec![0_u16; prefix_tokens])
            .expect("zero context mask");
        Some(AttentionContext {
            keys: context_keys,
            values: context_values,
            mask: zero_mask,
            keys_and_values_are_slot_major: false,
        })
    } else {
        None
    };
    let attended = attended_values(
        &mut graph,
        AttentionOperands {
            queries: &q_in,
            keys: &k_in,
            values: &v_in,
        },
        context.as_ref(),
        mixer_shape,
    )
    .expect("build manual GQA");
    graph.output("attended", &attended).expect("register out");
    graph
}

fn measure_manual_gqa_case(
    runtime: &MlxRuntime,
    directory: &Path,
    case: AttentionCase,
) -> ParityBenchmarkRow {
    measure_attention_variant(runtime, directory, case, true)
}

fn slice_surface_tokens(
    runtime: &MlxRuntime,
    surface_2d: &MlxArray,
    channels: i32,
    start_token: i32,
    end_token: i32,
) -> MlxArray {
    let sliced = runtime
        .slice(
            surface_2d,
            &[0, start_token],
            &[channels, end_token],
            &[1, 1],
        )
        .expect("slice tokens");
    materialize_contiguous_fp16_2d(runtime, &sliced)
}

fn write_manual_gqa_surfaces(
    runtime: &MlxRuntime,
    program: &mut neural_engine::core_ml::CoreMlGraphProgram,
    (q_2d, k_all_2d, v_all_2d): (&MlxArray, &MlxArray, &MlxArray),
    kv_channels: i32,
    prefix_tokens: i32,
    total_tokens: i32,
) {
    write_graph_input_fp16(q_2d, program, "queries").expect("write q");
    if prefix_tokens == 0 {
        write_graph_input_fp16(k_all_2d, program, "keys").expect("write k");
        write_graph_input_fp16(v_all_2d, program, "values").expect("write v");
        return;
    }
    let ctx_k = slice_surface_tokens(runtime, k_all_2d, kv_channels, 0, prefix_tokens);
    let ctx_v = slice_surface_tokens(runtime, v_all_2d, kv_channels, 0, prefix_tokens);
    let new_k = slice_surface_tokens(runtime, k_all_2d, kv_channels, prefix_tokens, total_tokens);
    let new_v = slice_surface_tokens(runtime, v_all_2d, kv_channels, prefix_tokens, total_tokens);
    write_graph_input_fp16(&ctx_k, program, "context_keys").expect("write ck");
    write_graph_input_fp16(&ctx_v, program, "context_values").expect("write cv");
    write_graph_input_fp16(&new_k, program, "keys").expect("write k");
    write_graph_input_fp16(&new_v, program, "values").expect("write v");
}
