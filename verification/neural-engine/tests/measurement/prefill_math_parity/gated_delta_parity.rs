//! Family 2: Weightless Gated DeltaNet Chunked Recurrence on ANE vs MLX GPU.
//!
//! Compares ANE's `chunked_gated_delta_graph` (64-token WY block-doubling scan)
//! against Astronomical's M5 Metal 4 NAX 3-stage `GatedDeltaChunkwiseNaxKernels`
//! and the sequential Metal kernel at Qwen3.5/Qwen4 (`Hv=32`) and Bonsai (`Hv=16`)
//! head geometries.

use std::path::Path;
use std::time::Duration;

use mlx_bridge::{MlxArray, MlxDtype};
use neural_engine::documents::gated_delta_chunked::chunked_gated_delta_graph;
use neural_engine::documents::gated_delta_layout::{
    FINAL_STATE_NAME, GatedDeltaChunking, GatedDeltaHeads, INITIAL_STATE_NAME, KEYS_NAME,
    LOG_DECAYS_NAME, QUERIES_NAME, RECURRENCE_OUTPUTS_NAME, UPDATE_RATES_NAME, VALUES_NAME,
};
use neural_engine::mlx_hand_off::write_graph_input_fp16;
use qwen4_hybrid::qwen3_5_core::model_math::gated_delta_chunkwise_nax::GatedDeltaChunkwiseNaxKernels;
use qwen4_hybrid::qwen3_5_core::model_math::gated_delta_inputs::GatedDeltaInputs;
use qwen4_hybrid::qwen3_5_core::model_math::gated_delta_sequence::{
    qwen3_5_gated_delta_kernel, qwen3_5_gated_delta_sequence,
};
use runtime_integration::MlxRuntime;

use super::parity_harness::{self as harness, ParityBenchmarkRow};
use crate::support::graph_program_loading::loaded_on_the_neural_engine;
use crate::support::mlx_projection::upload;

const COMPILE_BUDGET: Duration = Duration::from_secs(60);
const CHUNK_TOKENS: usize = 64;
const HEAD_DIM: usize = 128;

#[derive(Clone, Copy)]
struct GatedDeltaCase {
    label: &'static str,
    key_heads: usize,
    value_heads: usize,
    token_count: usize,
    use_nax_gpu: bool,
}

const GATED_DELTA_CASES: [GatedDeltaCase; 4] = [
    GatedDeltaCase {
        label: "GDN H16 D128 T512 (Bonsai)",
        key_heads: 16,
        value_heads: 16,
        token_count: 512,
        use_nax_gpu: false,
    },
    GatedDeltaCase {
        label: "GDN H16 D128 T2048 (Bonsai)",
        key_heads: 16,
        value_heads: 16,
        token_count: 2048,
        use_nax_gpu: false,
    },
    GatedDeltaCase {
        label: "GDN Hk16/Hv32 D128 T512 (Qwen NAX)",
        key_heads: 16,
        value_heads: 32,
        token_count: 512,
        use_nax_gpu: true,
    },
    GatedDeltaCase {
        label: "GDN Hk16/Hv32 D128 T2048 (Qwen NAX)",
        key_heads: 16,
        value_heads: 32,
        token_count: 2048,
        use_nax_gpu: true,
    },
];

pub(super) fn measure_gated_delta_family(
    runtime: &MlxRuntime,
    directory: &Path,
) -> Vec<ParityBenchmarkRow> {
    let mut nax_kernels = GatedDeltaChunkwiseNaxKernels::declare().ok();
    if let Some(kernels) = nax_kernels.as_mut() {
        kernels.set_enabled(true);
    }
    let sequential_kernel = qwen3_5_gated_delta_kernel().expect("declare sequential GDN kernel");
    let mut rows = Vec::new();
    for case in GATED_DELTA_CASES {
        rows.push(measure_one_gated_delta_case(
            runtime,
            directory,
            case,
            nax_kernels.as_ref(),
            &sequential_kernel,
        ));
    }
    rows
}

struct MlxGdnFixture {
    queries_gpu: MlxArray,
    keys_gpu: MlxArray,
    values_gpu: MlxArray,
    decays_gpu: MlxArray,
    log_decays_gpu: MlxArray,
    betas_gpu: MlxArray,
    initial_state_gpu: MlxArray,
}

fn normalized_head_vectors(seed: u64, tokens: usize, heads: usize, dim: usize) -> Vec<f32> {
    let mut raw = harness::synthetic_values(seed, tokens * heads * dim, 1.0);
    for vec_slice in raw.chunks_exact_mut(dim) {
        let norm = vec_slice
            .iter()
            .map(|v| v * v)
            .sum::<f32>()
            .sqrt()
            .max(1e-6);
        for element in vec_slice.iter_mut() {
            *element /= norm;
        }
    }
    raw
}

fn build_gdn_fixture(runtime: &MlxRuntime, case: GatedDeltaCase) -> MlxGdnFixture {
    let q_vals = normalized_head_vectors(701, case.token_count, case.key_heads, HEAD_DIM);
    let k_vals = normalized_head_vectors(702, case.token_count, case.key_heads, HEAD_DIM);
    let v_vals =
        harness::synthetic_values(703, case.token_count * case.value_heads * HEAD_DIM, 0.5);
    let log_decay_vals: Vec<f32> =
        harness::synthetic_values(704, case.token_count * case.value_heads, 0.15)
            .into_iter()
            .map(|val| -val.abs() - 0.02)
            .collect();
    let decay_vals: Vec<f32> = log_decay_vals.iter().map(|lg| lg.exp()).collect();
    let beta_vals: Vec<f32> =
        harness::synthetic_values(705, case.token_count * case.value_heads, 0.4)
            .into_iter()
            .map(|val| 0.5 + val)
            .collect();
    let state_vals = harness::synthetic_values(706, case.value_heads * HEAD_DIM * HEAD_DIM, 0.05);

    let qk_shape = [
        1,
        case.token_count as i32,
        case.key_heads as i32,
        HEAD_DIM as i32,
    ];
    let val_shape = [
        1,
        case.token_count as i32,
        case.value_heads as i32,
        HEAD_DIM as i32,
    ];
    let gate_shape = [1, case.token_count as i32, case.value_heads as i32];
    let state_shape = [1, case.value_heads as i32, HEAD_DIM as i32, HEAD_DIM as i32];
    MlxGdnFixture {
        queries_gpu: upload(runtime, &q_vals, &qk_shape, MlxDtype::Float16),
        keys_gpu: upload(runtime, &k_vals, &qk_shape, MlxDtype::Float16),
        values_gpu: upload(runtime, &v_vals, &val_shape, MlxDtype::Float16),
        decays_gpu: upload(runtime, &decay_vals, &gate_shape, MlxDtype::Float32),
        log_decays_gpu: upload(runtime, &log_decay_vals, &gate_shape, MlxDtype::Float16),
        betas_gpu: upload(runtime, &beta_vals, &gate_shape, MlxDtype::Float16),
        initial_state_gpu: upload(runtime, &state_vals, &state_shape, MlxDtype::Float32),
    }
}

fn run_gpu_gdn(
    runtime: &MlxRuntime,
    case: GatedDeltaCase,
    fixture: &MlxGdnFixture,
    nax_kernels: Option<&GatedDeltaChunkwiseNaxKernels>,
    sequential_kernel: &mlx_bridge::MlxMetalKernel,
) -> (MlxArray, MlxArray, &'static str) {
    let gpu_inputs = GatedDeltaInputs {
        queries: &fixture.queries_gpu,
        keys: &fixture.keys_gpu,
        values: &fixture.values_gpu,
        decays: &fixture.decays_gpu,
        update_rates: &fixture.betas_gpu,
        recurrent_state: &fixture.initial_state_gpu,
    };
    if case.use_nax_gpu
        && let Some(kernels) = nax_kernels
        && let Ok(Some((out, state))) =
            kernels.run_unchecked_enabled(runtime, Some(sequential_kernel), &gpu_inputs)
    {
        return (out, state, "GPU Metal4 NAX 3-stage");
    }
    let (out, state) = qwen3_5_gated_delta_sequence(runtime, Some(sequential_kernel), &gpu_inputs)
        .expect("GPU sequential GDN succeeds");
    (out, state, "GPU Metal sequential")
}

/// Converts `[1, T, H, D]` to `[Hv*D, T]` fp16 channel-major, repeating key heads when `Hv > Hk`.
fn thd_to_ane_channel_major(
    runtime: &MlxRuntime,
    tensor_bthd: &MlxArray,
    target_heads: usize,
) -> MlxArray {
    let shape = tensor_bthd.shape();
    let tokens = shape[1];
    let source_heads = shape[2] as usize;
    let dim = shape[3];
    let repeat_factor = target_heads / source_heads;
    let expanded_owned = if repeat_factor == 1 {
        None
    } else {
        let mut head_slices = Vec::with_capacity(source_heads);
        for head_index in 0..source_heads as i32 {
            head_slices.push(
                runtime
                    .slice(
                        tensor_bthd,
                        &[0, 0, head_index, 0],
                        &[1, tokens, head_index + 1, dim],
                        &[1, 1, 1, 1],
                    )
                    .expect("slice key head"),
            );
        }
        let mut refs = Vec::with_capacity(target_heads);
        for one_head in &head_slices {
            for _ in 0..repeat_factor {
                refs.push(one_head);
            }
        }
        Some(
            runtime
                .concatenate_axis(&refs, 2)
                .expect("concat repeated key heads"),
        )
    };
    let expanded = expanded_owned.as_ref().unwrap_or(tensor_bthd);
    let hdt = runtime
        .transpose_axes(expanded, &[0, 2, 3, 1])
        .expect("transpose bthd->bhdt");
    let flat_2d = runtime
        .reshape(&hdt, &[(target_heads * dim as usize) as i32, tokens])
        .expect("reshape to 2d");
    harness::materialize_contiguous_fp16_2d(runtime, &flat_2d)
}

fn bth_to_surface_2d(
    runtime: &MlxRuntime,
    tensor_bth: &MlxArray,
    heads: usize,
    tokens: usize,
) -> MlxArray {
    let ht = runtime.transpose_axes(tensor_bth, &[0, 2, 1]).expect("t");
    let flat = runtime
        .reshape(&ht, &[heads as i32, tokens as i32])
        .expect("reshape bth");
    harness::materialize_contiguous_fp16_2d(runtime, &flat)
}

fn write_gdn_surfaces(
    runtime: &MlxRuntime,
    program: &mut neural_engine::core_ml::CoreMlGraphProgram,
    fixture: &MlxGdnFixture,
    case: GatedDeltaCase,
) {
    let q_surf = thd_to_ane_channel_major(runtime, &fixture.queries_gpu, case.value_heads);
    let k_surf = thd_to_ane_channel_major(runtime, &fixture.keys_gpu, case.value_heads);
    let v_surf = thd_to_ane_channel_major(runtime, &fixture.values_gpu, case.value_heads);
    let log_d_2d = bth_to_surface_2d(
        runtime,
        &fixture.log_decays_gpu,
        case.value_heads,
        case.token_count,
    );
    let beta_2d = bth_to_surface_2d(
        runtime,
        &fixture.betas_gpu,
        case.value_heads,
        case.token_count,
    );
    let state_2d = harness::materialize_contiguous_fp16_2d(
        runtime,
        &runtime
            .reshape(
                &fixture.initial_state_gpu,
                &[(case.value_heads * HEAD_DIM) as i32, HEAD_DIM as i32],
            )
            .expect("reshape state"),
    );
    write_graph_input_fp16(&q_surf, program, QUERIES_NAME).expect("write q");
    write_graph_input_fp16(&k_surf, program, KEYS_NAME).expect("write k");
    write_graph_input_fp16(&v_surf, program, VALUES_NAME).expect("write v");
    write_graph_input_fp16(&log_d_2d, program, LOG_DECAYS_NAME).expect("write log_decays");
    write_graph_input_fp16(&beta_2d, program, UPDATE_RATES_NAME).expect("write betas");
    write_graph_input_fp16(&state_2d, program, INITIAL_STATE_NAME).expect("write state");
}

fn read_gdn_output_bthd(
    runtime: &MlxRuntime,
    program: &neural_engine::core_ml::CoreMlGraphProgram,
    case: GatedDeltaCase,
) -> MlxArray {
    let out_2d = harness::read_surface_channel_major(
        runtime,
        program,
        RECURRENCE_OUTPUTS_NAME,
        MlxDtype::Float16,
    );
    let _state_2d =
        harness::read_surface_channel_major(runtime, program, FINAL_STATE_NAME, MlxDtype::Float32);
    let out_bhd = runtime
        .reshape(
            &out_2d,
            &[
                1,
                case.value_heads as i32,
                HEAD_DIM as i32,
                case.token_count as i32,
            ],
        )
        .expect("reshape out");
    let out_bthd = runtime
        .transpose_axes(&out_bhd, &[0, 3, 1, 2])
        .expect("transpose out");
    runtime.evaluate_arrays(&[&out_bthd]).expect("eval out");
    out_bthd
}

fn measure_one_gated_delta_case(
    runtime: &MlxRuntime,
    directory: &Path,
    case: GatedDeltaCase,
    nax_kernels: Option<&GatedDeltaChunkwiseNaxKernels>,
    sequential_kernel: &mlx_bridge::MlxMetalKernel,
) -> ParityBenchmarkRow {
    let fixture = build_gdn_fixture(runtime, case);
    let (gpu_out, _gpu_state, gpu_backend_label) =
        run_gpu_gdn(runtime, case, &fixture, nax_kernels, sequential_kernel);
    let gpu_ref_f32 = harness::read_mlx_reference_f32(runtime, &gpu_out);
    let gpu_ms = harness::time_mlx_gpu_milliseconds(runtime, case.label, || {
        let (out, state, _) = run_gpu_gdn(runtime, case, &fixture, nax_kernels, sequential_kernel);
        vec![out, state]
    });

    let chunking = GatedDeltaChunking::new(
        GatedDeltaHeads {
            head_count: case.value_heads,
            key_dimension: HEAD_DIM,
            value_dimension: HEAD_DIM,
        },
        CHUNK_TOKENS,
        case.token_count / CHUNK_TOKENS,
    )
    .expect("valid GDN chunking");
    let program_name = format!("gdn_h{}_t{}", case.value_heads, case.token_count);
    let mut program = loaded_on_the_neural_engine(
        chunked_gated_delta_graph(chunking).expect("build GDN graph"),
        directory,
        &program_name,
        "parity-gdn",
        COMPILE_BUDGET,
    )
    .expect("load GDN on ANE");

    let ane_run = harness::measure_ane_graph_roundtrip(
        &mut program,
        &program_name,
        |graph_program| write_gdn_surfaces(runtime, graph_program, &fixture, case),
        |graph_program| read_gdn_output_bthd(runtime, graph_program, case),
    );
    let accuracy = harness::compare_mlx_against_reference(runtime, &gpu_ref_f32, &ane_run.output);
    ane_run.to_row(
        "GatedDeltaNet",
        case.label,
        true,
        gpu_ms,
        accuracy,
        gpu_backend_label,
    )
}
