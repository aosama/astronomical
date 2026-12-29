//! Focused deep-dive benchmark for native CoreML8 INT8 W8A8 on Apple Neural
//! Engine vs Apple Silicon MLX GPU (Q4 & FP16), comparing:
//! 1. Static-scale W8A8 vs Dynamic Per-Token Rescaled W8A8 (zero calibration,
//!    immune to deep-layer magnitude drift/overflow) vs FP16 ANE
//! 2. Linear projections (`2048->2048`) and Whole SwiGLU MLPs (MoE Shared
//!    Expert, 2B, 9B) across chunk widths `T = 256, 512, 1024, 2048`
//! 3. Extreme-magnitude stress tests (`0.02x` quiet and `40x` deep-layer scale).

use std::path::Path;
use std::time::Duration;

use mlx_bridge::{MlxArray, MlxCompiledSwiGlu, MlxDtype};
use neural_engine::program_shape::ProgramShape;
use neural_engine::weights::half_precision::f16_bits_slice_to_f32;
use runtime_integration::MlxRuntime;

use super::parity_harness::{self as harness, ParityBenchmarkRow};
use super::w8a8_graph_helpers::{
    LinearStageMode, Quantized4BitMlpFixture, build_linear_projection_graph,
    build_swiglu_mlp_graph, upload_projection_fixture,
};
use crate::support::graph_program_loading::loaded_on_the_neural_engine;
use crate::support::mlx_projection::{build_projection, upload};
use crate::support::quantized_operation::{quantize_and_round_trip, quantized_form};

const COMPILE_BUDGET: Duration = Duration::from_secs(60);
const STATIC_CALIBRATION_MAX: f32 = 4.0;

#[derive(Clone, Copy)]
struct MlpSweepCase {
    label: &'static str,
    hidden_channels: usize,
    intermediate_channels: usize,
    token_count: usize,
    activation_scale: f32,
}

const MLP_SWEEP_CASES: [MlpSweepCase; 7] = [
    MlpSweepCase {
        label: "SharedExp 2048->512 T512",
        hidden_channels: 2048,
        intermediate_channels: 512,
        token_count: 512,
        activation_scale: 1.0,
    },
    MlpSweepCase {
        label: "SharedExp 2048->512 T2048",
        hidden_channels: 2048,
        intermediate_channels: 512,
        token_count: 2048,
        activation_scale: 1.0,
    },
    MlpSweepCase {
        label: "Dense2B 2048->6144 T256",
        hidden_channels: 2048,
        intermediate_channels: 6144,
        token_count: 256,
        activation_scale: 1.0,
    },
    MlpSweepCase {
        label: "Dense2B 2048->6144 T512",
        hidden_channels: 2048,
        intermediate_channels: 6144,
        token_count: 512,
        activation_scale: 1.0,
    },
    MlpSweepCase {
        label: "Dense2B 2048->6144 T1024",
        hidden_channels: 2048,
        intermediate_channels: 6144,
        token_count: 1024,
        activation_scale: 1.0,
    },
    MlpSweepCase {
        label: "Dense9B 4096->12288 T512",
        hidden_channels: 4096,
        intermediate_channels: 12_288,
        token_count: 512,
        activation_scale: 1.0,
    },
    MlpSweepCase {
        label: "Dense9B 4096->12288 T1024",
        hidden_channels: 4096,
        intermediate_channels: 12_288,
        token_count: 1024,
        activation_scale: 1.0,
    },
];

pub(super) fn measure_w8a8_sweep(
    runtime: &MlxRuntime,
    directory: &Path,
) -> Vec<ParityBenchmarkRow> {
    let compiled_swiglu = MlxCompiledSwiGlu::new().expect("compile swiglu");
    let mut rows = Vec::new();
    for &token_count in &[256_usize, 512, 1024, 2048] {
        for is_dynamic in [false, true] {
            rows.push(measure_w8a8_single_projection(
                runtime,
                directory,
                2048,
                2048,
                token_count,
                is_dynamic,
            ));
        }
    }
    for case in MLP_SWEEP_CASES {
        for is_dynamic in [false, true] {
            rows.push(measure_w8a8_mlp_case(
                runtime,
                &compiled_swiglu,
                directory,
                case,
                is_dynamic,
            ));
        }
    }
    rows.extend(measure_dynamic_scale_stress(
        runtime,
        &compiled_swiglu,
        directory,
    ));
    rows
}

fn measure_w8a8_single_projection(
    runtime: &MlxRuntime,
    directory: &Path,
    input_channels: usize,
    output_channels: usize,
    token_count: usize,
    is_dynamic_per_token: bool,
) -> ParityBenchmarkRow {
    let mode_tag = if is_dynamic_per_token {
        "DynW8A8"
    } else {
        "StaW8A8"
    };
    let label = format!("{mode_tag} Proj {input_channels}->{output_channels} T{token_count}");
    let shape = ProgramShape::new(input_channels, output_channels, token_count).expect("shape");
    let (packed_w, scales, biases, fp16_weights) = quantize_and_round_trip(runtime, shape);
    let weights_f32 = f16_bits_slice_to_f32(&fp16_weights);
    let (_fixture, token_major_in) = upload_projection_fixture(runtime, shape, fp16_weights);
    let run_gpu = || {
        build_projection(
            runtime,
            &quantized_form(&token_major_in, &packed_w, &scales, &biases),
        )
    };
    let gpu_ms = harness::time_mlx_gpu_milliseconds(runtime, &label, || vec![run_gpu()]);
    let gpu_ref = harness::read_token_major_as_channel_major_ref(
        runtime,
        &run_gpu(),
        output_channels,
        token_count,
    );

    let program_name = format!(
        "w8a8_proj_{}_{}_{}_{}",
        mode_tag.to_lowercase(),
        input_channels,
        output_channels,
        token_count
    );
    let mode = LinearStageMode::w8a8(is_dynamic_per_token, STATIC_CALIBRATION_MAX);
    let mut program = loaded_on_the_neural_engine(
        build_linear_projection_graph(
            input_channels,
            output_channels,
            token_count,
            &weights_f32,
            mode,
        ),
        directory,
        &program_name,
        "parity-w8a8",
        COMPILE_BUDGET,
    )
    .expect("load w8a8 proj");
    let ane_run = harness::measure_token_major_ane_roundtrip(
        runtime,
        &mut program,
        &token_major_in,
        &program_name,
        MlxDtype::Float16,
    );
    let accuracy = harness::compare_mlx_against_reference(runtime, &gpu_ref, &ane_run.output);
    let flops = 2.0 * (input_channels as f64) * (output_channels as f64) * (token_count as f64);
    let ane_tops = flops / (ane_run.compute_milliseconds * 1.0e9);
    ane_run.to_row(
        "W8A8 Proj",
        label,
        false,
        gpu_ms,
        accuracy,
        format!("ANE={ane_tops:.1} TOPS vs GPU Q4"),
    )
}

struct W8A8MlpBaseline {
    gu_f32: Vec<f32>,
    dn_f32: Vec<f32>,
    token_major_in: MlxArray,
    gpu_ms: f64,
    gpu_ref: Vec<f32>,
}

fn prepare_w8a8_mlp_baseline(
    runtime: &MlxRuntime,
    compiled_swiglu: &MlxCompiledSwiGlu,
    case: MlpSweepCase,
    label: &str,
) -> W8A8MlpBaseline {
    let q4_mlp = Quantized4BitMlpFixture::generate(
        runtime,
        case.hidden_channels,
        case.intermediate_channels,
        case.token_count,
    );
    let token_major_in = upload(
        runtime,
        &harness::synthetic_values(
            505,
            case.token_count * case.hidden_channels,
            case.activation_scale,
        ),
        &[1, case.token_count as i32, case.hidden_channels as i32],
        MlxDtype::Float16,
    );
    let run_gpu_mlp = || q4_mlp.run_gpu(runtime, compiled_swiglu, &token_major_in);
    let gpu_ms = harness::time_mlx_gpu_milliseconds(runtime, label, || vec![run_gpu_mlp()]);
    let gpu_ref = harness::read_token_major_as_channel_major_ref(
        runtime,
        &run_gpu_mlp(),
        case.hidden_channels,
        case.token_count,
    );
    W8A8MlpBaseline {
        gu_f32: f16_bits_slice_to_f32(&q4_mlp.gate_up_fp16),
        dn_f32: f16_bits_slice_to_f32(&q4_mlp.down_fp16),
        token_major_in,
        gpu_ms,
        gpu_ref,
    }
}

fn measure_w8a8_mlp_case(
    runtime: &MlxRuntime,
    compiled_swiglu: &MlxCompiledSwiGlu,
    directory: &Path,
    case: MlpSweepCase,
    is_dynamic_per_token: bool,
) -> ParityBenchmarkRow {
    let mode_tag = if is_dynamic_per_token {
        "DynW8A8"
    } else {
        "StaW8A8"
    };
    let label = format!("{mode_tag} {}", case.label);
    let baseline = prepare_w8a8_mlp_baseline(runtime, compiled_swiglu, case, &label);
    let program_name = format!(
        "w8a8_mlp_{}_{}_{}_{}",
        mode_tag.to_lowercase(),
        case.hidden_channels,
        case.intermediate_channels,
        case.token_count
    );
    let mode = LinearStageMode::w8a8(is_dynamic_per_token, STATIC_CALIBRATION_MAX);
    let mut program = loaded_on_the_neural_engine(
        build_swiglu_mlp_graph(
            case.hidden_channels,
            case.intermediate_channels,
            case.token_count,
            &baseline.gu_f32,
            &baseline.dn_f32,
            mode,
        ),
        directory,
        &program_name,
        "parity-w8a8-mlp",
        COMPILE_BUDGET,
    )
    .expect("load w8a8 mlp");
    let ane_run = harness::measure_token_major_ane_roundtrip(
        runtime,
        &mut program,
        &baseline.token_major_in,
        &program_name,
        MlxDtype::Float16,
    );
    let accuracy =
        harness::compare_mlx_against_reference(runtime, &baseline.gpu_ref, &ane_run.output);
    let flops = 6.0
        * (case.hidden_channels as f64)
        * (case.intermediate_channels as f64)
        * (case.token_count as f64);
    let ane_tops = flops / (ane_run.compute_milliseconds * 1.0e9);
    let int8_weight_mib =
        (3 * case.hidden_channels * case.intermediate_channels) as f64 / (1024.0 * 1024.0);
    ane_run.to_row(
        "W8A8 MLP",
        label,
        false,
        baseline.gpu_ms,
        accuracy,
        format!("ANE={ane_tops:.1} TOPS, {int8_weight_mib:.0}MiB/L int8"),
    )
}

/// Verifies that Dynamic Per-Token W8A8 survives extreme 0.02x and 40x scales
/// (where static W8A8 clips/collapses) without overflow or accuracy collapse.
fn measure_dynamic_scale_stress(
    runtime: &MlxRuntime,
    compiled_swiglu: &MlxCompiledSwiGlu,
    directory: &Path,
) -> Vec<ParityBenchmarkRow> {
    let stress_cases = [
        MlpSweepCase {
            label: "Stress 0.02x quiet 2048->6144 T512",
            hidden_channels: 2048,
            intermediate_channels: 6144,
            token_count: 512,
            activation_scale: 0.02,
        },
        MlpSweepCase {
            label: "Stress 40x deep-layer 2048->6144 T512",
            hidden_channels: 2048,
            intermediate_channels: 6144,
            token_count: 512,
            activation_scale: 40.0,
        },
    ];
    let mut rows = Vec::new();
    for case in stress_cases {
        rows.push(measure_w8a8_mlp_case(
            runtime,
            compiled_swiglu,
            directory,
            case,
            false,
        ));
        rows.push(measure_w8a8_mlp_case(
            runtime,
            compiled_swiglu,
            directory,
            case,
            true,
        ));
    }
    rows
}
