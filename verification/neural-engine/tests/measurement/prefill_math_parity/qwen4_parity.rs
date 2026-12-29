//! Exact Qwen4-35B-A3B prompt-prefill benchmark: every dense 8-bit projection
//! and shared-expert block measured on MLX GPU (exact 8-bit affine format from
//! Qwen4's checkpoint) vs CoreML8 native INT8 W8A8 on Apple Neural Engine.

use std::path::Path;
use std::time::Duration;

use mlx_bridge::{MlxArray, MlxCompiledSwiGlu, MlxDtype};
use runtime_integration::MlxRuntime;

use super::parity_harness::{self as harness, ParityBenchmarkRow};
use super::w8a8_graph_helpers::{
    LinearStageMode, build_linear_projection_graph, build_swiglu_mlp_graph,
};
use crate::support::graph_program_loading::loaded_on_the_neural_engine;
use crate::support::mlx_projection::{
    MlxProjectionForm, PRODUCTION_QUANTIZATION_GROUP_SIZE, build_projection,
    slice_and_apply_swiglu, upload,
};

const COMPILE_BUDGET: Duration = Duration::from_secs(60);
const QWEN4_DENSE_BITS: i32 = 8;
const STATIC_CALIBRATION_MAX: f32 = 2.0;

#[derive(Clone, Copy)]
struct Qwen4ProjectionCase {
    label: &'static str,
    input_channels: usize,
    output_channels: usize,
    token_count: usize,
    layer_count: usize,
}

const QWEN4_PROJECTIONS: [Qwen4ProjectionCase; 8] = [
    Qwen4ProjectionCase {
        label: "LinAttn IN 2048->12352 T512 (30L)",
        input_channels: 2048,
        output_channels: 12_352,
        token_count: 512,
        layer_count: 30,
    },
    Qwen4ProjectionCase {
        label: "LinAttn IN 2048->12352 T2048 (30L)",
        input_channels: 2048,
        output_channels: 12_352,
        token_count: 2048,
        layer_count: 30,
    },
    Qwen4ProjectionCase {
        label: "LinAttn Z  2048->4096  T2048 (30L)",
        input_channels: 2048,
        output_channels: 4096,
        token_count: 2048,
        layer_count: 30,
    },
    Qwen4ProjectionCase {
        label: "LinAttn/Full OUT 4096->2048 T512 (40L)",
        input_channels: 4096,
        output_channels: 2048,
        token_count: 512,
        layer_count: 40,
    },
    Qwen4ProjectionCase {
        label: "LinAttn/Full OUT 4096->2048 T2048 (40L)",
        input_channels: 4096,
        output_channels: 2048,
        token_count: 2048,
        layer_count: 40,
    },
    Qwen4ProjectionCase {
        label: "FullAttn IN 2048->9856 T512 (10L)",
        input_channels: 2048,
        output_channels: 9856,
        token_count: 512,
        layer_count: 10,
    },
    Qwen4ProjectionCase {
        label: "FullAttn IN 2048->9856 T2048 (10L)",
        input_channels: 2048,
        output_channels: 9856,
        token_count: 2048,
        layer_count: 10,
    },
    Qwen4ProjectionCase {
        label: "HyperConn Down 8192->260 T2048 (80x)",
        input_channels: 8192,
        output_channels: 260,
        token_count: 2048,
        layer_count: 80,
    },
];

pub(super) fn measure_qwen4_dense_candidates(
    runtime: &MlxRuntime,
    directory: &Path,
) -> Vec<ParityBenchmarkRow> {
    let mut rows = Vec::new();
    for case in QWEN4_PROJECTIONS {
        for is_dynamic in [false, true] {
            rows.push(measure_qwen4_projection(
                runtime, directory, case, is_dynamic,
            ));
        }
    }
    let compiled_swiglu = MlxCompiledSwiGlu::new().expect("compile swiglu");
    for &token_count in &[512_usize, 2048] {
        for is_dynamic in [false, true] {
            rows.push(measure_qwen4_shared_expert(
                runtime,
                &compiled_swiglu,
                directory,
                token_count,
                is_dynamic,
            ));
        }
    }
    rows
}

struct Quantized8BitWeights {
    packed: MlxArray,
    scales: MlxArray,
    biases: MlxArray,
    dequantized_f32: Vec<f32>,
}

fn quantize_8bit_affine_fixture(
    runtime: &MlxRuntime,
    output_channels: usize,
    input_channels: usize,
    seed: u64,
) -> Quantized8BitWeights {
    let raw_weights = harness::synthetic_values(seed, output_channels * input_channels, 0.05);
    let weights_bf16 = upload(
        runtime,
        &raw_weights,
        &[output_channels as i32, input_channels as i32],
        MlxDtype::BFloat16,
    );
    let (packed, scales, biases) = runtime
        .quantize_affine(
            &weights_bf16,
            PRODUCTION_QUANTIZATION_GROUP_SIZE,
            QWEN4_DENSE_BITS,
        )
        .expect("8-bit affine quantize");
    let dequantized = runtime
        .dequantize_affine(
            &packed,
            &scales,
            &biases,
            PRODUCTION_QUANTIZATION_GROUP_SIZE,
            QWEN4_DENSE_BITS,
        )
        .expect("8-bit affine dequantize");
    let dequantized_f32 = harness::read_mlx_reference_f32(runtime, &dequantized);
    runtime
        .evaluate_arrays(&[&packed, &scales, &biases])
        .expect("eval 8-bit weights");
    Quantized8BitWeights {
        packed,
        scales,
        biases,
        dequantized_f32,
    }
}

fn run_8bit_affine_linear(
    runtime: &MlxRuntime,
    activations: &MlxArray,
    weights: &Quantized8BitWeights,
) -> MlxArray {
    build_projection(
        runtime,
        &MlxProjectionForm::QuantizedAffine {
            token_major_activations: activations,
            packed_weights: &weights.packed,
            scales: &weights.scales,
            biases: &weights.biases,
            bits: QWEN4_DENSE_BITS,
        },
    )
}

fn measure_qwen4_projection(
    runtime: &MlxRuntime,
    directory: &Path,
    case: Qwen4ProjectionCase,
    is_dynamic: bool,
) -> ParityBenchmarkRow {
    let tag = if is_dynamic { "DynW8" } else { "StaW8" };
    let label = format!("{tag} {}", case.label);
    let weights = quantize_8bit_affine_fixture(
        runtime,
        case.output_channels,
        case.input_channels,
        1101 + case.output_channels as u64,
    );
    let token_major_in = upload(
        runtime,
        &harness::synthetic_values(1201, case.token_count * case.input_channels, 1.0),
        &[1, case.token_count as i32, case.input_channels as i32],
        MlxDtype::BFloat16,
    );
    let gpu_ms = harness::time_mlx_gpu_milliseconds(runtime, &label, || {
        vec![run_8bit_affine_linear(runtime, &token_major_in, &weights)]
    });
    let gpu_ref = harness::read_token_major_as_channel_major_ref(
        runtime,
        &run_8bit_affine_linear(runtime, &token_major_in, &weights),
        case.output_channels,
        case.token_count,
    );

    let program_name = format!(
        "qwen4_{}_{}_{}_{}",
        tag.to_lowercase(),
        case.input_channels,
        case.output_channels,
        case.token_count
    );
    let mode = LinearStageMode::w8a8(is_dynamic, STATIC_CALIBRATION_MAX);
    let mut program = loaded_on_the_neural_engine(
        build_linear_projection_graph(
            case.input_channels,
            case.output_channels,
            case.token_count,
            &weights.dequantized_f32,
            mode,
        ),
        directory,
        &program_name,
        "parity-qwen4",
        COMPILE_BUDGET,
    )
    .expect("load qwen4 proj");
    let ane_run = harness::measure_token_major_ane_roundtrip(
        runtime,
        &mut program,
        &token_major_in,
        &program_name,
        MlxDtype::BFloat16,
    );
    let accuracy = harness::compare_mlx_against_reference(runtime, &gpu_ref, &ane_run.output);
    let flops = 2.0
        * (case.input_channels as f64)
        * (case.output_channels as f64)
        * (case.token_count as f64);
    let ane_tops = flops / (ane_run.compute_milliseconds * 1.0e9);
    let note = format!(
        "ANE={ane_tops:.1}T | x{}L: GPU={:.0}ms E2E={:.0}ms",
        case.layer_count,
        gpu_ms * case.layer_count as f64,
        ane_run.end_to_end_milliseconds * case.layer_count as f64,
    );
    ane_run.to_row("Qwen4 Q8", label, false, gpu_ms, accuracy, note)
}

fn measure_qwen4_shared_expert(
    runtime: &MlxRuntime,
    compiled_swiglu: &MlxCompiledSwiGlu,
    directory: &Path,
    token_count: usize,
    is_dynamic: bool,
) -> ParityBenchmarkRow {
    let tag = if is_dynamic { "DynW8" } else { "StaW8" };
    let label = format!("{tag} SharedExp 2048->512 T{token_count} (40L)");
    let gate_up_weights = quantize_8bit_affine_fixture(runtime, 1024, 2048, 1301);
    let down_weights = quantize_8bit_affine_fixture(runtime, 2048, 512, 1302);
    let token_major_in = upload(
        runtime,
        &harness::synthetic_values(1303, token_count * 2048, 1.0),
        &[1, token_count as i32, 2048],
        MlxDtype::BFloat16,
    );
    let run_gpu = || {
        let gate_up = run_8bit_affine_linear(runtime, &token_major_in, &gate_up_weights);
        let gated =
            slice_and_apply_swiglu(runtime, compiled_swiglu, &gate_up, token_count as i32, 512);
        run_8bit_affine_linear(runtime, &gated, &down_weights)
    };
    let gpu_ms = harness::time_mlx_gpu_milliseconds(runtime, &label, || vec![run_gpu()]);
    let gpu_ref =
        harness::read_token_major_as_channel_major_ref(runtime, &run_gpu(), 2048, token_count);

    let program_name = format!("qwen4_shared_{}_t{token_count}", tag.to_lowercase());
    let mode = LinearStageMode::w8a8(is_dynamic, STATIC_CALIBRATION_MAX);
    let mut program = loaded_on_the_neural_engine(
        build_swiglu_mlp_graph(
            2048,
            512,
            token_count,
            &gate_up_weights.dequantized_f32,
            &down_weights.dequantized_f32,
            mode,
        ),
        directory,
        &program_name,
        "parity-qwen4-se",
        COMPILE_BUDGET,
    )
    .expect("load qwen4 shared expert");
    let ane_run = harness::measure_token_major_ane_roundtrip(
        runtime,
        &mut program,
        &token_major_in,
        &program_name,
        MlxDtype::BFloat16,
    );
    let accuracy = harness::compare_mlx_against_reference(runtime, &gpu_ref, &ane_run.output);
    let note = format!(
        "x40L: GPU={:.0}ms E2E={:.0}ms, 120MiB tot",
        gpu_ms * 40.0,
        ane_run.end_to_end_milliseconds * 40.0
    );
    ane_run.to_row("Qwen4 Q8", label, false, gpu_ms, accuracy, note)
}
