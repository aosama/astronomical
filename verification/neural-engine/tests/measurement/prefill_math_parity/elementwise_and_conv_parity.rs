//! Family 5: Weightless non-matmul prefill operations (Depthwise Causal Conv1d +
//! SiLU, SwiGLU elementwise activation, and Walsh-Hadamard 512-block rotation)
//! to calibrate where the GPU↔ANE handoff wall sits on Apple Silicon unified memory.

use std::path::Path;
use std::time::Duration;

use mlx_bridge::{MlxCompiledSwiGlu, MlxDtype};
use neural_engine::documents::decoder_layer::accurate_activations::accurate_silu;
use neural_engine::documents::decoder_layer::hadamard_rotation::hadamard_rotated;
use neural_engine::documents::mil_graph::MilGraph;
use neural_engine::documents::mil_graph_operations::BinaryOperation;
use neural_engine::graph_interface::GraphFeature;
use neural_engine::mlx_hand_off::write_graph_input_fp16;
use neural_engine::weights::half_precision::f32_slice_to_f16_bits;
use runtime_integration::MlxRuntime;

use super::parity_harness::{self as harness, ParityBenchmarkRow};
use crate::support::graph_program_loading::loaded_on_the_neural_engine;
use crate::support::mlx_projection::upload;

const COMPILE_BUDGET: Duration = Duration::from_secs(30);

pub(super) fn measure_non_matmul_family(
    runtime: &MlxRuntime,
    directory: &Path,
) -> Vec<ParityBenchmarkRow> {
    vec![
        measure_depthwise_conv1d_silu(runtime, directory, 8192, 2048, 4),
        measure_swiglu_elementwise(runtime, directory, 12_288, 2048),
        measure_hadamard_rotation(runtime, directory, 4096, 2048, 512),
    ]
}

fn build_depthwise_conv_graph(
    channels: usize,
    padded_tokens: usize,
    kernel_width: usize,
    weight_f32: &[f32],
) -> MilGraph {
    let mut graph = MilGraph::new();
    let x_in = graph.input(GraphFeature::new("x", channels, padded_tokens).expect("x feat"));
    let w_const = graph
        .fp16_constant(
            &[channels, 1, 1, kernel_width],
            &f32_slice_to_f16_bits(weight_f32),
        )
        .expect("conv weight");
    let conv_out = graph
        .convolution(&x_in, &w_const, [0, 0, 0, 0], channels)
        .expect("depthwise conv");
    let silu_out = accurate_silu(&mut graph, &conv_out).expect("accurate silu");
    graph.output("y", &silu_out).expect("register out");
    graph
}

fn measure_depthwise_conv1d_silu(
    runtime: &MlxRuntime,
    directory: &Path,
    channels: usize,
    tokens: usize,
    kernel_width: usize,
) -> ParityBenchmarkRow {
    let padded_tokens = tokens + kernel_width - 1;
    let input_f32 = harness::synthetic_values(901, padded_tokens * channels, 0.8);
    let weight_f32 = harness::synthetic_values(902, channels * kernel_width, 0.4);
    let gpu_in = upload(
        runtime,
        &input_f32,
        &[1, padded_tokens as i32, channels as i32],
        MlxDtype::Float16,
    );
    let gpu_w = upload(
        runtime,
        &weight_f32,
        &[channels as i32, kernel_width as i32, 1],
        MlxDtype::Float16,
    );
    let run_gpu = || {
        let conv = runtime
            .conv1d(&gpu_in, &gpu_w, 1, 0, 1, channels as i32)
            .expect("gpu conv1d");
        let sig = runtime.sigmoid(&conv).expect("sigmoid");
        runtime.multiply(&conv, &sig).expect("silu")
    };
    let gpu_ms = harness::time_mlx_gpu_milliseconds(runtime, "conv1d+silu", || vec![run_gpu()]);
    let gpu_ref =
        harness::read_token_major_as_channel_major_ref(runtime, &run_gpu(), channels, tokens);

    let mut program = loaded_on_the_neural_engine(
        build_depthwise_conv_graph(channels, padded_tokens, kernel_width, &weight_f32),
        directory,
        "depthwise_conv1d_silu_8192_2048",
        "parity-conv",
        COMPILE_BUDGET,
    )
    .expect("load conv on ANE");
    let ane_run = harness::measure_token_major_ane_roundtrip(
        runtime,
        &mut program,
        &gpu_in,
        "conv1d_silu",
        MlxDtype::Float16,
    );
    let accuracy = harness::compare_mlx_against_reference(runtime, &gpu_ref, &ane_run.output);
    ane_run.to_row(
        "Non-Matmul",
        format!("Depthwise Conv1d(k{kernel_width})+SiLU C{channels} T{tokens}"),
        false,
        gpu_ms,
        accuracy,
        "tiny w=64KiB",
    )
}

fn measure_swiglu_elementwise(
    runtime: &MlxRuntime,
    directory: &Path,
    channels: usize,
    tokens: usize,
) -> ParityBenchmarkRow {
    let compiled_swiglu = MlxCompiledSwiGlu::new().expect("compile swiglu");
    let gate_gpu = upload(
        runtime,
        &harness::synthetic_values(911, channels * tokens, 1.5),
        &[channels as i32, tokens as i32],
        MlxDtype::Float16,
    );
    let up_gpu = upload(
        runtime,
        &harness::synthetic_values(912, channels * tokens, 1.0),
        &[channels as i32, tokens as i32],
        MlxDtype::Float16,
    );
    let gpu_ms = harness::time_mlx_gpu_milliseconds(runtime, "swiglu_elem", || {
        vec![
            runtime
                .apply_compiled_swiglu(&compiled_swiglu, &gate_gpu, &up_gpu)
                .expect("gpu swiglu"),
        ]
    });
    let gpu_ref = harness::read_mlx_reference_f32(
        runtime,
        &runtime
            .apply_compiled_swiglu(&compiled_swiglu, &gate_gpu, &up_gpu)
            .expect("gpu swiglu ref"),
    );

    let mut graph = MilGraph::new();
    let gate_in = graph.input(GraphFeature::new("gate", channels, tokens).expect("gate"));
    let up_in = graph.input(GraphFeature::new("up", channels, tokens).expect("up"));
    let silu_gate = accurate_silu(&mut graph, &gate_in).expect("accurate silu");
    let gated = graph
        .binary(BinaryOperation::Multiply, &silu_gate, &up_in)
        .expect("mul");
    graph.output("y", &gated).expect("out");

    let mut program = loaded_on_the_neural_engine(
        graph,
        directory,
        "swiglu_elem_12288_2048",
        "parity-swiglu",
        COMPILE_BUDGET,
    )
    .expect("load swiglu on ANE");
    let ane_run = harness::measure_ane_graph_roundtrip(
        &mut program,
        "swiglu_elem",
        |graph_program| {
            let g = harness::materialize_contiguous_fp16_2d(runtime, &gate_gpu);
            let u = harness::materialize_contiguous_fp16_2d(runtime, &up_gpu);
            write_graph_input_fp16(&g, graph_program, "gate").expect("write g");
            write_graph_input_fp16(&u, graph_program, "up").expect("write u");
        },
        |graph_program| {
            harness::read_surface_channel_major(runtime, graph_program, "y", MlxDtype::Float16)
        },
    );
    let accuracy = harness::compare_mlx_against_reference(runtime, &gpu_ref, &ane_run.output);
    ane_run.to_row(
        "Non-Matmul",
        format!("SwiGLU Activation C{channels} T{tokens}"),
        true,
        gpu_ms,
        accuracy,
        "memory-bound handoff test",
    )
}

fn sylvester_hadamard_f32(block_size: usize) -> Vec<f32> {
    let scale = (block_size as f32).sqrt().recip();
    let mut matrix = Vec::with_capacity(block_size * block_size);
    for row_index in 0..block_size {
        for col_index in 0..block_size {
            let entry = if (row_index & col_index).count_ones().is_multiple_of(2) {
                scale
            } else {
                -scale
            };
            matrix.push(entry);
        }
    }
    matrix
}

fn measure_hadamard_rotation(
    runtime: &MlxRuntime,
    directory: &Path,
    channels: usize,
    tokens: usize,
    block_size: usize,
) -> ParityBenchmarkRow {
    let block_count = channels / block_size;
    let signs = vec![1.0_f32; channels];
    let x_gpu = upload(
        runtime,
        &harness::synthetic_values(921, channels * tokens, 0.8),
        &[channels as i32, tokens as i32],
        MlxDtype::Float16,
    );
    let h_gpu = upload(
        runtime,
        &sylvester_hadamard_f32(block_size),
        &[1, block_size as i32, block_size as i32],
        MlxDtype::Float16,
    );
    let run_gpu = || {
        let blocked = runtime
            .reshape(
                &x_gpu,
                &[block_count as i32, block_size as i32, tokens as i32],
            )
            .expect("reshape blocks");
        let rotated = runtime.matmul(&h_gpu, &blocked).expect("gpu hadamard");
        runtime
            .reshape(&rotated, &[channels as i32, tokens as i32])
            .expect("flatten")
    };
    let gpu_ms = harness::time_mlx_gpu_milliseconds(runtime, "hadamard_512", || vec![run_gpu()]);
    let gpu_ref = harness::read_mlx_reference_f32(runtime, &run_gpu());

    let mut graph = MilGraph::new();
    let x_in = graph.input(GraphFeature::new("x", channels, tokens).expect("x"));
    let rotated = hadamard_rotated(&mut graph, &x_in, &signs, block_size).expect("hadamard");
    graph.output("y", &rotated).expect("out");

    let mut program = loaded_on_the_neural_engine(
        graph,
        directory,
        "hadamard_512_c4096_t2048",
        "parity-hadamard",
        COMPILE_BUDGET,
    )
    .expect("load hadamard on ANE");
    let ane_run = harness::measure_ane_graph_roundtrip(
        &mut program,
        "hadamard_512",
        |graph_program| {
            let surf = harness::materialize_contiguous_fp16_2d(runtime, &x_gpu);
            write_graph_input_fp16(&surf, graph_program, "x").expect("write x");
        },
        |graph_program| {
            harness::read_surface_channel_major(runtime, graph_program, "y", MlxDtype::Float16)
        },
    );
    let accuracy = harness::compare_mlx_against_reference(runtime, &gpu_ref, &ane_run.output);
    ane_run.to_row(
        "Non-Matmul",
        format!("Walsh-Hadamard B{block_size} C{channels} T{tokens}"),
        true,
        gpu_ms,
        accuracy,
        "fixed +-1 transform",
    )
}
