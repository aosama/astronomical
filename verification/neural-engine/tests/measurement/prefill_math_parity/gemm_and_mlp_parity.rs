//! Family 3 & 4: Static-weight GEMM, Dynamic Weightless GEMM (both operands as
//! runtime IOSurfaces!), and Whole SwiGLU MLP blocks on ANE vs MLX GPU
//! (comparing against FP16 dense AND 4-bit quantized affine GPU execution).

use std::path::Path;
use std::time::{Duration, Instant};

use mlx_bridge::{MlxCompiledSwiGlu, MlxDtype};
use neural_engine::core_ml::CoreMlComputeUnits;
use neural_engine::documents::mil_graph::MilGraph;
use neural_engine::documents::mlp::MlpFp16Weights;
use neural_engine::documents::projection::MlProgramWeights;
use neural_engine::graph_interface::GraphFeature;
use neural_engine::mlx_hand_off::{
    OutputHandOff, channel_major_fp16, surface_as_token_major, write_graph_input_fp16,
    write_prepared_input,
};
use neural_engine::program_shape::ProgramShape;
use neural_engine::weights::half_precision::f16_bits_slice_to_f32;
use runtime_integration::MlxRuntime;

use super::parity_harness::{self as harness, AneRoundtripMeasurement, ParityBenchmarkRow};
use super::w8a8_graph_helpers::{Quantized4BitMlpFixture, upload_projection_fixture};
use crate::support::graph_program_loading::loaded_on_the_neural_engine;
use crate::support::mlx_projection::{
    MlxProjectionForm, build_projection, slice_and_apply_swiglu, token_major, upload,
};
use crate::support::program_loading::{load_ml_program, load_ml_program_mlp};
use crate::support::projection_fixture::ProjectionFixture;
use crate::support::quantized_operation::{quantize_and_round_trip, quantized_form};

const COMPILE_BUDGET: Duration = Duration::from_secs(60);
const CONTRACTION_PART_WIDTH: usize = 2048;

pub(super) fn measure_gemm_family(
    runtime: &MlxRuntime,
    directory: &Path,
) -> Vec<ParityBenchmarkRow> {
    let static_cases = [
        (
            "Static GEMM 2048->2048 T2048 vs Q4",
            (2048, 2048, 2048),
            true,
        ),
        (
            "Static GEMM 2048->2048 T2048 vs FP16",
            (2048, 2048, 2048),
            false,
        ),
        (
            "Static GEMM 4096->2048 T2048 vs Q4",
            (4096, 2048, 2048),
            true,
        ),
        (
            "Static GEMM 4096->12288 T1024 vs Q4",
            (4096, 12_288, 1024),
            true,
        ),
    ];
    let dynamic_cases = [
        ("Dynamic W=0 GEMM 2048x2048 T2048", (2048, 2048, 2048)),
        ("Dynamic W=0 GEMM 4096x2048 T1024", (4096, 2048, 1024)),
    ];
    let mut rows = Vec::with_capacity(static_cases.len() + dynamic_cases.len());
    for (label, dims, against_4bit) in static_cases {
        rows.push(measure_static_projection(
            runtime,
            directory,
            label,
            dims,
            against_4bit,
        ));
    }
    for (label, dims) in dynamic_cases {
        rows.push(measure_dynamic_weightless_gemm(
            runtime, directory, label, dims,
        ));
    }
    rows
}

pub(super) fn measure_mlp_family(
    runtime: &MlxRuntime,
    directory: &Path,
) -> Vec<ParityBenchmarkRow> {
    let compiled_swiglu = MlxCompiledSwiGlu::new().expect("compile swiglu");
    let mlp_cases = [
        (
            "SwiGLU MLP 2048->6144 T1024 vs Q4",
            (2048, 6144, 1024),
            true,
        ),
        (
            "SwiGLU MLP 2048->6144 T2048 vs Q4",
            (2048, 6144, 2048),
            true,
        ),
        (
            "SwiGLU MLP 4096->12288 T1024 vs Q4",
            (4096, 12_288, 1024),
            true,
        ),
        (
            "SwiGLU MLP 4096->12288 T1024 vs FP16",
            (4096, 12_288, 1024),
            false,
        ),
    ];
    mlp_cases
        .into_iter()
        .map(|(label, dims, against_4bit)| {
            measure_whole_mlp(
                runtime,
                &compiled_swiglu,
                directory,
                label,
                dims,
                against_4bit,
            )
        })
        .collect()
}

fn time_single_feature_program_roundtrip(
    runtime: &MlxRuntime,
    program: &mut neural_engine::core_ml::CoreMlProgram,
    token_major_in: &mlx_bridge::MlxArray,
    label: &str,
) -> AneRoundtripMeasurement {
    let off_ane_operations =
        usize::try_from(program.placement().operations_off_neural_engine).unwrap_or(0);
    let prepared = channel_major_fp16(runtime, token_major_in).expect("prep");
    runtime.evaluate_arrays(&[&prepared]).expect("eval prep");
    write_prepared_input(&prepared, program).expect("write input");
    let compute_milliseconds =
        harness::time_repeated_milliseconds(label, || program.predict().expect("predict"));
    let end_to_end_milliseconds =
        harness::time_repeated_milliseconds(&format!("{label}_e2e"), || {
            let started_at = Instant::now();
            let prep = channel_major_fp16(runtime, token_major_in).expect("prep");
            runtime.evaluate_arrays(&[&prep]).expect("eval prep");
            write_prepared_input(&prep, program).expect("write");
            program.predict().expect("predict");
            let _out = surface_as_token_major(
                runtime,
                program,
                MlxDtype::Float16,
                OutputHandOff::CopiedSurface,
            )
            .expect("read out");
            started_at.elapsed()
        });
    let final_out = surface_as_token_major(
        runtime,
        program,
        MlxDtype::Float16,
        OutputHandOff::CopiedSurface,
    )
    .expect("read final out");
    AneRoundtripMeasurement::new(
        off_ane_operations,
        compute_milliseconds,
        end_to_end_milliseconds,
        final_out,
    )
}

fn measure_static_projection(
    runtime: &MlxRuntime,
    directory: &Path,
    label: &str,
    (input_channels, output_channels, token_count): (usize, usize, usize),
    compare_against_4bit: bool,
) -> ParityBenchmarkRow {
    let shape = ProgramShape::new(input_channels, output_channels, token_count).expect("shape");
    let (packed_w, scales, biases, fp16_weights) = quantize_and_round_trip(runtime, shape);
    let (fixture, token_major_in) = upload_projection_fixture(runtime, shape, fp16_weights);
    let dense_w = upload(
        runtime,
        &f16_bits_slice_to_f32(&fixture.fp16_weights),
        &[output_channels as i32, input_channels as i32],
        MlxDtype::Float16,
    );
    let dense_in = upload(
        runtime,
        &f16_bits_slice_to_f32(&fixture.fp16_activations),
        &[input_channels as i32, token_count as i32],
        MlxDtype::Float16,
    );
    let run_gpu = || {
        if compare_against_4bit {
            build_projection(
                runtime,
                &quantized_form(&token_major_in, &packed_w, &scales, &biases),
            )
        } else {
            build_projection(
                runtime,
                &MlxProjectionForm::Dense {
                    weights: &dense_w,
                    activations: &dense_in,
                },
            )
        }
    };
    let gpu_ms = harness::time_mlx_gpu_milliseconds(runtime, label, || vec![run_gpu()]);
    let gpu_ref = if compare_against_4bit {
        harness::read_mlx_reference_f32(runtime, &run_gpu())
    } else {
        let tok_out = runtime
            .reshape(
                &runtime.transpose_axes(&run_gpu(), &[1, 0]).expect("t"),
                &[1, token_count as i32, output_channels as i32],
            )
            .expect("reshape");
        harness::read_mlx_reference_f32(runtime, &tok_out)
    };

    let split_parts = (input_channels / CONTRACTION_PART_WIDTH).max(1);
    let sub_dir = tempfile::tempdir_in(directory).expect("subdir");
    let mut program = load_ml_program(
        shape,
        MlProgramWeights::Fp16(&fixture.fp16_weights),
        CoreMlComputeUnits::CpuAndNeuralEngine,
        split_parts,
        sub_dir.path(),
    )
    .expect("load static projection");
    let ane_run =
        time_single_feature_program_roundtrip(runtime, &mut program, &token_major_in, label);
    let accuracy = harness::compare_mlx_against_reference(runtime, &gpu_ref, &ane_run.output);
    let weight_mib = (input_channels * output_channels * 2) as f64 / (1024.0 * 1024.0);
    ane_run.to_row(
        "GEMM",
        label,
        false,
        gpu_ms,
        accuracy,
        format!("split={split_parts} w={weight_mib:.1}MiB"),
    )
}

fn build_dynamic_gemm_graph(
    input_channels: usize,
    output_channels: usize,
    token_count: usize,
) -> MilGraph {
    let mut graph = MilGraph::new();
    let w_in = graph
        .input(GraphFeature::new("weights", output_channels, input_channels).expect("w feature"));
    let x_in = graph
        .input(GraphFeature::new("activations", input_channels, token_count).expect("x feature"));
    let w_2d = graph
        .reshape(&w_in, &[1, 1, output_channels, input_channels])
        .expect("w reshape");
    let x_2d = graph
        .reshape(&x_in, &[1, 1, input_channels, token_count])
        .expect("x reshape");
    let y_2d = graph
        .matmul(&w_2d, &x_2d, false, false)
        .expect("dynamic matmul");
    let y_feat = graph
        .reshape(&y_2d, &[1, output_channels, 1, token_count])
        .expect("y reshape");
    graph.output("projected", &y_feat).expect("register out");
    graph
}

fn measure_dynamic_weightless_gemm(
    runtime: &MlxRuntime,
    directory: &Path,
    label: &str,
    (input_channels, output_channels, token_count): (usize, usize, usize),
) -> ParityBenchmarkRow {
    let weights_gpu = upload(
        runtime,
        &harness::synthetic_values(811, output_channels * input_channels, 0.04),
        &[output_channels as i32, input_channels as i32],
        MlxDtype::Float16,
    );
    let activations_gpu = upload(
        runtime,
        &harness::synthetic_values(812, input_channels * token_count, 0.5),
        &[input_channels as i32, token_count as i32],
        MlxDtype::Float16,
    );
    let gpu_ms = harness::time_mlx_gpu_milliseconds(runtime, label, || {
        vec![
            runtime
                .matmul(&weights_gpu, &activations_gpu)
                .expect("gpu matmul"),
        ]
    });
    let gpu_ref = harness::read_mlx_reference_f32(
        runtime,
        &runtime
            .matmul(&weights_gpu, &activations_gpu)
            .expect("gpu ref"),
    );

    let program_name = format!("dyn_gemm_{input_channels}_{output_channels}_{token_count}");
    let mut program = loaded_on_the_neural_engine(
        build_dynamic_gemm_graph(input_channels, output_channels, token_count),
        directory,
        &program_name,
        "parity-dyn-gemm",
        COMPILE_BUDGET,
    )
    .expect("load dynamic gemm on ANE");
    let ane_run = harness::measure_ane_graph_roundtrip(
        &mut program,
        &program_name,
        |graph_program| {
            let w_c = harness::materialize_contiguous_fp16_2d(runtime, &weights_gpu);
            let x_c = harness::materialize_contiguous_fp16_2d(runtime, &activations_gpu);
            write_graph_input_fp16(&w_c, graph_program, "weights").expect("write w");
            write_graph_input_fp16(&x_c, graph_program, "activations").expect("write x");
        },
        |graph_program| {
            harness::read_surface_channel_major(
                runtime,
                graph_program,
                "projected",
                MlxDtype::Float16,
            )
        },
    );
    let accuracy = harness::compare_mlx_against_reference(runtime, &gpu_ref, &ane_run.output);
    ane_run.to_row(
        "Dynamic GEMM",
        label,
        true,
        gpu_ms,
        accuracy,
        "0-weight reusable op",
    )
}

fn run_dense_fp16_mlp(
    runtime: &MlxRuntime,
    compiled_swiglu: &MlxCompiledSwiGlu,
    token_major_in: &mlx_bridge::MlxArray,
    gu_dense_w: &mlx_bridge::MlxArray,
    dn_dense_w: &mlx_bridge::MlxArray,
    (hidden_channels, intermediate_channels, token_count): (i32, i32, i32),
) -> mlx_bridge::MlxArray {
    let x_2d = runtime
        .reshape(token_major_in, &[token_count, hidden_channels])
        .expect("reshape");
    let gu_wt = runtime.transpose_axes(gu_dense_w, &[1, 0]).expect("wt");
    let gu_prod = runtime.matmul(&x_2d, &gu_wt).expect("gu fp16");
    let gate_up = runtime
        .reshape(&gu_prod, &[1, token_count, 2 * intermediate_channels])
        .expect("reshape");
    let gated = slice_and_apply_swiglu(
        runtime,
        compiled_swiglu,
        &gate_up,
        token_count,
        intermediate_channels,
    );
    let g_2d = runtime
        .reshape(&gated, &[token_count, intermediate_channels])
        .expect("reshape");
    let dn_wt = runtime.transpose_axes(dn_dense_w, &[1, 0]).expect("wt");
    let dn_prod = runtime.matmul(&g_2d, &dn_wt).expect("dn fp16");
    runtime
        .reshape(&dn_prod, &[1, token_count, hidden_channels])
        .expect("reshape")
}

struct MlpWeightsAndBaseline {
    gu_fp16: Vec<u16>,
    dn_fp16: Vec<u16>,
    token_major_in: mlx_bridge::MlxArray,
    gpu_ms: f64,
    gpu_ref: Vec<f32>,
}

fn prepare_and_time_gpu_mlp(
    runtime: &MlxRuntime,
    compiled_swiglu: &MlxCompiledSwiGlu,
    label: &str,
    (hidden_channels, intermediate_channels, token_count): (usize, usize, usize),
    compare_against_4bit: bool,
) -> MlpWeightsAndBaseline {
    let q4_mlp = Quantized4BitMlpFixture::generate(
        runtime,
        hidden_channels,
        intermediate_channels,
        token_count,
    );
    let gate_up_shape =
        ProgramShape::new(hidden_channels, 2 * intermediate_channels, token_count).expect("shape");
    let gu_fixture =
        ProjectionFixture::with_fp16_weights(gate_up_shape, q4_mlp.gate_up_fp16.clone());
    let token_major_in = upload(
        runtime,
        &token_major(&gu_fixture),
        &[1, token_count as i32, hidden_channels as i32],
        MlxDtype::Float16,
    );
    let gu_dense_w = upload(
        runtime,
        &f16_bits_slice_to_f32(&q4_mlp.gate_up_fp16),
        &[(2 * intermediate_channels) as i32, hidden_channels as i32],
        MlxDtype::Float16,
    );
    let dn_dense_w = upload(
        runtime,
        &f16_bits_slice_to_f32(&q4_mlp.down_fp16),
        &[hidden_channels as i32, intermediate_channels as i32],
        MlxDtype::Float16,
    );
    let run_gpu_mlp = || {
        if compare_against_4bit {
            q4_mlp.run_gpu(runtime, compiled_swiglu, &token_major_in)
        } else {
            run_dense_fp16_mlp(
                runtime,
                compiled_swiglu,
                &token_major_in,
                &gu_dense_w,
                &dn_dense_w,
                (
                    hidden_channels as i32,
                    intermediate_channels as i32,
                    token_count as i32,
                ),
            )
        }
    };
    let gpu_ms = harness::time_mlx_gpu_milliseconds(runtime, label, || vec![run_gpu_mlp()]);
    let gpu_ref = harness::read_mlx_reference_f32(runtime, &run_gpu_mlp());
    MlpWeightsAndBaseline {
        gu_fp16: q4_mlp.gate_up_fp16,
        dn_fp16: q4_mlp.down_fp16,
        token_major_in,
        gpu_ms,
        gpu_ref,
    }
}

fn measure_whole_mlp(
    runtime: &MlxRuntime,
    compiled_swiglu: &MlxCompiledSwiGlu,
    directory: &Path,
    label: &str,
    (hidden_channels, intermediate_channels, token_count): (usize, usize, usize),
    compare_against_4bit: bool,
) -> ParityBenchmarkRow {
    let baseline = prepare_and_time_gpu_mlp(
        runtime,
        compiled_swiglu,
        label,
        (hidden_channels, intermediate_channels, token_count),
        compare_against_4bit,
    );
    let mlp_shape =
        ProgramShape::new(hidden_channels, hidden_channels, token_count).expect("shape");
    let sub_dir = tempfile::tempdir_in(directory).expect("subdir");
    let mut program = load_ml_program_mlp(
        mlp_shape,
        intermediate_channels,
        MlpFp16Weights {
            gate_and_up: &baseline.gu_fp16,
            down: &baseline.dn_fp16,
        },
        CONTRACTION_PART_WIDTH,
        CoreMlComputeUnits::CpuAndNeuralEngine,
        sub_dir.path(),
    )
    .expect("load MLP on ANE");
    let ane_run = time_single_feature_program_roundtrip(
        runtime,
        &mut program,
        &baseline.token_major_in,
        label,
    );
    let accuracy =
        harness::compare_mlx_against_reference(runtime, &baseline.gpu_ref, &ane_run.output);
    let weight_mib = (3 * hidden_channels * intermediate_channels * 2) as f64 / (1024.0 * 1024.0);
    ane_run.to_row(
        "Whole MLP",
        label,
        false,
        baseline.gpu_ms,
        accuracy,
        format!("weights={weight_mib:.0}MiB/layer"),
    )
}
