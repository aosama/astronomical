//! Data passing between MLX and a loaded program, which serving relies on and
//! which holds the crate's only raw MLX calls.
//!
//! The program runs on the CPU, because the hand-off's layout and ownership rules
//! do not depend on which engine produced the output. Tokens stay at a multiple of
//! 64, the alignment that lets MLX read the surface as one array.
//!
//! These are ignored because the MLX runtime needs its compiled Metal library
//! beside the test executable, and the archive CI runs tests from does not carry
//! it. Run them with `cargo test-neural-engine-journeys --filter mlx_hand_off`.

use mlx_bridge::{MlxArray, MlxDtype};
use neural_engine::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram, CoreMlProgram};
use neural_engine::documents::mil_graph::MilGraph;
use neural_engine::documents::mil_graph_operations::BinaryOperation;
use neural_engine::documents::projection::MlProgramWeights;
use neural_engine::graph_interface::GraphFeature;
use neural_engine::mlx_hand_off::{
    MlxHandOffError, OutputHandOff, SplitAxis, channel_major_fp16, graph_output_as_channel_major,
    merge_surface_with_gpu_slice, surface_as_token_major, write_graph_input_fp16,
    write_prepared_input,
};
use neural_engine::program_shape::ProgramShape;
use neural_engine::weights::half_precision::f32_to_f16_bits;
use runtime_integration::MlxRuntime;
use serial_test::serial;

use crate::support::graph_program_loading::loaded_on_the_cpu;
use crate::support::mlx_projection::{initialize_runtime, upload};
use crate::support::program_loading::load_ml_program;

const CHANNEL_COUNT: usize = 4;
const ALIGNED_TOKEN_COUNT: usize = 64;
const SINGLE_CONTRACTION_PART: usize = 1;

/// `[channels][channels]` with ones on the diagonal, so the program's output is
/// its input and a wrong layout shows up as wrong values.
fn identity_weights(channel_count: usize) -> Vec<u16> {
    let mut fp16_weights = vec![0_u16; channel_count * channel_count];
    for channel_index in 0..channel_count {
        fp16_weights[channel_index * channel_count + channel_index] = f32_to_f16_bits(1.0);
    }
    fp16_weights
}

fn load_identity_program(token_count: usize, model_directory: &std::path::Path) -> CoreMlProgram {
    load_ml_program(
        ProgramShape::new(CHANNEL_COUNT, CHANNEL_COUNT, token_count).expect("valid shape"),
        MlProgramWeights::Fp16(&identity_weights(CHANNEL_COUNT)),
        CoreMlComputeUnits::CpuOnly,
        SINGLE_CONTRACTION_PART,
        model_directory,
    )
    .expect("Core ML accepts the identity program")
}

fn counting_values(token_count: usize) -> Vec<f32> {
    let mut token_major_values = Vec::with_capacity(token_count * CHANNEL_COUNT);
    for value_index in 0..token_count * CHANNEL_COUNT {
        token_major_values.push(value_index as f32);
    }
    token_major_values
}

fn prepared_activations(runtime: &MlxRuntime, token_major: &MlxArray) -> MlxArray {
    let prepared = channel_major_fp16(runtime, token_major).expect("the reorder builds");
    runtime
        .evaluate_arrays(&[&prepared])
        .expect("the reorder evaluates");
    prepared
}

fn run_identity_program(runtime: &MlxRuntime, program: &mut CoreMlProgram, token_count: usize) {
    let token_major = upload(
        runtime,
        &counting_values(token_count),
        &[1, token_count as i32, CHANNEL_COUNT as i32],
        MlxDtype::Float32,
    );
    write_prepared_input(&prepared_activations(runtime, &token_major), program)
        .expect("the activations fit the input surface");
    program.predict().expect("the CPU prediction runs");
}

fn values_of(runtime: &MlxRuntime, values: &MlxArray) -> Vec<f32> {
    let single_precision = runtime
        .astype(values, MlxDtype::Float32)
        .expect("the values convert");
    runtime
        .array_to_vec_f32(&single_precision)
        .expect("the values read back")
}

#[test]
#[ignore = "needs the MLX runtime; run through cargo test-neural-engine-journeys"]
#[serial]
fn should_reorder_token_major_activations_into_channel_major_fp16() {
    let runtime = initialize_runtime();
    let token_major = upload(
        &runtime,
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        &[1, 2, 3],
        MlxDtype::Float32,
    );

    let prepared = prepared_activations(&runtime, &token_major);

    assert_eq!(prepared.dtype(), MlxDtype::Float16);
    assert_eq!(prepared.shape(), [3, 2]);
    assert_eq!(
        values_of(&runtime, &prepared),
        [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    );
}

#[test]
#[ignore = "needs the MLX runtime; run through cargo test-neural-engine-journeys"]
#[serial]
fn should_refuse_activations_that_are_not_fp16() {
    let runtime = initialize_runtime();
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let mut program = load_identity_program(ALIGNED_TOKEN_COUNT, model_directory.path());
    let single_precision = upload(
        &runtime,
        &counting_values(ALIGNED_TOKEN_COUNT),
        &[CHANNEL_COUNT as i32, ALIGNED_TOKEN_COUNT as i32],
        MlxDtype::Float32,
    );

    let write_result = write_prepared_input(&single_precision, &mut program);

    assert!(matches!(
        write_result,
        Err(MlxHandOffError::PreparedActivationsNotContiguous)
    ));
}

#[test]
#[ignore = "needs the MLX runtime; run through cargo test-neural-engine-journeys"]
#[serial]
fn should_refuse_prepared_activations_of_the_wrong_size() {
    let runtime = initialize_runtime();
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let mut program = load_identity_program(ALIGNED_TOKEN_COUNT, model_directory.path());
    let too_few_tokens = upload(
        &runtime,
        &counting_values(1),
        &[1, 1, CHANNEL_COUNT as i32],
        MlxDtype::Float32,
    );

    let write_result = write_prepared_input(
        &prepared_activations(&runtime, &too_few_tokens),
        &mut program,
    );

    assert!(matches!(write_result, Err(MlxHandOffError::Program(_))));
}

#[test]
#[ignore = "needs the MLX runtime; run through cargo test-neural-engine-journeys"]
#[serial]
fn should_return_the_program_output_as_token_major_in_both_hand_off_forms() {
    let runtime = initialize_runtime();
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let mut program = load_identity_program(ALIGNED_TOKEN_COUNT, model_directory.path());
    let first_values = counting_values(ALIGNED_TOKEN_COUNT);
    let second_values: Vec<f32> = first_values.iter().map(|value| -value).collect();
    let first_input = upload(
        &runtime,
        &first_values,
        &[1, ALIGNED_TOKEN_COUNT as i32, CHANNEL_COUNT as i32],
        MlxDtype::Float32,
    );
    let second_input = upload(
        &runtime,
        &second_values,
        &[1, ALIGNED_TOKEN_COUNT as i32, CHANNEL_COUNT as i32],
        MlxDtype::Float32,
    );

    for result_dtype in [MlxDtype::Float16, MlxDtype::BFloat16, MlxDtype::Float32] {
        for output_hand_off in [OutputHandOff::CopiedSurface, OutputHandOff::ZeroCopySurface] {
            write_prepared_input(&prepared_activations(&runtime, &first_input), &mut program)
                .expect("write first input");
            program.predict().expect("first CPU prediction");
            let token_major =
                surface_as_token_major(&runtime, &program, result_dtype, output_hand_off)
                    .expect("the surface reaches MLX");

            // Overwrite the surface to verify `token_major` owns independent storage.
            write_prepared_input(&prepared_activations(&runtime, &second_input), &mut program)
                .expect("write second input");
            program.predict().expect("second CPU prediction");

            assert_eq!(token_major.dtype(), result_dtype);
            assert_eq!(
                token_major.shape(),
                [1, ALIGNED_TOKEN_COUNT as i32, CHANNEL_COUNT as i32]
            );
            let expected = values_of(
                &runtime,
                &runtime
                    .astype(&first_input, result_dtype)
                    .expect("cast expected"),
            );
            assert_eq!(values_of(&runtime, &token_major), expected);
        }
    }
}

#[test]
#[ignore = "needs the MLX runtime; run through cargo test-neural-engine-journeys"]
#[serial]
fn should_refuse_a_surface_whose_rows_are_padded() {
    let runtime = initialize_runtime();
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let unaligned_token_count = 3;
    let mut program = load_identity_program(unaligned_token_count, model_directory.path());
    run_identity_program(&runtime, &mut program, unaligned_token_count);

    let hand_off_result = surface_as_token_major(
        &runtime,
        &program,
        MlxDtype::Float32,
        OutputHandOff::CopiedSurface,
    );

    assert!(matches!(
        hand_off_result,
        Err(MlxHandOffError::PaddedOutputSurface)
    ));
}

#[test]
#[ignore = "needs the MLX runtime; run through cargo test-neural-engine-journeys"]
#[serial]
fn should_merge_the_program_output_before_a_gpu_slice_along_tokens() {
    let runtime = initialize_runtime();
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let mut program = load_identity_program(ALIGNED_TOKEN_COUNT, model_directory.path());
    run_identity_program(&runtime, &mut program, ALIGNED_TOKEN_COUNT);
    let gpu_tokens = upload(
        &runtime,
        &[-1.0; CHANNEL_COUNT],
        &[1, 1, CHANNEL_COUNT as i32],
        MlxDtype::Float32,
    );

    let merged = merge_surface_with_gpu_slice(
        &runtime,
        &program,
        &gpu_tokens,
        SplitAxis::Tokens,
        OutputHandOff::CopiedSurface,
    )
    .expect("the two engines' tokens merge");

    assert_eq!(
        merged.shape(),
        [1, ALIGNED_TOKEN_COUNT as i32 + 1, CHANNEL_COUNT as i32]
    );
    let mut expected_values = counting_values(ALIGNED_TOKEN_COUNT);
    expected_values.extend([-1.0; CHANNEL_COUNT]);
    assert_eq!(values_of(&runtime, &merged), expected_values);
}

#[test]
#[ignore = "needs the MLX runtime; run through cargo test-neural-engine-journeys"]
#[serial]
fn should_merge_the_program_output_before_a_gpu_slice_along_channels() {
    let runtime = initialize_runtime();
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let mut program = load_identity_program(ALIGNED_TOKEN_COUNT, model_directory.path());
    run_identity_program(&runtime, &mut program, ALIGNED_TOKEN_COUNT);
    let gpu_channels = upload(
        &runtime,
        &[-1.0; ALIGNED_TOKEN_COUNT],
        &[1, ALIGNED_TOKEN_COUNT as i32, 1],
        MlxDtype::Float32,
    );

    let merged = merge_surface_with_gpu_slice(
        &runtime,
        &program,
        &gpu_channels,
        SplitAxis::Channels,
        OutputHandOff::CopiedSurface,
    )
    .expect("the two engines' channels merge");

    assert_eq!(
        merged.shape(),
        [1, ALIGNED_TOKEN_COUNT as i32, CHANNEL_COUNT as i32 + 1]
    );
}

const REVERSED_STRIDE: i64 = -1;

/// A `[channels, tokens]` fp16 array in one row-major buffer, evaluated so its strides
/// are final. Every view below is cut from it.
fn evaluated_fp16_base(runtime: &MlxRuntime) -> MlxArray {
    let single_precision = upload(
        runtime,
        &counting_values(ALIGNED_TOKEN_COUNT),
        &[CHANNEL_COUNT as i32, ALIGNED_TOKEN_COUNT as i32],
        MlxDtype::Float32,
    );
    let half_precision = runtime
        .astype(&single_precision, MlxDtype::Float16)
        .expect("the base converts to fp16");
    evaluate_one(runtime, &half_precision);
    half_precision
}

fn evaluate_one(runtime: &MlxRuntime, array: &MlxArray) {
    runtime
        .evaluate_arrays(&[array])
        .expect("the array evaluates");
}

/// Each view must read in a different order than its storage, so each is refused
/// instead of being copied byte for byte.
fn assert_refused_as_not_contiguous(runtime: &MlxRuntime, view: &MlxArray) {
    evaluate_one(runtime, view);
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let mut program = load_identity_program(ALIGNED_TOKEN_COUNT, model_directory.path());

    let write_result = write_prepared_input(view, &mut program);

    assert!(matches!(
        write_result,
        Err(MlxHandOffError::PreparedActivationsNotContiguous)
    ));
}

#[test]
#[ignore = "needs the MLX runtime; run through cargo test-neural-engine-journeys"]
#[serial]
fn should_accept_a_row_contiguous_fp16_array() {
    let runtime = initialize_runtime();
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let mut program = load_identity_program(ALIGNED_TOKEN_COUNT, model_directory.path());
    let base = evaluated_fp16_base(&runtime);

    assert_eq!(base.strides(), [ALIGNED_TOKEN_COUNT as i64, 1]);
    assert!(write_prepared_input(&base, &mut program).is_ok());
}

#[test]
#[ignore = "needs the MLX runtime; run through cargo test-neural-engine-journeys"]
#[serial]
fn should_refuse_a_transposed_fp16_view() {
    let runtime = initialize_runtime();
    let transposed = runtime
        .transpose_axes(&evaluated_fp16_base(&runtime), &[1, 0])
        .expect("the transpose builds");
    evaluate_one(&runtime, &transposed);

    assert_eq!(transposed.strides(), [1, ALIGNED_TOKEN_COUNT as i64]);
    assert_refused_as_not_contiguous(&runtime, &transposed);
}

#[test]
#[ignore = "needs the MLX runtime; run through cargo test-neural-engine-journeys"]
#[serial]
fn should_refuse_a_column_slice_of_a_wider_fp16_array() {
    let runtime = initialize_runtime();
    let left_half = runtime
        .slice(
            &evaluated_fp16_base(&runtime),
            &[0, 0],
            &[CHANNEL_COUNT as i32, ALIGNED_TOKEN_COUNT as i32 / 2],
            &[1, 1],
        )
        .expect("the slice builds");
    evaluate_one(&runtime, &left_half);

    // The rows are half as wide as the buffer's, so the row stride no longer matches.
    assert_eq!(left_half.strides(), [ALIGNED_TOKEN_COUNT as i64, 1]);
    assert_refused_as_not_contiguous(&runtime, &left_half);
}

#[test]
#[ignore = "needs the MLX runtime; run through cargo test-neural-engine-journeys"]
#[serial]
fn should_refuse_an_fp16_view_reversed_along_its_last_axis() {
    let runtime = initialize_runtime();
    let reversed = runtime
        .flip_axes(&evaluated_fp16_base(&runtime), &[1])
        .expect("the flip builds");
    evaluate_one(&runtime, &reversed);

    assert_eq!(reversed.strides()[1], REVERSED_STRIDE);
    assert_refused_as_not_contiguous(&runtime, &reversed);
}

#[test]
#[ignore = "needs the MLX runtime; run through cargo test-neural-engine-journeys"]
#[serial]
fn should_refuse_an_fp16_view_reversed_along_its_first_axis() {
    let runtime = initialize_runtime();
    let reversed = runtime
        .flip_axes(&evaluated_fp16_base(&runtime), &[0])
        .expect("the flip builds");
    evaluate_one(&runtime, &reversed);

    assert_eq!(reversed.strides(), [-(ALIGNED_TOKEN_COUNT as i64), 1]);
    assert_refused_as_not_contiguous(&runtime, &reversed);
}

/// Builds a CPU-only multi-feature identity graph (`y = x + 0`) to verify
/// `write_graph_input_fp16` and `graph_output_as_channel_major` ownership rules.
fn load_identity_graph_program(
    token_count: usize,
    model_directory: &std::path::Path,
) -> CoreMlGraphProgram {
    let mut graph = MilGraph::new();
    let input = graph.input(GraphFeature::new("x", CHANNEL_COUNT, token_count).expect("valid x"));
    let zero = graph.fp16_scalar(0.0);
    let output = graph
        .binary(BinaryOperation::Add, &input, &zero)
        .expect("identity add");
    graph.output("y", &output).expect("register output");
    loaded_on_the_cpu(graph, model_directory, "identity_graph")
}

fn fp16_channel_major_values(runtime: &MlxRuntime, values: &[f32], token_count: usize) -> MlxArray {
    let f32_array = upload(
        runtime,
        values,
        &[CHANNEL_COUNT as i32, token_count as i32],
        MlxDtype::Float32,
    );
    let fp16_array = runtime
        .astype(&f32_array, MlxDtype::Float16)
        .expect("cast to fp16");
    evaluate_one(runtime, &fp16_array);
    fp16_array
}

#[test]
#[ignore = "needs the MLX runtime; run through cargo test-neural-engine-journeys"]
#[serial]
fn should_round_trip_graph_program_surfaces_into_independent_owned_arrays() {
    let runtime = initialize_runtime();
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let mut program = load_identity_graph_program(ALIGNED_TOKEN_COUNT, model_directory.path());
    let first_values = counting_values(ALIGNED_TOKEN_COUNT);
    let second_values: Vec<f32> = first_values.iter().map(|value| -value).collect();
    let first_input = fp16_channel_major_values(&runtime, &first_values, ALIGNED_TOKEN_COUNT);
    let second_input = fp16_channel_major_values(&runtime, &second_values, ALIGNED_TOKEN_COUNT);

    // Covers both same-dtype copy (`Float16`) and single-pass `astype`
    // (`BFloat16`, `Float32`) across zero-copy and copied IOSurface hand-offs.
    for result_dtype in [MlxDtype::Float16, MlxDtype::BFloat16, MlxDtype::Float32] {
        for output_hand_off in [OutputHandOff::ZeroCopySurface, OutputHandOff::CopiedSurface] {
            write_graph_input_fp16(&first_input, &mut program, "x").expect("write first input");
            program.predict().expect("first CPU graph prediction");
            let first_output = graph_output_as_channel_major(
                &runtime,
                &program,
                "y",
                result_dtype,
                output_hand_off,
            )
            .expect("read graph output surface");

            // Overwrite the output IOSurface with a second prediction to prove
            // `first_output` owns independent storage and never aliases the surface.
            write_graph_input_fp16(&second_input, &mut program, "x").expect("write second input");
            program.predict().expect("second CPU graph prediction");

            assert_eq!(first_output.dtype(), result_dtype);
            assert_eq!(
                first_output.shape(),
                [CHANNEL_COUNT as i32, ALIGNED_TOKEN_COUNT as i32]
            );
            let expected_values = values_of(
                &runtime,
                &runtime
                    .astype(&first_input, result_dtype)
                    .expect("cast reference"),
            );
            assert_eq!(values_of(&runtime, &first_output), expected_values);
        }
    }
}

#[test]
#[ignore = "needs the MLX runtime; run through cargo test-neural-engine-journeys"]
#[serial]
fn should_refuse_invalid_graph_input_layout_dtype_or_feature_name() {
    let runtime = initialize_runtime();
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let mut program = load_identity_graph_program(ALIGNED_TOKEN_COUNT, model_directory.path());

    let wrong_dtype = upload(
        &runtime,
        &counting_values(ALIGNED_TOKEN_COUNT),
        &[CHANNEL_COUNT as i32, ALIGNED_TOKEN_COUNT as i32],
        MlxDtype::Float32,
    );
    assert!(matches!(
        write_graph_input_fp16(&wrong_dtype, &mut program, "x"),
        Err(MlxHandOffError::PreparedActivationsNotContiguous)
    ));

    let transposed = runtime
        .transpose_axes(&evaluated_fp16_base(&runtime), &[1, 0])
        .expect("transpose view");
    evaluate_one(&runtime, &transposed);
    assert!(matches!(
        write_graph_input_fp16(&transposed, &mut program, "x"),
        Err(MlxHandOffError::PreparedActivationsNotContiguous)
    ));

    let valid_input = evaluated_fp16_base(&runtime);
    assert!(matches!(
        write_graph_input_fp16(&valid_input, &mut program, "missing_input"),
        Err(MlxHandOffError::Program(_))
    ));
}

#[test]
#[ignore = "needs the MLX runtime; run through cargo test-neural-engine-journeys"]
#[serial]
fn should_refuse_padded_graph_output_surface() {
    let runtime = initialize_runtime();
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let unaligned_token_count = 3;
    let mut program = load_identity_graph_program(unaligned_token_count, model_directory.path());
    let input = fp16_channel_major_values(
        &runtime,
        &counting_values(unaligned_token_count),
        unaligned_token_count,
    );
    write_graph_input_fp16(&input, &mut program, "x").expect("write unaligned input");
    program.predict().expect("predict unaligned graph");

    let read_result = graph_output_as_channel_major(
        &runtime,
        &program,
        "y",
        MlxDtype::BFloat16,
        OutputHandOff::ZeroCopySurface,
    );

    assert!(matches!(
        read_result,
        Err(MlxHandOffError::PaddedOutputSurface)
    ));
}
