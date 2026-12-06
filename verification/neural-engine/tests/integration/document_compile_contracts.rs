//! Every model document compiled by the real Core ML and run on the CPU.
//!
//! The encoders' unit tests only read back the bytes they wrote, so a document
//! Core ML itself refuses would pass them. Limiting these to CPU compute units
//! keeps the contract independent of the Neural Engine, so it holds on any Mac.

use std::time::Duration;

use astronomical_neural_engine_research::accelerate_reference::reference_projection;
use astronomical_neural_engine_research::numerical_comparison::compare_values;
use neural_engine::core_ml::{CoreMlComputeUnits, CoreMlProgram, CoreMlProgramError};
use neural_engine::documents::mil_graph::MilGraph;
use neural_engine::documents::mil_graph_operations::UnaryOperation;
use neural_engine::documents::mlp::MlpFp16Weights;
use neural_engine::documents::mlp_stages::StageWeightEncoding;
use neural_engine::documents::package_layout::write_named_ml_package;
use neural_engine::documents::projection::MlProgramWeights;
use neural_engine::documents::rotated_mlp::{RotatedMlpLayout, RotatedMlpWeights};
use neural_engine::graph_interface::GraphFeature;
use neural_engine::program_shape::ProgramShape;
use neural_engine::weights::affine_quantized::{AffineQuantizedWeights, QuantizationLayout};
use neural_engine::weights::half_precision::{
    f16_bits_slice_to_f32, f32_slice_to_f16_bits, f32_to_f16_bits,
};
use test_harness::deterministic_values::{
    PROJECTION_WEIGHT_STANDARD_DEVIATION, bell_shaped_values,
};

use crate::support::journey_constants::MINIMUM_COSINE_SIMILARITY;
use crate::support::program_loading::{
    compile_ml_program_to, load_ml_program, load_ml_program_mlp, load_ml_program_rotated_mlp,
};

const INPUT_CHANNELS: usize = 8;
const OUTPUT_CHANNELS: usize = 4;
const TOKEN_COUNT: usize = 2;
const SINGLE_CONTRACTION_PART: usize = 1;
const WEIGHT_SEED: u64 = 0x5eed_c001;
const ACTIVATION_SEED: u64 = 0x5eed_c002;
const MLP_HIDDEN_CHANNELS: usize = 8;
const MLP_INTERMEDIATE_CHANNELS: usize = 16;
const MLP_PART_WIDTH: usize = 4;
const ROTATION_BLOCK_SIZE: usize = 4;
const ROWS_PER_LOOKUP_TABLE: usize = 4;
const EIGHT_BIT_CODES: u8 = 8;

fn projection_shape() -> ProgramShape {
    ProgramShape::new(INPUT_CHANNELS, OUTPUT_CHANNELS, TOKEN_COUNT).expect("valid shape")
}

fn projection_weights() -> Vec<f32> {
    bell_shaped_values(
        WEIGHT_SEED,
        OUTPUT_CHANNELS * INPUT_CHANNELS,
        PROJECTION_WEIGHT_STANDARD_DEVIATION,
    )
}

fn unit_activations(channel_count: usize) -> Vec<f32> {
    bell_shaped_values(ACTIVATION_SEED, channel_count * TOKEN_COUNT, 1.0)
}

fn predict_on_the_cpu(program: &mut CoreMlProgram, activations: &[f32]) -> Vec<f32> {
    program
        .write_activations(&f32_slice_to_f16_bits(activations))
        .expect("the activations fit the input surface");
    program.predict().expect("the CPU prediction runs");
    f16_bits_slice_to_f32(&program.read_projected().expect("the output reads back"))
}

fn assert_matches_reference(program: &mut CoreMlProgram, weights: &[f32]) {
    let activations = unit_activations(INPUT_CHANNELS);
    let projected = predict_on_the_cpu(program, &activations);
    let reference = reference_projection(projection_shape(), weights, &activations)
        .expect("the reference has matching sizes");
    let comparison = compare_values(&reference, &projected).expect("the outputs have one length");
    assert!(
        comparison.cosine_similarity >= MINIMUM_COSINE_SIMILARITY,
        "Core ML's result drifted from the reference: {comparison:?}"
    );
}

fn assert_all_finite_and_not_all_zero(output_values: &[f32]) {
    let mut has_nonzero_value = false;
    for output_value in output_values {
        assert!(output_value.is_finite(), "the output holds {output_value}");
        has_nonzero_value = has_nonzero_value || *output_value != 0.0;
    }
    assert!(has_nonzero_value, "the output is entirely zero");
}

#[test]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs Core ML, which only macOS has"
)]
fn should_compile_and_run_an_ml_program_with_fp16_weights() {
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let weights = projection_weights();
    let fp16_weights = f32_slice_to_f16_bits(&weights);

    let mut program = load_ml_program(
        projection_shape(),
        MlProgramWeights::Fp16(&fp16_weights),
        CoreMlComputeUnits::CpuOnly,
        SINGLE_CONTRACTION_PART,
        model_directory.path(),
    )
    .expect("Core ML accepts the program");

    assert_matches_reference(&mut program, &weights);
}

#[test]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs Core ML, which only macOS has"
)]
fn should_compile_and_run_an_ml_program_split_into_contraction_parts() {
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let weights = projection_weights();
    let fp16_weights = f32_slice_to_f16_bits(&weights);

    let mut program = load_ml_program(
        projection_shape(),
        MlProgramWeights::Fp16(&fp16_weights),
        CoreMlComputeUnits::CpuOnly,
        2,
        model_directory.path(),
    )
    .expect("Core ML accepts the split program");

    assert_matches_reference(&mut program, &weights);
}

#[test]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs Core ML, which only macOS has"
)]
fn should_compile_and_run_an_ml_program_with_lookup_table_weights() {
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let quantized_weights = AffineQuantizedWeights::quantize(
        &projection_weights(),
        OUTPUT_CHANNELS,
        INPUT_CHANNELS,
        QuantizationLayout {
            code_bits: EIGHT_BIT_CODES,
            block_output_rows: OUTPUT_CHANNELS,
            block_input_columns: INPUT_CHANNELS,
        },
    )
    .expect("the weights cut into one block");

    let mut program = load_ml_program(
        projection_shape(),
        MlProgramWeights::LookupTable(&quantized_weights),
        CoreMlComputeUnits::CpuOnly,
        SINGLE_CONTRACTION_PART,
        model_directory.path(),
    )
    .expect("Core ML accepts the compressed program");

    assert_matches_reference(
        &mut program,
        &f16_bits_slice_to_f32(&quantized_weights.dequantized_fp16()),
    );
}

#[test]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs Core ML, which only macOS has"
)]
fn should_compile_and_run_a_whole_mlp_program() {
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let shape = ProgramShape::new(MLP_HIDDEN_CHANNELS, MLP_HIDDEN_CHANNELS, TOKEN_COUNT)
        .expect("valid shape");

    let mut program = load_ml_program_mlp(
        shape,
        MLP_INTERMEDIATE_CHANNELS,
        MlpFp16Weights {
            gate_and_up: &vec![
                f32_to_f16_bits(0.25);
                2 * MLP_INTERMEDIATE_CHANNELS * MLP_HIDDEN_CHANNELS
            ],
            down: &vec![f32_to_f16_bits(0.25); MLP_HIDDEN_CHANNELS * MLP_INTERMEDIATE_CHANNELS],
        },
        MLP_PART_WIDTH,
        CoreMlComputeUnits::CpuOnly,
        model_directory.path(),
    )
    .expect("Core ML accepts the MLP program");

    assert_all_finite_and_not_all_zero(&predict_on_the_cpu(
        &mut program,
        &unit_activations(MLP_HIDDEN_CHANNELS),
    ));
}

#[test]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs Core ML, which only macOS has"
)]
fn should_compile_and_run_a_rotated_mlp_program() {
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let layout = RotatedMlpLayout {
        shape: ProgramShape::new(MLP_HIDDEN_CHANNELS, MLP_HIDDEN_CHANNELS, TOKEN_COUNT)
            .expect("valid shape"),
        intermediate_channels: MLP_INTERMEDIATE_CHANNELS,
        contraction_part_width: MLP_PART_WIDTH,
        rotation_block_size: ROTATION_BLOCK_SIZE,
        weight_encoding: StageWeightEncoding::SharedLookupTables {
            rows_per_table: ROWS_PER_LOOKUP_TABLE,
        },
    };

    let mut program = load_ml_program_rotated_mlp(
        layout,
        RotatedMlpWeights {
            gate_and_up: &vec![
                f32_to_f16_bits(0.25);
                2 * MLP_INTERMEDIATE_CHANNELS * MLP_HIDDEN_CHANNELS
            ],
            down: &vec![f32_to_f16_bits(0.25); MLP_HIDDEN_CHANNELS * MLP_INTERMEDIATE_CHANNELS],
            intermediate_signs: &[f32_to_f16_bits(1.0); MLP_INTERMEDIATE_CHANNELS],
        },
        CoreMlComputeUnits::CpuOnly,
        model_directory.path(),
    )
    .expect("Core ML accepts the rotated program");

    assert_all_finite_and_not_all_zero(&predict_on_the_cpu(
        &mut program,
        &unit_activations(MLP_HIDDEN_CHANNELS),
    ));
}

#[test]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs Core ML, which only macOS has"
)]
fn should_load_a_program_compiled_earlier_and_leave_its_files_in_place() {
    let scratch_directory = tempfile::tempdir().expect("a scratch directory");
    let kept_program_path = scratch_directory.path().join("kept/program.mlmodelc");
    let weights = projection_weights();
    let fp16_weights = f32_slice_to_f16_bits(&weights);
    compile_ml_program_to(
        projection_shape(),
        MlProgramWeights::Fp16(&fp16_weights),
        SINGLE_CONTRACTION_PART,
        scratch_directory.path(),
        &kept_program_path,
    )
    .expect("Core ML compiles the program");

    let mut program = CoreMlProgram::load_from_path(
        &kept_program_path,
        projection_shape(),
        CoreMlComputeUnits::CpuOnly,
    )
    .expect("the kept program loads");
    assert_matches_reference(&mut program, &weights);
    drop(program);

    assert!(kept_program_path.is_dir());
}

#[test]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs Core ML, which only macOS has"
)]
fn should_match_the_reference_with_asynchronous_prediction_writing_the_output_surface() {
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let weights = projection_weights();
    let fp16_weights = f32_slice_to_f16_bits(&weights);
    let mut program = load_ml_program(
        projection_shape(),
        MlProgramWeights::Fp16(&fp16_weights),
        CoreMlComputeUnits::CpuOnly,
        SINGLE_CONTRACTION_PART,
        model_directory.path(),
    )
    .expect("Core ML accepts the program");
    let activations = unit_activations(INPUT_CHANNELS);
    program
        .write_activations(&f32_slice_to_f16_bits(&activations))
        .expect("activations fit the input surface");

    program
        .predict_within(Duration::from_secs(30))
        .expect("asynchronous prediction writes into the output surface");

    let projected = f16_bits_slice_to_f32(&program.read_projected().expect("output reads back"));
    let reference = reference_projection(projection_shape(), &weights, &activations)
        .expect("reference sizes match");
    let comparison = compare_values(&reference, &projected).expect("matching output length");
    assert!(
        comparison.cosine_similarity >= MINIMUM_COSINE_SIMILARITY,
        "asynchronous Core ML result drifted from reference: {comparison:?}"
    );
}

#[test]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs Core ML, which only macOS has"
)]
fn should_fail_sync_and_async_prediction_when_core_ml_does_not_write_the_projected_surface() {
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let mut graph = MilGraph::new();
    let activations =
        graph.input(GraphFeature::new("activations", INPUT_CHANNELS, TOKEN_COUNT).expect("valid"));
    let other_output = graph
        .unary(UnaryOperation::Sigmoid, &activations)
        .expect("valid unary op");
    graph
        .output("other_output", &other_output)
        .expect("feature shaped");
    let (_interface, contents) = graph.finish().expect("complete program");
    let package_path =
        write_named_ml_package(model_directory.path(), "wrong_output_name", &contents)
            .expect("package writes");
    let sigmoid_program_shape =
        ProgramShape::new(INPUT_CHANNELS, INPUT_CHANNELS, TOKEN_COUNT).expect("valid shape");
    let mut program = CoreMlProgram::load_from_path_without_placement_check(
        &package_path,
        sigmoid_program_shape,
        CoreMlComputeUnits::CpuOnly,
    )
    .expect("program loads before prediction checks outputBackings");

    let sync_outcome = program.predict();
    assert!(
        matches!(sync_outcome, Err(CoreMlProgramError::Prediction(_))),
        "synchronous prediction must fail when projected is absent: {sync_outcome:?}"
    );

    let async_outcome = program.predict_within(Duration::from_secs(30));
    assert!(
        matches!(async_outcome, Err(CoreMlProgramError::Prediction(_))),
        "asynchronous prediction must fail when projected is absent: {async_outcome:?}"
    );
}

#[test]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs Core ML, which only macOS has"
)]
fn should_fail_prediction_when_core_ml_declines_a_mismatched_output_backing() {
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let weights = projection_weights();
    let fp16_weights = f32_slice_to_f16_bits(&weights);
    let package_contents = neural_engine::documents::projection::encode_ml_program_projection(
        projection_shape(),
        MlProgramWeights::Fp16(&fp16_weights),
        SINGLE_CONTRACTION_PART,
    )
    .expect("projection encodes");
    let package_path = write_named_ml_package(
        model_directory.path(),
        "mismatched_backing",
        &package_contents,
    )
    .expect("package writes");
    // Program writes [1, 4, 1, 2] to "projected", while the bridge allocates an [1, 8, 1, 2] surface.
    let wider_output_shape =
        ProgramShape::new(INPUT_CHANNELS, OUTPUT_CHANNELS * 2, TOKEN_COUNT).expect("valid shape");
    let mut program = CoreMlProgram::load_from_path_without_placement_check(
        &package_path,
        wider_output_shape,
        CoreMlComputeUnits::CpuOnly,
    )
    .expect("program loads with wider output surface");

    let sync_error = program
        .predict()
        .expect_err("synchronous prediction must fail when Core ML declines the output backing");
    let async_error = program
        .predict_within(Duration::from_secs(30))
        .expect_err("asynchronous prediction must fail when Core ML declines the output backing");
    let CoreMlProgramError::Prediction(sync_message) = sync_error else {
        panic!("expected prediction error, got {sync_error:?}");
    };
    let CoreMlProgramError::Prediction(async_message) = async_error else {
        panic!("expected prediction error, got {async_error:?}");
    };
    assert!(
        matches!(
            sync_message.as_str(),
            message if message.contains("does not match the shape")
                || message.contains("did not write projected into its surface")
        ),
        "unexpected sync failure message: {sync_message}"
    );
    assert!(
        matches!(
            async_message.as_str(),
            message if message.contains("does not match the shape")
                || message.contains("did not write projected into its surface")
        ),
        "unexpected async failure message: {async_message}"
    );
}

#[test]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs Core ML, which only macOS has"
)]
fn should_verify_projected_backing_identity_on_passthrough_graph() {
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let mut graph = MilGraph::new();
    let activations =
        graph.input(GraphFeature::new("activations", INPUT_CHANNELS, TOKEN_COUNT).expect("valid"));
    graph
        .output("projected", &activations)
        .expect("feature shaped");
    let (_interface, contents) = graph.finish().expect("complete program");
    let package_path =
        write_named_ml_package(model_directory.path(), "passthrough_projected", &contents)
            .expect("package writes");
    let passthrough_shape =
        ProgramShape::new(INPUT_CHANNELS, INPUT_CHANNELS, TOKEN_COUNT).expect("valid shape");
    let mut program = CoreMlProgram::load_from_path_without_placement_check(
        &package_path,
        passthrough_shape,
        CoreMlComputeUnits::CpuOnly,
    )
    .expect("passthrough program loads");
    let input_activations = unit_activations(INPUT_CHANNELS);
    program
        .write_activations(&f32_slice_to_f16_bits(&input_activations))
        .expect("activations fit");

    // On a zero-op passthrough Core ML may return the input buffer instead of
    // writing output_pixel_buffer; either it honors the output backing or the
    // bridge must reject it with the surface-backing error rather than reading zeros.
    let expected_fp16_values = f16_bits_slice_to_f32(&f32_slice_to_f16_bits(&input_activations));
    let sync_outcome = program.predict();
    assert_passthrough_prediction_outcome(&program, sync_outcome, &expected_fp16_values);
    let async_outcome = program.predict_within(Duration::from_secs(30));
    assert_passthrough_prediction_outcome(&program, async_outcome, &expected_fp16_values);
}

fn assert_passthrough_prediction_outcome(
    program: &CoreMlProgram,
    prediction_outcome: Result<Duration, CoreMlProgramError>,
    expected_fp16_values: &[f32],
) {
    match prediction_outcome {
        Ok(_) => {
            let projected =
                f16_bits_slice_to_f32(&program.read_projected().expect("output reads back"));
            assert_eq!(projected, expected_fp16_values);
        }
        Err(CoreMlProgramError::Prediction(message)) => {
            assert!(
                message.contains("did not write projected into its surface"),
                "unexpected passthrough prediction error: {message}"
            );
        }
        Err(other_error) => panic!("unexpected error variant: {other_error:?}"),
    }
}
