//! `CoreMlGraphProgram` against the real Core ML on the CPU: a graph the builder
//! writes compiles, loads, binds every named input and output, predicts, and
//! names its operations' placement (issue #2900).
//!
//! The builder's unit tests only read back the bytes they wrote, so these are the
//! contracts that Core ML itself accepts the programs. CPU compute units keep them
//! independent of the Neural Engine, so they hold on any Mac.

use std::path::{Path, PathBuf};
use std::time::Duration;

use neural_engine::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram, CoreMlProgramError};
use neural_engine::documents::mil_graph::MilGraph;
use neural_engine::documents::mil_graph_operations::{BinaryOperation, Reduction};
use neural_engine::documents::package_layout::write_named_ml_package;
use neural_engine::graph_interface::{GraphFeature, GraphInterface};
use neural_engine::weights::half_precision::{f16_bits_slice_to_f32, f32_slice_to_f16_bits};

const CHANNEL_COUNT: usize = 4;
const TOKEN_COUNT: usize = 3;
const FEATURE_ELEMENT_COUNT: usize = CHANNEL_COUNT * TOKEN_COUNT;

/// `left · right` through a channel softmax, and `left` summed over tokens: two
/// inputs and two outputs of different widths.
fn two_output_package(directory: &Path) -> (PathBuf, GraphInterface) {
    let mut graph = MilGraph::new();
    let left = graph.input(GraphFeature::new("left", CHANNEL_COUNT, TOKEN_COUNT).expect("valid"));
    let right = graph.input(GraphFeature::new("right", CHANNEL_COUNT, TOKEN_COUNT).expect("valid"));
    let product = graph
        .binary(BinaryOperation::Multiply, &left, &right)
        .expect("same shapes");
    let channel_softmax = graph.softmax(&product, 1).expect("axis 1 exists");
    let token_sum = graph
        .reduce(Reduction::Sum, &left, &[3])
        .expect("axis 3 exists");
    graph
        .output("channel_softmax", &channel_softmax)
        .expect("feature shaped");
    graph
        .output("token_sum", &token_sum)
        .expect("feature shaped");
    let (interface, contents) = graph.finish().expect("a complete program");
    let package_path =
        write_named_ml_package(directory, "two_outputs", &contents).expect("written package");
    (package_path, interface)
}

/// The two-output program loaded on the CPU.
fn loaded_on_the_cpu(directory: &Path) -> CoreMlGraphProgram {
    let (package_path, interface) = two_output_package(directory);
    CoreMlGraphProgram::load(&package_path, interface, CoreMlComputeUnits::CpuOnly)
        .expect("Core ML compiles and loads the graph")
}

/// Writes the sample channel-major inputs shared by sync and async CPU contracts.
fn write_sample_inputs(program: &mut CoreMlGraphProgram) {
    let mut left_values = Vec::with_capacity(FEATURE_ELEMENT_COUNT);
    for element_index in 0..FEATURE_ELEMENT_COUNT {
        left_values.push(element_index as f32 * 0.25);
    }
    let right_values = vec![1.0_f32; FEATURE_ELEMENT_COUNT];
    program
        .write_input("left", &f32_slice_to_f16_bits(&left_values))
        .expect("twelve values fit");
    program
        .write_input("right", &f32_slice_to_f16_bits(&right_values))
        .expect("twelve values fit");
}

fn assert_sample_token_sum(program: &CoreMlGraphProgram) {
    let mut token_sum_bits = vec![0_u16; CHANNEL_COUNT];
    program
        .read_output("token_sum", &mut token_sum_bits)
        .expect("four values");
    assert_eq!(
        f16_bits_slice_to_f32(&token_sum_bits),
        vec![0.75, 3.0, 5.25, 7.5]
    );
}

#[test]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs Core ML, which only macOS has"
)]
fn should_run_a_two_input_two_output_graph_on_the_cpu_and_match_the_reference() {
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let mut program = loaded_on_the_cpu(model_directory.path());
    write_sample_inputs(&mut program);

    program.predict().expect("the prediction runs");

    assert_sample_token_sum(&program);
    let mut softmax_bits = vec![0_u16; FEATURE_ELEMENT_COUNT];
    program
        .read_output("channel_softmax", &mut softmax_bits)
        .expect("twelve values");
    let softmax_values = f16_bits_slice_to_f32(&softmax_bits);
    for token_index in 0..TOKEN_COUNT {
        let mut token_total = 0.0_f32;
        for channel_index in 0..CHANNEL_COUNT {
            token_total += softmax_values[channel_index * TOKEN_COUNT + token_index];
        }
        assert!(
            (token_total - 1.0).abs() < 2e-3,
            "token {token_index}: {token_total}"
        );
    }
}

#[test]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs Core ML, which only macOS has"
)]
fn should_refuse_an_unknown_feature_or_the_wrong_element_count_both_ways() {
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let mut program = loaded_on_the_cpu(model_directory.path());
    let mut output_values = vec![0_u16; CHANNEL_COUNT + 1];

    assert!(matches!(
        program.write_input("middle", &[0; FEATURE_ELEMENT_COUNT]),
        Err(CoreMlProgramError::UnknownFeature(_))
    ));
    assert!(matches!(
        program.write_input("left", &[0; FEATURE_ELEMENT_COUNT - 1]),
        Err(CoreMlProgramError::ElementCountMismatch {
            expected: FEATURE_ELEMENT_COUNT,
            actual: 11
        })
    ));
    // An input's name is not an output's.
    assert!(matches!(
        program.read_output("left", &mut output_values[..CHANNEL_COUNT]),
        Err(CoreMlProgramError::UnknownFeature(_))
    ));
    assert!(matches!(
        program.read_output("token_sum", &mut output_values),
        Err(CoreMlProgramError::ElementCountMismatch {
            expected: CHANNEL_COUNT,
            actual: 5
        })
    ));
}

#[test]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs Core ML, which only macOS has"
)]
fn should_name_every_working_operation_in_the_placement_report() {
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let mut program = loaded_on_the_cpu(model_directory.path());

    let report = program.placement_report().expect("a compute plan");

    let mut operator_names = Vec::new();
    let mut has_softmax = false;
    for operation in &report.operations {
        has_softmax |= operation.operator_name.ends_with("softmax");
        operator_names.push(operation.operator_name.clone());
    }
    assert!(has_softmax, "{operator_names:?}");
    assert!(!report.has_operation_on_gpu());
}

#[test]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs Core ML, which only macOS has"
)]
fn should_refuse_an_interface_that_disagrees_with_the_model() {
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let (package_path, _) = two_output_package(model_directory.path());
    // Same names, but the program's left input is three tokens wide, not four.
    let wider_interface = GraphInterface::new(
        vec![
            GraphFeature::new("left", CHANNEL_COUNT, TOKEN_COUNT + 1).expect("valid"),
            GraphFeature::new("right", CHANNEL_COUNT, TOKEN_COUNT).expect("valid"),
        ],
        vec![
            GraphFeature::new("channel_softmax", CHANNEL_COUNT, TOKEN_COUNT).expect("valid"),
            GraphFeature::new("token_sum", CHANNEL_COUNT, 1).expect("valid"),
        ],
    )
    .expect("a valid interface");

    let load_result =
        CoreMlGraphProgram::load(&package_path, wider_interface, CoreMlComputeUnits::CpuOnly);

    assert!(matches!(load_result, Err(CoreMlProgramError::Load(_))));
}

#[test]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs Core ML, which only macOS has"
)]
fn should_support_async_prediction_surface_locking_and_compiled_file_management() {
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let kept_directory = tempfile::tempdir().expect("a destination directory");
    let kept_path = kept_directory.path().join("kept_graph.mlmodelc");
    let mut program = loaded_on_the_cpu(model_directory.path());
    write_sample_inputs(&mut program);

    program
        .predict_within(Duration::from_secs(30))
        .expect("asynchronous prediction succeeds");

    assert_sample_token_sum(&program);
    assert!(matches!(
        program.lock_output_surface("unknown_output"),
        Err(CoreMlProgramError::UnknownFeature(_))
    ));
    let locked_surface = program
        .lock_output_surface("token_sum")
        .expect("known output locks");
    drop(locked_surface);

    let interface = program.interface().clone();
    program
        .keep_compiled_model_files_at(&kept_path)
        .expect("compiled graph moves to destination");
    assert!(kept_path.is_dir());
    assert!(program.compiled_model_files_path().is_none());
    assert!(matches!(
        program.keep_compiled_model_files_at(&kept_directory.path().join("second.mlmodelc")),
        Err(CoreMlProgramError::NoCompiledModelFiles)
    ));
    program.discard_compiled_model_files();
    program
        .predict_within(Duration::from_secs(30))
        .expect("program remains usable after moving its compiled copy");

    let mut reloaded = CoreMlGraphProgram::load(&kept_path, interface, CoreMlComputeUnits::CpuOnly)
        .expect("kept compiled graph reloads");
    assert!(reloaded.compiled_model_files_path().is_none());
    assert!(matches!(
        reloaded.keep_compiled_model_files_at(&kept_directory.path().join("third.mlmodelc")),
        Err(CoreMlProgramError::NoCompiledModelFiles)
    ));
}

fn build_last_axis_slice_matmul_package(
    directory: &Path,
    rows: usize,
    total_columns: usize,
    slice_width: usize,
) -> (PathBuf, GraphInterface) {
    let mut graph = MilGraph::new();
    let matrix = graph.input(GraphFeature::new("matrix", rows, total_columns).expect("valid"));
    let rhs = graph.input(GraphFeature::new("rhs", slice_width, rows).expect("valid"));

    let left_slice = graph
        .slice_axis(&matrix, 3, 4, slice_width)
        .expect("offset 4 last-axis slice");
    let right_slice = graph
        .slice_axis(&matrix, 3, 12, slice_width)
        .expect("offset 12 last-axis slice");

    let left_2d = graph
        .reshape(&left_slice, &[rows, slice_width])
        .expect("2d left slice");
    let right_2d = graph
        .reshape(&right_slice, &[rows, slice_width])
        .expect("2d right slice");
    let rhs_2d = graph.reshape(&rhs, &[slice_width, rows]).expect("2d rhs");

    let left_product = graph
        .matmul(&left_2d, &rhs_2d, false, false)
        .expect("left matmul");
    let right_product = graph
        .matmul(&right_2d, &rhs_2d, false, false)
        .expect("right matmul");
    let summed = graph
        .binary(BinaryOperation::Add, &left_product, &right_product)
        .expect("sum matmul products");
    let output = graph
        .reshape(&summed, &[1, rows, 1, rows])
        .expect("feature output shape");
    graph.output("summed", &output).expect("valid output");

    let (interface, contents) = graph.finish().expect("valid program");
    let package_path =
        write_named_ml_package(directory, "last_axis_slice", &contents).expect("written package");
    (package_path, interface)
}

fn high_magnitude_slice_inputs(
    rows: usize,
    total_columns: usize,
    slice_width: usize,
) -> (Vec<u16>, Vec<u16>) {
    // Put large magnitudes (> 4,094) in sliced columns to exercise the pre-A16
    // Q.4 crop-DMA cliff while keeping dot products well below fp16 saturation.
    let mut matrix_values = vec![0.0_f32; rows * total_columns];
    for row_index in 0..rows {
        for column_index in 0..total_columns {
            matrix_values[row_index * total_columns + column_index] = match column_index {
                4 => 5000.0 + row_index as f32 * 4.0,
                12 => -6000.0 - row_index as f32 * 4.0,
                other => (other as f32 - 10.0) * 0.5 + row_index as f32 * 0.25,
            };
        }
    }
    let mut rhs_values = vec![0.0_f32; slice_width * rows];
    for inner_index in 0..slice_width {
        for out_col in 0..rows {
            rhs_values[inner_index * rows + out_col] = if inner_index == 0 {
                0.25
            } else {
                0.125 * ((inner_index + out_col) % 3) as f32
            };
        }
    }
    (
        f32_slice_to_f16_bits(&matrix_values),
        f32_slice_to_f16_bits(&rhs_values),
    )
}

/// Regression contract for issue #3467: two distinct nonzero last-axis slices
/// feeding downstream matmuls with magnitudes exceeding the pre-A16 4,094 Q.4
/// crop-DMA saturation threshold must execute accurately on the Neural Engine.
#[test]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs Core ML, which only macOS has"
)]
fn should_execute_multiple_nonzero_last_axis_slices_into_matmuls_accurately_on_neural_engine() {
    let rows = 16;
    let total_columns = 24;
    let slice_width = 8;
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let (package_path, interface) = build_last_axis_slice_matmul_package(
        model_directory.path(),
        rows,
        total_columns,
        slice_width,
    );
    let mut program = CoreMlGraphProgram::load(
        &package_path,
        interface,
        CoreMlComputeUnits::CpuAndNeuralEngine,
    )
    .expect("Core ML compiles and loads the routed last-axis slice graph");

    let (matrix_f16, rhs_f16) = high_magnitude_slice_inputs(rows, total_columns, slice_width);
    let matrix_ref = f16_bits_slice_to_f32(&matrix_f16);
    let rhs_ref = f16_bits_slice_to_f32(&rhs_f16);

    program
        .write_input("matrix", &matrix_f16)
        .expect("write matrix");
    program.write_input("rhs", &rhs_f16).expect("write rhs");
    program.predict().expect("ANE prediction succeeds");

    let mut actual_bits = vec![0_u16; rows * rows];
    program
        .read_output("summed", &mut actual_bits)
        .expect("read summed");
    let actual_values = f16_bits_slice_to_f32(&actual_bits);

    for row_index in 0..rows {
        for out_col in 0..rows {
            let mut left_sum = 0.0_f32;
            let mut right_sum = 0.0_f32;
            for inner_index in 0..slice_width {
                let rhs_value = rhs_ref[inner_index * rows + out_col];
                left_sum += matrix_ref[row_index * total_columns + 4 + inner_index] * rhs_value;
                right_sum += matrix_ref[row_index * total_columns + 12 + inner_index] * rhs_value;
            }
            // Each matmul accumulates in fp16 near magnitude ~1,500 (1 ULP =
            // 1.0) before addition; a wrong column or Q.4 saturation cliff
            // produces errors of >1,000 or ±inf.
            let expected = left_sum + right_sum;
            let actual = actual_values[row_index * rows + out_col];
            assert!(
                actual.is_finite() && (actual - expected).abs() <= 4.0,
                "row={row_index} col={out_col}: actual={actual} expected={expected}"
            );
        }
    }
}
