//! `CoreMlGraphProgram` against the real Core ML on the CPU: a graph the builder
//! writes compiles, loads, binds every named input and output, predicts, and
//! names its operations' placement (issue #2900).
//!
//! The builder's unit tests only read back the bytes they wrote, so these are the
//! contracts that Core ML itself accepts the programs. CPU compute units keep them
//! independent of the Neural Engine, so they hold on any Mac.

use std::path::{Path, PathBuf};

use neural_engine::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram, CoreMlProgramError};
use neural_engine::documents::mil_graph::MilGraph;
use neural_engine::documents::mil_graph_operations::{BinaryOperation, Reduction};
use neural_engine::documents::package_layout::write_named_ml_package;
use neural_engine::graph_interface::{GraphFeature, GraphInterface};
use neural_engine::weights::half_precision::{f16_bits_slice_to_f32, f32_slice_to_f16_bits};
use test_harness::{PlatformRequirement, skip_without};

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

/// The two-output program loaded on the CPU, or nothing where Core ML does not
/// exist, in which case `skip_without` has already said the test was skipped.
fn loaded_on_the_cpu_where_core_ml_exists(
    test_name: &str,
    directory: &Path,
) -> Option<CoreMlGraphProgram> {
    if skip_without(PlatformRequirement::CoreMl, test_name) {
        return None;
    }
    let (package_path, interface) = two_output_package(directory);
    Some(
        CoreMlGraphProgram::load(&package_path, interface, CoreMlComputeUnits::CpuOnly)
            .expect("Core ML compiles and loads the graph"),
    )
}

#[test]
fn should_run_a_two_input_two_output_graph_on_the_cpu_and_match_the_reference() {
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let Some(mut program) = loaded_on_the_cpu_where_core_ml_exists(
        "should_run_a_two_input_two_output_graph_on_the_cpu_and_match_the_reference",
        model_directory.path(),
    ) else {
        return;
    };
    // Channel-major: row c holds the three tokens of channel c.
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

    program.predict().expect("the prediction runs");

    let mut token_sum_bits = vec![0_u16; CHANNEL_COUNT];
    program
        .read_output("token_sum", &mut token_sum_bits)
        .expect("four values");
    assert_eq!(
        f16_bits_slice_to_f32(&token_sum_bits),
        vec![0.75, 3.0, 5.25, 7.5]
    );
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
fn should_refuse_an_unknown_feature_or_the_wrong_element_count_both_ways() {
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let Some(mut program) = loaded_on_the_cpu_where_core_ml_exists(
        "should_refuse_an_unknown_feature_or_the_wrong_element_count_both_ways",
        model_directory.path(),
    ) else {
        return;
    };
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
fn should_name_every_working_operation_in_the_placement_report() {
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let Some(mut program) = loaded_on_the_cpu_where_core_ml_exists(
        "should_name_every_working_operation_in_the_placement_report",
        model_directory.path(),
    ) else {
        return;
    };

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
fn should_refuse_an_interface_that_disagrees_with_the_model() {
    if skip_without(
        PlatformRequirement::CoreMl,
        "should_refuse_an_interface_that_disagrees_with_the_model",
    ) {
        return;
    }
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
