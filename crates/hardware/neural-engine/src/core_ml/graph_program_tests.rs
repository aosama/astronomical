//! Refusals that happen before or instead of Core ML. Programs that Core ML really
//! compiles and runs are checked in the research crate's integration contracts,
//! `verification/neural-engine/tests/integration/graph_program_contracts.rs`,
//! which skip where Core ML does not exist.

use std::path::Path;

use crate::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram, CoreMlProgramError};
use crate::graph_interface::{GraphFeature, GraphInterface};

fn one_in_one_out_interface() -> GraphInterface {
    GraphInterface::new(
        vec![GraphFeature::new("hidden_states", 4, 2).expect("a valid feature")],
        vec![GraphFeature::new("next_hidden_states", 4, 2).expect("a valid feature")],
    )
    .expect("a valid interface")
}

#[test]
fn should_refuse_a_model_path_with_an_interior_nul_before_calling_core_ml() {
    let load_result = CoreMlGraphProgram::load(
        Path::new("not\0a-path.mlpackage"),
        one_in_one_out_interface(),
        CoreMlComputeUnits::CpuOnly,
    );

    assert!(matches!(load_result, Err(CoreMlProgramError::ModelPath)));
}

#[cfg(not(target_os = "macos"))]
#[test]
fn should_explain_that_core_ml_is_unavailable_when_loading_a_graph_off_macos() {
    let model_directory = tempfile::tempdir().expect("a scratch directory");

    let load_result = CoreMlGraphProgram::load(
        &model_directory.path().join("any.mlpackage"),
        one_in_one_out_interface(),
        CoreMlComputeUnits::CpuAndNeuralEngine,
    );

    let Err(CoreMlProgramError::Load(load_failure)) = load_result else {
        panic!("loading must fail where Core ML does not exist");
    };
    assert!(load_failure.contains("only on macOS"), "{load_failure}");
}

#[test]
fn should_report_a_load_failure_for_a_model_that_does_not_exist() {
    let model_directory = tempfile::tempdir().expect("a scratch directory");

    let load_result = CoreMlGraphProgram::load(
        &model_directory.path().join("absent.mlpackage"),
        one_in_one_out_interface(),
        CoreMlComputeUnits::CpuOnly,
    );

    assert!(matches!(load_result, Err(CoreMlProgramError::Load(_))));
}

#[test]
fn should_refuse_an_empty_model_path_when_loading_a_graph() {
    let load_outcome = CoreMlGraphProgram::load(
        Path::new(""),
        one_in_one_out_interface(),
        CoreMlComputeUnits::CpuOnly,
    );

    assert!(matches!(load_outcome, Err(CoreMlProgramError::Load(_))));
}

#[cfg(target_os = "macos")]
#[test]
#[allow(unsafe_code)]
fn should_refuse_invalid_utf8_model_path_in_graph_load_without_crashing() {
    use std::ffi::c_char;

    use crate::core_ml::error::{NATIVE_ERROR_CAPACITY, nul_terminated_text};
    use crate::core_ml::ffi::astronomical_core_ml_graph_load;

    let invalid_utf8_path: [u8; 7] = [b'/', 0xff, 0xfe, b'/', b'm', b'l', 0];
    let feature_names = [c"hidden_states".as_ptr(), c"next_hidden_states".as_ptr()];
    let feature_channels = [4_i32, 4_i32];
    let feature_widths = [2_i32, 2_i32];
    let mut load_error_buffer = [0 as c_char; NATIVE_ERROR_CAPACITY];
    // SAFETY: all arrays hold 2 valid entries matching input_count + output_count and the path is NUL-terminated.
    let loaded_graph = unsafe {
        astronomical_core_ml_graph_load(
            invalid_utf8_path.as_ptr().cast(),
            CoreMlComputeUnits::CpuOnly.native_code(),
            feature_names.as_ptr(),
            feature_channels.as_ptr(),
            feature_widths.as_ptr(),
            1,
            1,
            load_error_buffer.as_mut_ptr(),
            NATIVE_ERROR_CAPACITY as u32,
        )
    };

    assert!(loaded_graph.is_null());
    assert!(nul_terminated_text(&load_error_buffer).contains("UTF-8"));
}

#[cfg(target_os = "macos")]
#[test]
fn should_patch_partial_input_rows_without_disturbing_neighboring_rows() {
    use crate::documents::mil_graph::MilGraph;
    use crate::documents::package_layout::write_named_ml_package;
    use crate::weights::half_precision::{f16_bits_slice_to_f32, f32_slice_to_f16_bits};

    let mut graph = MilGraph::new();
    let input = graph.input(GraphFeature::new("mask", 6, 1).expect("feature"));
    graph.output("out", &input).expect("output");
    let (interface, package) = graph.finish().expect("finish");
    let directory = tempfile::tempdir().expect("tempdir");
    let package_path =
        write_named_ml_package(directory.path(), "partial_rows", &package).expect("write package");
    let mut program =
        CoreMlGraphProgram::load(&package_path, interface, CoreMlComputeUnits::CpuOnly)
            .expect("load program");

    let initial = f32_slice_to_f16_bits(&[-1.0, -2.0, -3.0, -4.0, -5.0, -6.0]);
    program.write_input("mask", &initial).expect("full write");

    // Negative / boundary validations: out-of-bounds span, wrong count, empty write.
    assert!(matches!(
        program.write_input_rows("mask", 5, 2, &[0, 0]),
        Err(CoreMlProgramError::SurfaceCopy)
    ));
    assert!(matches!(
        program.write_input_rows("mask", 1, 2, &[0]),
        Err(CoreMlProgramError::ElementCountMismatch {
            expected: 2,
            actual: 1
        })
    ));
    program
        .write_input_rows("mask", 6, 0, &[])
        .expect("zero-row write at end is a no-op");

    // Positive: patch rows 2..4 in place and verify rows 0..2 and 4..6 survive intact.
    let patch = f32_slice_to_f16_bits(&[10.0, 20.0]);
    program
        .write_input_rows("mask", 2, 2, &patch)
        .expect("patch rows 2..4");
    program.predict().expect("predict");
    let mut output_bits = vec![0_u16; 6];
    program.read_output("out", &mut output_bits).expect("read");
    assert_eq!(
        f16_bits_slice_to_f32(&output_bits),
        vec![-1.0, -2.0, 10.0, 20.0, -5.0, -6.0]
    );
}
