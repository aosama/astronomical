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
