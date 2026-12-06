use std::path::Path;

use crate::core_ml::{CoreMlComputeUnits, CoreMlProgram, CoreMlProgramError};
use crate::program_shape::ProgramShape;

#[test]
fn should_refuse_a_model_path_with_an_interior_nul_before_calling_core_ml() {
    let shape = ProgramShape::new(4, 2, 1).expect("valid shape");

    let load_result = CoreMlProgram::load_from_path(
        Path::new("not\0a-path.mlpackage"),
        shape,
        CoreMlComputeUnits::CpuOnly,
    );

    assert!(matches!(load_result, Err(CoreMlProgramError::ModelPath)));
}

#[test]
fn should_report_core_ml_load_failure_for_a_model_that_does_not_exist() {
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let shape = ProgramShape::new(4, 2, 1).expect("valid shape");

    let load_result = CoreMlProgram::load_from_path(
        &model_directory.path().join("absent.mlpackage"),
        shape,
        CoreMlComputeUnits::CpuOnly,
    );

    let Err(CoreMlProgramError::Load(message)) = load_result else {
        panic!("expected a load failure for a missing model");
    };
    assert!(!message.is_empty());
}

#[test]
fn should_report_core_ml_load_failure_without_a_placement_check_for_a_model_that_does_not_exist() {
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let shape = ProgramShape::new(4, 2, 1).expect("valid shape");

    let load_result = CoreMlProgram::load_from_path_without_placement_check(
        &model_directory.path().join("absent.mlpackage"),
        shape,
        CoreMlComputeUnits::CpuOnly,
    );

    assert!(matches!(load_result, Err(CoreMlProgramError::Load(_))));
}

#[test]
fn should_refuse_an_empty_model_path_without_raising_an_exception() {
    let shape = ProgramShape::new(4, 2, 1).expect("valid shape");

    let load_result =
        CoreMlProgram::load_from_path(Path::new(""), shape, CoreMlComputeUnits::CpuOnly);

    assert!(matches!(load_result, Err(CoreMlProgramError::Load(_))));
}

#[cfg(target_os = "macos")]
#[test]
#[allow(unsafe_code)]
fn should_refuse_null_and_invalid_utf8_paths_in_compile_model_to_without_crashing() {
    use std::ffi::c_char;

    use crate::core_ml::error::{NATIVE_ERROR_CAPACITY, nul_terminated_text};
    use crate::core_ml::ffi::astronomical_core_ml_compile_model_to;

    let invalid_utf8_path: [u8; 7] = [b'/', 0xff, 0xfe, b'/', b'm', b'l', 0];
    let mut null_error_buffer = [0 as c_char; NATIVE_ERROR_CAPACITY];
    // SAFETY: null paths are explicitly guarded by the bridge, and the error buffer is writable.
    let null_compile_status = unsafe {
        astronomical_core_ml_compile_model_to(
            std::ptr::null(),
            std::ptr::null(),
            null_error_buffer.as_mut_ptr(),
            NATIVE_ERROR_CAPACITY as u32,
        )
    };
    assert_eq!(null_compile_status, -1);
    assert!(!nul_terminated_text(&null_error_buffer).is_empty());

    let mut invalid_source_error = [0 as c_char; NATIVE_ERROR_CAPACITY];
    // SAFETY: both pointers are NUL-terminated and the error buffer is writable for its capacity.
    let invalid_source_status = unsafe {
        astronomical_core_ml_compile_model_to(
            invalid_utf8_path.as_ptr().cast(),
            c"fictional/out.mlmodelc".as_ptr(),
            invalid_source_error.as_mut_ptr(),
            NATIVE_ERROR_CAPACITY as u32,
        )
    };
    assert_eq!(invalid_source_status, -1);
    assert!(nul_terminated_text(&invalid_source_error).contains("UTF-8"));

    let mut invalid_destination_error = [0 as c_char; NATIVE_ERROR_CAPACITY];
    // SAFETY: both pointers are NUL-terminated and the error buffer is writable for its capacity.
    let invalid_destination_status = unsafe {
        astronomical_core_ml_compile_model_to(
            c"fictional/in.mlpackage".as_ptr(),
            invalid_utf8_path.as_ptr().cast(),
            invalid_destination_error.as_mut_ptr(),
            NATIVE_ERROR_CAPACITY as u32,
        )
    };
    assert_eq!(invalid_destination_status, -1);
    assert!(nul_terminated_text(&invalid_destination_error).contains("UTF-8"));
}

#[cfg(not(target_os = "macos"))]
#[test]
fn should_explain_that_core_ml_is_unavailable_when_loading_off_macos() {
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let shape = ProgramShape::new(4, 2, 1).expect("valid shape");

    let load_result = CoreMlProgram::load_from_path(
        &model_directory.path().join("any.mlpackage"),
        shape,
        CoreMlComputeUnits::CpuAndNeuralEngine,
    );

    let Err(CoreMlProgramError::Load(message)) = load_result else {
        panic!("expected Core ML to report itself unavailable off macOS");
    };
    assert!(
        message.contains("macOS"),
        "expected an explanation naming macOS, got: {message}"
    );
}
