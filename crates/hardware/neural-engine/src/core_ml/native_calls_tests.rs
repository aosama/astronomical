use std::ffi::c_char;
use std::path::Path;

use super::{loaded_handle, native_path_text};
use crate::core_ml::CoreMlProgramError;

#[test]
fn should_pass_an_ordinary_path_through_unchanged() {
    let path_text = native_path_text(Path::new("models/layer_0.mlpackage")).expect("no NUL");

    assert_eq!(path_text.to_str(), Ok("models/layer_0.mlpackage"));
}

#[test]
fn should_refuse_a_path_with_an_interior_nul() {
    assert!(matches!(
        native_path_text(Path::new("layer\0.mlpackage")),
        Err(CoreMlProgramError::ModelPath)
    ));
}

#[test]
fn should_turn_a_null_handle_into_the_bridges_reason() {
    let mut native_error = [0 as c_char; 16];
    for (byte_index, reason_byte) in b"no model".iter().enumerate() {
        native_error[byte_index] = *reason_byte as c_char;
    }

    let handle_result = loaded_handle(std::ptr::null_mut::<u8>(), &native_error);

    let Err(CoreMlProgramError::Load(reason)) = handle_result else {
        panic!("a null handle is a failed load");
    };
    assert_eq!(reason, "no model");
}

#[test]
fn should_keep_a_handle_that_is_not_null() {
    let mut owned_byte = 7_u8;

    let handle_result = loaded_handle(&mut owned_byte as *mut u8, &[0 as c_char; 1]);

    assert!(handle_result.is_ok());
}
