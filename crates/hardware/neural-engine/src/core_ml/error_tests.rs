use super::{
    APPROXIMATE_SYSTEM_ANE_PROGRAM_SLOT_LIMIT, enrich_load_error_with_slot_diagnostics,
    nul_terminated_text,
};

#[test]
fn should_read_the_native_error_message_up_to_its_terminator() {
    let mut native_error = [0 as std::ffi::c_char; 8];
    for (byte_index, byte) in b"bad".iter().enumerate() {
        native_error[byte_index] = *byte as std::ffi::c_char;
    }

    assert_eq!(nul_terminated_text(&native_error), "bad");
}

#[test]
fn should_leave_ordinary_load_errors_unchanged_when_loaded_count_is_low() {
    let raw = "model path does not exist".to_owned();
    assert_eq!(enrich_load_error_with_slot_diagnostics(raw.clone(), 4), raw);
}

#[test]
fn should_enrich_load_error_on_ane_resource_exhaustion_or_high_program_count() {
    let resource_error = enrich_load_error_with_slot_diagnostics(
        "E5RT op_create failed with code 13 (no resources)".to_owned(),
        12,
    );
    assert!(resource_error.contains("12 loaded Core ML programs"));
    assert!(resource_error.contains(&APPROXIMATE_SYSTEM_ANE_PROGRAM_SLOT_LIMIT.to_string()));

    let high_count_error =
        enrich_load_error_with_slot_diagnostics("Core ML failed to load model".to_owned(), 110);
    assert!(high_count_error.contains("110 loaded Core ML programs"));
}
