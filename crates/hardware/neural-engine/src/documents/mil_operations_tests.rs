use super::ml_program_envelope;

fn contains_text(encoded: &[u8], expected_text: &str) -> bool {
    for window in encoded.windows(expected_text.len()) {
        if window == expected_text.as_bytes() {
            return true;
        }
    }
    false
}

#[test]
fn should_wrap_several_inputs_and_outputs_in_one_main_function() {
    let function_inputs = [
        ("hidden_states", vec![0x01]),
        ("recurrent_state", vec![0x02]),
    ];

    let program = ml_program_envelope(
        &function_inputs,
        &["next_hidden_states", "next_recurrent_state"],
        &[b"operation_bytes".to_vec()],
    );

    for expected_text in [
        "main",
        "CoreML8",
        "hidden_states",
        "recurrent_state",
        "next_hidden_states",
        "next_recurrent_state",
        "operation_bytes",
    ] {
        assert!(contains_text(&program, expected_text), "{expected_text}");
    }
}

#[test]
fn should_wrap_a_program_without_operations() {
    let program = ml_program_envelope(&[("x", vec![0x01])], &["x"], &[]);

    assert!(contains_text(&program, "main"));
}
