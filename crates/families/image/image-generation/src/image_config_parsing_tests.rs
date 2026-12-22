use super::{
    FlowMatchSchedulerExpectation, ImageConfigParseError, parse_and_validate_flow_match_scheduler,
    parse_strict_json_document,
};

const TEST_SCHEDULER_JSON: &[u8] = br#"{
    "_class_name": "FlowMatchEulerDiscreteScheduler",
    "_diffusers_version": "0.37.0.dev0",
    "base_image_seq_len": 256,
    "base_shift": 0.5,
    "invert_sigmas": false,
    "max_image_seq_len": 4096,
    "max_shift": 1.15,
    "num_train_timesteps": 1000,
    "shift": 3.0,
    "shift_terminal": null,
    "stochastic_sampling": false,
    "time_shift_type": "exponential",
    "use_beta_sigmas": false,
    "use_dynamic_shifting": true,
    "use_exponential_sigmas": false,
    "use_karras_sigmas": false
}"#;

const TEST_EXPECTATION: FlowMatchSchedulerExpectation = FlowMatchSchedulerExpectation {
    diffusers_version: "0.37.0.dev0",
    max_image_seq_len: 4_096,
    max_shift: 1.15,
    shift: 3.0,
    shift_terminal: None,
};

#[test]
fn should_validate_matching_scheduler_and_reject_mismatches_or_duplicate_keys() {
    // Positive: reviewed scheduler parses and validates cleanly.
    let parsed = parse_and_validate_flow_match_scheduler(TEST_SCHEDULER_JSON, &TEST_EXPECTATION)
        .expect("matching scheduler document should validate");
    assert_eq!(parsed.num_train_timesteps, 1_000);
    assert_eq!(parsed.max_image_seq_len, 4_096);

    // Negative: shifted parameter fails with exact field name.
    let wrong_shift = FlowMatchSchedulerExpectation {
        shift: 1.0,
        ..TEST_EXPECTATION
    };
    match parse_and_validate_flow_match_scheduler(TEST_SCHEDULER_JSON, &wrong_shift) {
        Err(ImageConfigParseError::UnsupportedProfile { document, field }) => {
            assert_eq!(document, "scheduler/scheduler_config.json");
            assert_eq!(field, "shift");
        }
        other => panic!("expected UnsupportedProfile on shift, got {other:?}"),
    }

    // Negative/edge: duplicate JSON key is rejected before deserialization.
    let duplicate_key_json = br#"{"a": 1, "a": 2}"#;
    match parse_strict_json_document::<serde_json::Value>(duplicate_key_json, "sample.json") {
        Err(ImageConfigParseError::Malformed { document, .. }) => {
            assert_eq!(document, "sample.json");
        }
        other => panic!("expected Malformed on duplicate key, got {other:?}"),
    }

    // Negative: unknown field in scheduler JSON is rejected by deny_unknown_fields.
    let unknown_field_json =
        br#"{"_class_name":"FlowMatchEulerDiscreteScheduler","unexpected":true}"#;
    match parse_and_validate_flow_match_scheduler(unknown_field_json, &TEST_EXPECTATION) {
        Err(ImageConfigParseError::Malformed { document, .. }) => {
            assert_eq!(document, "scheduler/scheduler_config.json");
        }
        other => panic!("expected Malformed on unknown field, got {other:?}"),
    }
}
