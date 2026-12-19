use super::TranscriptionFailure;

#[test]
fn should_round_trip_every_transcription_failure_variant_over_json() {
    let failure_cases = [
        TranscriptionFailure::invalid_request("audio file must be a WAV recording"),
        TranscriptionFailure::EngineBusy,
        TranscriptionFailure::Cancelled,
        TranscriptionFailure::fatal_execution("decoder failed to evaluate"),
    ];
    for failure_case in failure_cases {
        let encoded_json = serde_json::to_string(&failure_case).expect("serialize failure");
        let decoded: TranscriptionFailure =
            serde_json::from_str(&encoded_json).expect("deserialize failure");
        assert_eq!(decoded, failure_case);
    }
}

#[test]
fn should_truncate_overlong_reasons_and_reject_unknown_variants() {
    let overlong_failure = TranscriptionFailure::fatal_execution("x".repeat(700));
    let TranscriptionFailure::FatalExecution { reason } = overlong_failure else {
        panic!("expected fatal execution variant");
    };
    assert_eq!(reason.chars().count(), 513);
    assert!(reason.ends_with('…'));
    assert!(serde_json::from_str::<TranscriptionFailure>(r#""unknown_variant""#).is_err());
}
