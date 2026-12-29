use super::*;

fn judged_not_better_record() -> TrainingRecord {
    TrainingRecord {
        verdict: RecordedVerdict::JudgedNotBetter,
        labelled_question_count: 240,
        distinct_state_count: 48,
        warnings: vec!["right 61.0% of the time, down from 64.0%".to_owned()],
    }
}

#[test]
fn should_round_trip_training_records_and_serialize_wire_verdict_names() {
    let not_better_record = judged_not_better_record();
    let serialized_document = training_record_document(&not_better_record);
    let document_text = String::from_utf8(serialized_document.clone()).expect("UTF-8 JSON");
    assert!(document_text.contains("\"verdict\": \"judged_not_better\""));
    assert!(document_text.ends_with('\n'));
    assert_eq!(
        parse_training_record(&serialized_document).expect("record parses"),
        not_better_record
    );

    let minimal_record = TrainingRecord {
        verdict: RecordedVerdict::NotJudged,
        labelled_question_count: 1,
        distinct_state_count: 1,
        warnings: Vec::new(),
    };
    let parsed_minimal =
        parse_training_record(&training_record_document(&minimal_record)).expect("minimal parses");
    assert_eq!(parsed_minimal, minimal_record);
}

#[test]
fn should_refuse_unknown_formats_malformed_json_and_unknown_fields() {
    let wrong_format_bytes = br#"{"format":"something-else","version":1,"verdict":"not_judged","labelled_question_count":1,"distinct_state_count":1,"warnings":[]}"#;
    assert!(matches!(
        parse_training_record(wrong_format_bytes),
        Err(TrainingRecordError::UnknownFormat { .. })
    ));

    assert!(matches!(
        parse_training_record(b"not json"),
        Err(TrainingRecordError::Malformed(_))
    ));

    let unknown_field_bytes = br#"{"format":"astronomical-decision-training-record","version":1,"verdict":"not_judged","labelled_question_count":1,"distinct_state_count":1,"warnings":[],"kept":true}"#;
    assert!(matches!(
        parse_training_record(unknown_field_bytes),
        Err(TrainingRecordError::Malformed(_))
    ));
}

#[test]
fn should_combine_verdict_precedence_and_cap_marked_warnings_across_runs() {
    let not_better_record = judged_not_better_record();
    assert_eq!(
        not_better_record.clone().after_earlier(None),
        not_better_record
    );

    let better_later = TrainingRecord {
        verdict: RecordedVerdict::JudgedBetter,
        labelled_question_count: 40,
        distinct_state_count: 40,
        warnings: Vec::new(),
    };
    let combined_after_not_better = better_later.clone().after_earlier(Some(&not_better_record));
    assert_eq!(
        combined_after_not_better.verdict,
        RecordedVerdict::JudgedNotBetter
    );
    assert_eq!(combined_after_not_better.labelled_question_count, 40);
    assert_eq!(
        combined_after_not_better.warnings,
        vec!["earlier: right 61.0% of the time, down from 64.0%".to_owned()]
    );

    let not_judged_record = TrainingRecord {
        verdict: RecordedVerdict::NotJudged,
        ..better_later.clone()
    };
    assert_eq!(
        better_later.after_earlier(Some(&not_judged_record)).verdict,
        RecordedVerdict::NotJudged
    );
    assert_eq!(
        not_judged_record
            .after_earlier(Some(&not_better_record))
            .verdict,
        RecordedVerdict::JudgedNotBetter
    );

    let mut crowded_earlier = not_better_record.clone();
    crowded_earlier.warnings = std::iter::once("earlier: already marked".to_owned())
        .chain(
            (0..MAXIMUM_RECORDED_WARNINGS)
                .map(|warning_number| format!("warning {warning_number}")),
        )
        .collect();
    let newest_later = TrainingRecord {
        warnings: vec!["the newest".to_owned()],
        ..not_better_record
    };
    let capped_combined = newest_later.after_earlier(Some(&crowded_earlier));
    assert_eq!(capped_combined.warnings.len(), MAXIMUM_RECORDED_WARNINGS);
    assert_eq!(
        capped_combined.warnings.last().map(String::as_str),
        Some("the newest")
    );
    assert!(
        !capped_combined
            .warnings
            .iter()
            .any(|warning_text| warning_text.starts_with("earlier: earlier: "))
    );
}
