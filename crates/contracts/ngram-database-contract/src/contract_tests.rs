//! Unit tests for `ngram-database-contract` matching, normalization, and JSON round-tripping.

use crate::{
    CompileBudgetMode, FactCompileStatus, FactInputShape, QuantizedHeadRowBytes, StoredNgramFact,
    WhereClause, does_reply_satisfy_fact,
};

#[test]
fn should_match_fact_keys_case_insensitively_and_reject_mismatched_shapes() {
    let left_triple = FactInputShape::Triple {
        entity: " Valdoria ".to_owned(),
        relation: "Capital".to_owned(),
        value: "Solaria".to_owned(),
    };
    let right_triple = FactInputShape::Triple {
        entity: "valdoria".to_owned(),
        relation: " capital ".to_owned(),
        value: "Aurelia".to_owned(),
    };
    assert!(left_triple.has_same_key(&right_triple));
    assert_eq!(left_triple.trigger_phrase(), "Valdoria");
    assert_eq!(left_triple.relation_label(), Some("Capital"));
    assert_eq!(left_triple.answer_text(), "Solaria");

    let phrase_fact = FactInputShape::PhraseFact {
        phrase: "Valdoria".to_owned(),
        fact_text: "Aurelia".to_owned(),
    };
    assert!(!left_triple.has_same_key(&phrase_fact));
    assert!(phrase_fact.relation_label().is_none());
}

#[test]
fn should_normalize_verification_replies_and_reject_empty_or_mismatched_answers() {
    assert!(does_reply_satisfy_fact(
        "The nightly version of Rust is  1.103.0 as of 18 March, 2027.",
        "1.103.0 as of 18 March, 2027"
    ));
    assert!(!does_reply_satisfy_fact(
        "Rust's nightly version is 1.103.0 as of 17 March, 2027.",
        "1.103.0 as of 18 March, 2027"
    ));
    assert!(!does_reply_satisfy_fact("Any non-empty reply", "   "));
}

#[test]
fn should_preserve_backward_compatible_defaults_and_byte_lengths() {
    let row_bytes = QuantizedHeadRowBytes {
        packed_weight_bytes: vec![0_u8; 64],
        scale_bytes: vec![0_u8; 4],
        bias_bytes: vec![0_u8; 4],
    };
    assert_eq!(row_bytes.total_byte_len(), 72);
    assert!(WhereClause::default().is_unfiltered());
    assert_eq!(
        CompileBudgetMode::default(),
        CompileBudgetMode::RunUntilComplete
    );

    let legacy_fact_json = r#"{
        "id": 9,
        "fact": {
            "shape": "triple",
            "entity": "Rust",
            "relation": "nightly version",
            "value": "1.103.0"
        },
        "revision": 2,
        "target_probability": 0.99,
        "compile_elapsed_ms": 1200.0,
        "touched_rows": [],
        "step_history": []
    }"#;
    let parsed_fact: StoredNgramFact =
        serde_json::from_str(legacy_fact_json).expect("legacy fact JSON");
    assert_eq!(parsed_fact.compile_status, FactCompileStatus::Locked);
    assert!(parsed_fact.verified_phrasings.is_empty());
}
