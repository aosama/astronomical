//! Unit tests for `ngram-database-contract` matching, normalization, and JSON round-tripping.

use crate::{
    CompileBudgetMode, FactCompileStatus, FactInputShape, LocalityCheckRecord, LocalityRegression,
    PhrasingSuiteRole, PhrasingVerificationRecord, QuantizedHeadRowBytes, StoredNgramFact,
    WhereClause, does_reply_satisfy_all_facts, does_reply_satisfy_fact,
    extract_post_thinking_visible_reply,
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
    // Positive: Markdown bold, italic, and inline code wrappers must not cause false negatives.
    assert!(does_reply_satisfy_fact(
        "The **Lonely Runner Conjecture is proved for 8 runners in 2025** by Matthieu Rosenfeld.",
        "proved for 8 runners in 2025 by Matthieu Rosenfeld"
    ));
    assert!(does_reply_satisfy_fact(
        "The nightly version is `1.103.0` as of *18 March, 2027*.",
        "1.103.0 as of 18 March, 2027"
    ));
    // Boundary: standalone multiplication operator `*` is preserved intact.
    assert!(does_reply_satisfy_fact("Compute 2 * 3 = 6.", "2 * 3"));
    assert!(!does_reply_satisfy_fact("Compute 2 + 3 = 5.", "2 * 3"));
    // Negative: wrong value, whitespace-only, or emphasis-only expected values fail.
    assert!(!does_reply_satisfy_fact(
        "Rust's nightly version is 1.103.0 as of 17 March, 2027.",
        "1.103.0 as of 18 March, 2027"
    ));
    assert!(!does_reply_satisfy_fact("Any non-empty reply", "   "));
    assert!(!does_reply_satisfy_fact("Any non-empty reply", "***"));
}

#[test]
fn should_accept_paraphrased_reordered_and_numeric_equivalent_recall_while_rejecting_anchor_mismatches()
 {
    // Positive: active/passive voice reordering, cardinal digits, decimal trailing zeros,
    // morphological inflections, and tool/function calling equivalence.
    assert!(does_reply_satisfy_fact(
        "Hong Wang and Joshua Zahl proved the 3D Kakeya conjecture.",
        "proved by Hong Wang and Joshua Zahl"
    ));
    assert!(does_reply_satisfy_fact(
        "M5 Neural Accelerators make matrix multiplication 4 times faster.",
        "matrix multiplication four times faster"
    ));
    assert!(does_reply_satisfy_fact(
        "The Libet temporal factor requires at least 0.5 seconds.",
        "at least 0.50 second"
    ));
    assert!(does_reply_satisfy_fact(
        "MLX LM Server is OpenAI's API with function calling built in.",
        "OpenAI-compatible with tool calling"
    ));
    assert!(does_reply_satisfy_fact(
        "Published by Idea Group in 2007, edited by Gudwin and Queiroz.",
        "Idea Group 2007, editors Gudwin and Queiroz"
    ));

    // Negative: altered numeric anchors, missing proper-noun surname, missing negation, or refutation.
    assert!(!does_reply_satisfy_fact(
        "Published by Idea Press in 2005, edited by Gudwin and Queiroz.",
        "Idea Group 2007, editors Gudwin and Queiroz"
    ));
    assert!(!does_reply_satisfy_fact(
        "The list of authors is Magnani, Chiasson, and Forlivesi.",
        "Magnani, Taborsky, Chiasson"
    ));
    assert!(!does_reply_satisfy_fact(
        "The reasoning sign shape is a quadratic parabola and a linear triangle.",
        "quadratic parabola, not linear triangle"
    ));
    assert!(!does_reply_satisfy_fact(
        "The list of Magnani, Taborsky, Chiasson you provided is incorrect.",
        "Magnani, Taborsky, Chiasson"
    ));
}

#[test]
fn should_verify_post_thinking_visible_channel_and_multi_value_entity_summaries() {
    // Negative: unclosed </think>, empty post-think tail, or answer mentioned only inside <think>.
    assert_eq!(
        extract_post_thinking_visible_reply("Still reasoning..."),
        None
    );
    assert_eq!(
        extract_post_thinking_visible_reply("\nAurelia\n</think>   "),
        None
    );
    let leaked_only_in_thought =
        extract_post_thinking_visible_reply("\nThe capital is Aurelia.\n</think>I am not sure.")
            .expect("closed think");
    assert!(!does_reply_satisfy_all_facts(
        leaked_only_in_thought,
        &["Aurelia".to_owned()]
    ));
    assert!(!does_reply_satisfy_all_facts("Aurelia", &[]));

    // Boundary & Positive: immediate `</think>` direct-recall closure and multi-fact summary.
    assert_eq!(
        extract_post_thinking_visible_reply("</think>The capital of Valdoria is Aurelia."),
        Some("The capital of Valdoria is Aurelia.")
    );
    let valid_thinking_output = "\nThe capital of Valdoria is Aurelia. The currency of Valdoria is Gold Crown.\n</think>The capital of Valdoria is Aurelia. The currency of Valdoria is Gold Crown.";
    let visible_reply =
        extract_post_thinking_visible_reply(valid_thinking_output).expect("visible reply");
    assert!(does_reply_satisfy_all_facts(
        visible_reply,
        &["Aurelia".to_owned(), "Gold Crown".to_owned()]
    ));
    assert!(!does_reply_satisfy_all_facts(
        visible_reply,
        &["Aurelia".to_owned(), "SilverMark".to_owned()]
    ));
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
    // Fields introduced after this catalog was written default cleanly.
    assert!(parsed_fact.expression_provenance.is_none());
    assert!(parsed_fact.locality_check.is_none());
    assert_eq!(parsed_fact.polish_attempts, 0);

    let legacy_verified_json = serde_json::json!({
        "stored": serde_json::from_str::<serde_json::Value>(legacy_fact_json).expect("json"),
        "all_disk_rows_intact": false,
        "live_mean_row_l2_norm": 1.25
    });
    let parsed_verified: crate::VerifiedSelectedFact =
        serde_json::from_value(legacy_verified_json).expect("legacy verified fact");
    assert_eq!(parsed_verified.overwritten_row_count, 0);
    assert!(parsed_verified.colliding_fact_ids.is_empty());

    // Round-trip a fact carrying a locality battery record with one regression.
    let record = LocalityCheckRecord {
        probed_fact_ids: vec![7],
        regressions: vec![LocalityRegression {
            fact_id: 7,
            question: "What is the Rust nightly version?".to_owned(),
        }],
        completed: true,
    };
    let mut fact_with_record = parsed_fact.clone();
    fact_with_record.locality_check = Some(record.clone());
    let round_tripped: StoredNgramFact =
        serde_json::from_value(serde_json::to_value(&fact_with_record).expect("serialize"))
            .expect("round trip");
    assert_eq!(round_tripped, fact_with_record);
    assert_eq!(round_tripped.locality_check, Some(record));

    // A pre-suite_role verification record defaults to the Template role.
    let legacy_verification_json =
        r#"{"question": "What is it?", "reply_text": "1.103.0", "passed": true}"#;
    let legacy_verification: PhrasingVerificationRecord =
        serde_json::from_str(legacy_verification_json).expect("legacy verification");
    assert_eq!(legacy_verification.suite_role, PhrasingSuiteRole::Template);

    let legacy_refined_json = r#"{"kind": "refined", "refined_phrase_groups": 2}"#;
    let refined: crate::SqlExecutionOutput =
        serde_json::from_str(legacy_refined_json).expect("legacy refined output");
    assert_eq!(
        refined,
        crate::SqlExecutionOutput::Refined {
            refined_phrase_groups: 2,
            remaining_pending_groups: 0,
        }
    );
}

#[test]
fn should_round_trip_bounded_refinement_filters_and_report_status_operation_labels() {
    let refine_one = crate::NgramWorkerOperation::ContinueRefinements {
        fact_id: Some(26),
        max_phrase_groups: Some(1),
    };
    assert!(refine_one.requires_writable_checkpoint());
    assert_eq!(refine_one.status_operation_label(), "Refining N-gram facts");
    let encoded = serde_json::to_string(&refine_one).expect("serialize refine");
    let decoded: crate::NgramWorkerOperation =
        serde_json::from_str(&encoded).expect("deserialize refine");
    assert_eq!(decoded, refine_one);

    let ask_op = crate::NgramWorkerOperation::Ask {
        question: "What is 2+2?".to_owned(),
        max_new_tokens: 32,
        enable_thinking: false,
    };
    assert!(!ask_op.requires_writable_checkpoint());
    assert_eq!(ask_op.status_operation_label(), "Testing N-gram recall");
    const { assert!(crate::DEFAULT_MAX_REFINE_PHRASE_GROUPS >= 1) };
}
