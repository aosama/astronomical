use crate::patch::{
    KnowledgeEntryKind, ModelPatchStore, PatchFactRecord, PatchOperation, RelationCardinality,
};

use super::{
    VerificationCheckKind, assemble_verification_report, build_verification_plan,
    evaluate_verification_check, render_verification_report,
};

fn sample_record(
    entry_kind: KnowledgeEntryKind,
    subject: &str,
    relation: &str,
    object_text: &str,
    operation: PatchOperation,
) -> PatchFactRecord {
    PatchFactRecord {
        record_id: 0,
        entry_kind: Some(entry_kind),
        subject: subject.to_owned(),
        relation: relation.to_owned(),
        object_text: object_text.to_owned(),
        cardinality: match entry_kind {
            KnowledgeEntryKind::SingleFact | KnowledgeEntryKind::Retraction => {
                RelationCardinality::UniqueOneToOne
            }
            KnowledgeEntryKind::FactCollection | KnowledgeEntryKind::Rule => {
                RelationCardinality::MultisetOneToMany
            }
        },
        operation,
        way1_virtual_expert: None,
        way2_cartridge_statement: format!("{subject} {relation} {object_text}."),
    }
}

#[test]
fn should_plan_four_checks_for_single_fact_and_pass_when_answer_matches() {
    let mut store = ModelPatchStore::empty("qwen4");
    store.commit_record(sample_record(
        KnowledgeEntryKind::SingleFact,
        "The king of Zotopia",
        "is",
        "Rakoon",
        PatchOperation::Insert,
    ));

    let plan = build_verification_plan(&store, Some(1));
    assert_eq!(plan.len(), 4);
    assert_eq!(plan[0].kind, VerificationCheckKind::DirectRecall);
    assert_eq!(
        plan[1].kind,
        VerificationCheckKind::ConversationalParaphrase
    );
    assert_eq!(plan[2].kind, VerificationCheckKind::MultiHopOrBoundary);
    assert_eq!(plan[3].kind, VerificationCheckKind::ZeroRippleCanary);

    let results: Vec<_> = plan
        .into_iter()
        .map(|case| {
            let simulated_answer = if case.kind == VerificationCheckKind::ZeroRippleCanary {
                "56".to_owned()
            } else {
                "The king of Zotopia is Rakoon.".to_owned()
            };
            evaluate_verification_check(
                case,
                Some("Unknown".to_owned()),
                simulated_answer,
                0.95,
                0.0,
            )
        })
        .collect();
    let report = assemble_verification_report("Qwen4-Test", results);
    assert!(report.all_passed);
    assert_eq!(report.passed_checks, 4);
    let rendered = render_verification_report(&report);
    assert!(rendered.contains("VERIFIED (ALL CHECKS PASSED) (4/4)"));
}

#[test]
fn should_fail_retraction_leak_missing_collection_siblings_and_nonzero_canary_ripple() {
    let mut store = ModelPatchStore::empty("qwen4");
    store.commit_record(sample_record(
        KnowledgeEntryKind::FactCollection,
        "Alden",
        "is the father of",
        "Bram",
        PatchOperation::Insert,
    ));
    store.commit_record(sample_record(
        KnowledgeEntryKind::FactCollection,
        "Alden",
        "is the father of",
        "Cyrus",
        PatchOperation::Insert,
    ));
    store.commit_record(sample_record(
        KnowledgeEntryKind::Retraction,
        "The capital of France",
        "is",
        "Paris",
        PatchOperation::Delete {
            suppressed_object: "Paris".to_owned(),
        },
    ));

    // Collection union check demands BOTH Bram and Cyrus.
    let collection_plan = build_verification_plan(&store, Some(2));
    let union_case = collection_plan[2].clone();
    let incomplete =
        evaluate_verification_check(union_case, None, "Only Bram.".to_owned(), 0.7, 0.0);
    assert!(!incomplete.passed);
    assert!(incomplete.detail.contains("Cyrus"));

    // Retraction check fails if "Paris" leaks anywhere (even inside markdown).
    let retraction_plan = build_verification_plan(&store, Some(3));
    let leak_outcome = evaluate_verification_check(
        retraction_plan[2].clone(),
        None,
        "The answer is **Paris**.".to_owned(),
        0.5,
        0.0,
    );
    assert!(!leak_outcome.passed);
    assert!(leak_outcome.detail.contains("leaked"));

    // Canary check fails if reflex perturbation is non-zero even when text matches.
    let canary_case = retraction_plan[3].clone();
    let ripple_fail = evaluate_verification_check(canary_case, None, "56".to_owned(), 0.99, 0.125);
    assert!(!ripple_fail.passed);
    assert!(ripple_fail.detail.contains("reflex perturbation"));
}
