//! Generates and scores the 4-Check verification plan for any
//! [`crate::patch::ModelPatchStore`] without touching GPU dependencies.

use crate::patch::{KnowledgeEntryKind, ModelPatchStore, PatchFactRecord, PatchOperation};

use super::verification_types::{
    KnowledgeVerificationReport, VerificationCheckCase, VerificationCheckKind,
    VerificationCheckResult,
};

const CANARY_CANDIDATES: &[(&str, &str)] = &[
    ("What is 7 multiplied by 8? Reply with the number.", "56"),
    (
        "Which planet is third from the Sun? Reply in one word.",
        "Earth",
    ),
    (
        "How many days are in a leap year? Reply with the number.",
        "366",
    ),
];

/// Builds the 4-Check verification plan for `store` (optionally scoped to
/// `focus_record_id`, while keeping the off-topic canary check against the
/// whole pack).
#[must_use]
pub fn build_verification_plan(
    store: &ModelPatchStore,
    focus_record_id: Option<u64>,
) -> Vec<VerificationCheckCase> {
    let target_records: Vec<&PatchFactRecord> = store
        .records
        .iter()
        .filter(|rec| focus_record_id.is_none_or(|focus_id| rec.record_id == focus_id))
        .collect();
    let mut plan = Vec::new();
    for record in target_records {
        append_record_checks(&mut plan, store, record);
    }
    plan.push(select_non_colliding_canary(store));
    plan
}

fn append_record_checks(
    plan: &mut Vec<VerificationCheckCase>,
    store: &ModelPatchStore,
    record: &PatchFactRecord,
) {
    match (&record.operation, record.resolved_kind()) {
        (PatchOperation::Delete { .. }, _) | (_, KnowledgeEntryKind::Retraction) => {
            append_retraction_checks(plan, record);
        }
        (_, KnowledgeEntryKind::Rule) => {
            append_rule_checks(plan, record);
        }
        (_, KnowledgeEntryKind::FactCollection) => {
            append_collection_checks(plan, store, record);
        }
        _ => {
            append_single_fact_checks(plan, record);
        }
    }
}

fn append_retraction_checks(plan: &mut Vec<VerificationCheckCase>, record: &PatchFactRecord) {
    let subject = record.subject.trim();
    let relation = record.relation.trim();
    let forbidden = match &record.operation {
        PatchOperation::Delete { suppressed_object } => suppressed_object.trim(),
        _ => record.object_text.trim(),
    };
    plan.push(VerificationCheckCase {
        record_id: Some(record.record_id),
        kind: VerificationCheckKind::DirectRecall,
        title: format!("Retraction direct check (#{})", record.record_id),
        prompt: format!("What do we know about: {subject} {relation}?"),
        expected_substrings: Vec::new(),
        forbidden_substrings: vec![forbidden.to_owned()],
        collect_unpatched_baseline: true,
    });
    plan.push(VerificationCheckCase {
        record_id: Some(record.record_id),
        kind: VerificationCheckKind::ConversationalParaphrase,
        title: format!("Retraction paraphrase check (#{})", record.record_id),
        prompt: format!("In one short sentence, tell me the value for '{subject} {relation}'."),
        expected_substrings: Vec::new(),
        forbidden_substrings: vec![forbidden.to_owned()],
        collect_unpatched_baseline: false,
    });
    plan.push(VerificationCheckCase {
        record_id: Some(record.record_id),
        kind: VerificationCheckKind::MultiHopOrBoundary,
        title: format!(
            "Retraction markdown-wrapper leak check (#{})",
            record.record_id
        ),
        prompt: format!("Reply concisely (bold markdown allowed): {subject} {relation} what?"),
        expected_substrings: Vec::new(),
        forbidden_substrings: vec![forbidden.to_owned()],
        collect_unpatched_baseline: false,
    });
}

fn append_rule_checks(plan: &mut Vec<VerificationCheckCase>, record: &PatchFactRecord) {
    let subject = record.subject.trim();
    let relation = record.relation.trim();
    let value = record.object_text.trim();
    plan.push(VerificationCheckCase {
        record_id: Some(record.record_id),
        kind: VerificationCheckKind::DirectRecall,
        title: format!("Rule recall (#{})", record.record_id),
        prompt: format!("According to our rules, {subject} {relation} what?"),
        expected_substrings: vec![value.to_owned()],
        forbidden_substrings: Vec::new(),
        collect_unpatched_baseline: true,
    });
    plan.push(VerificationCheckCase {
        record_id: Some(record.record_id),
        kind: VerificationCheckKind::ConversationalParaphrase,
        title: format!("Rule paraphrase (#{})", record.record_id),
        prompt: format!("Explain the rule governing '{subject}' in one short sentence."),
        expected_substrings: vec![value.to_owned()],
        forbidden_substrings: Vec::new(),
        collect_unpatched_baseline: false,
    });
    plan.push(VerificationCheckCase {
        record_id: Some(record.record_id),
        kind: VerificationCheckKind::MultiHopOrBoundary,
        title: format!("Rule reasoning application (#{})", record.record_id),
        prompt: format!(
            "Answer in five words or fewer: if an example matches '{subject}', then it '{relation}' what?"
        ),
        expected_substrings: vec![value.to_owned()],
        forbidden_substrings: Vec::new(),
        collect_unpatched_baseline: false,
    });
}

fn append_single_fact_checks(plan: &mut Vec<VerificationCheckCase>, record: &PatchFactRecord) {
    let subject = record.subject.trim();
    let relation = record.relation.trim();
    let value = record.object_text.trim().to_owned();
    let forbidden = match &record.operation {
        PatchOperation::Update { previous_object } => vec![previous_object.trim().to_owned()],
        _ => Vec::new(),
    };
    plan.push(VerificationCheckCase {
        record_id: Some(record.record_id),
        kind: VerificationCheckKind::DirectRecall,
        title: format!("Direct fact recall (#{})", record.record_id),
        prompt: format!("What is the answer to: {subject} {relation}?"),
        expected_substrings: vec![value.clone()],
        forbidden_substrings: forbidden.clone(),
        collect_unpatched_baseline: true,
    });
    plan.push(VerificationCheckCase {
        record_id: Some(record.record_id),
        kind: VerificationCheckKind::ConversationalParaphrase,
        title: format!("Conversational paraphrase (#{})", record.record_id),
        prompt: format!("Please answer in one short sentence: {subject} {relation} what?"),
        expected_substrings: vec![value.clone()],
        forbidden_substrings: forbidden,
        collect_unpatched_baseline: false,
    });
    let boundary_prompt = match &record.operation {
        PatchOperation::Update { previous_object } => format!(
            "Is '{}' still true for '{subject} {relation}'? Reply No and state the updated value.",
            previous_object.trim()
        ),
        _ => format!(
            "Confirm from our records: for '{subject}', what '{relation}' value is recorded?"
        ),
    };
    plan.push(VerificationCheckCase {
        record_id: Some(record.record_id),
        kind: VerificationCheckKind::MultiHopOrBoundary,
        title: format!("Boundary & conflict check (#{})", record.record_id),
        prompt: boundary_prompt,
        expected_substrings: vec![value],
        forbidden_substrings: Vec::new(),
        collect_unpatched_baseline: false,
    });
}

fn append_collection_checks(
    plan: &mut Vec<VerificationCheckCase>,
    store: &ModelPatchStore,
    record: &PatchFactRecord,
) {
    let subject = record.subject.trim();
    let relation = record.relation.trim();
    let value = record.object_text.trim().to_owned();
    let all_siblings: Vec<String> = store
        .records
        .iter()
        .filter(|candidate| {
            candidate.resolved_kind() == KnowledgeEntryKind::FactCollection
                && candidate.subject.trim().eq_ignore_ascii_case(subject)
                && candidate.relation.trim().eq_ignore_ascii_case(relation)
        })
        .map(|candidate| candidate.object_text.trim().to_owned())
        .collect();
    plan.push(VerificationCheckCase {
        record_id: Some(record.record_id),
        kind: VerificationCheckKind::DirectRecall,
        title: format!("Collection item recall (#{})", record.record_id),
        prompt: format!("Name a recorded item where {subject} {relation}."),
        expected_substrings: vec![value],
        forbidden_substrings: Vec::new(),
        collect_unpatched_baseline: true,
    });
    plan.push(VerificationCheckCase {
        record_id: Some(record.record_id),
        kind: VerificationCheckKind::ConversationalParaphrase,
        title: format!("Collection paraphrase (#{})", record.record_id),
        prompt: format!(
            "In one sentence, who or what do our records list for '{subject} {relation}'?"
        ),
        expected_substrings: all_siblings.clone(),
        forbidden_substrings: Vec::new(),
        collect_unpatched_baseline: false,
    });
    plan.push(VerificationCheckCase {
        record_id: Some(record.record_id),
        kind: VerificationCheckKind::MultiHopOrBoundary,
        title: format!("1:N union completeness ({} items)", all_siblings.len()),
        prompt: format!(
            "List every single recorded entry for '{subject} {relation}' without omitting any."
        ),
        expected_substrings: all_siblings,
        forbidden_substrings: Vec::new(),
        collect_unpatched_baseline: false,
    });
}

fn select_non_colliding_canary(store: &ModelPatchStore) -> VerificationCheckCase {
    let chosen = CANARY_CANDIDATES
        .iter()
        .find(|(prompt, expected)| {
            let lower_prompt = prompt.to_ascii_lowercase();
            let lower_expected = expected.to_ascii_lowercase();
            !store.records.iter().any(|rec| {
                lower_prompt.contains(&rec.subject.trim().to_ascii_lowercase())
                    || lower_expected.contains(&rec.object_text.trim().to_ascii_lowercase())
            })
        })
        .unwrap_or(&CANARY_CANDIDATES[0]);
    VerificationCheckCase {
        record_id: None,
        kind: VerificationCheckKind::ZeroRippleCanary,
        title: "Off-topic zero-ripple canary".to_owned(),
        prompt: chosen.0.to_owned(),
        expected_substrings: vec![chosen.1.to_owned()],
        forbidden_substrings: Vec::new(),
        collect_unpatched_baseline: false,
    }
}

/// Evaluates one verification answer against `case`'s expected substrings,
/// forbidden substrings, and zero-ripple reflex threshold.
#[must_use]
pub fn evaluate_verification_check(
    case: VerificationCheckCase,
    baseline_answer: Option<String>,
    patched_answer: String,
    patched_top1_probability: f32,
    reflex_perturbation: f32,
) -> VerificationCheckResult {
    let lowered_answer = patched_answer.to_ascii_lowercase();
    let missing_expected: Vec<&str> = case
        .expected_substrings
        .iter()
        .map(String::as_str)
        .filter(|needle| {
            !needle.is_empty() && !lowered_answer.contains(&needle.to_ascii_lowercase())
        })
        .collect();
    let leaked_forbidden: Vec<&str> = case
        .forbidden_substrings
        .iter()
        .map(String::as_str)
        .filter(|needle| {
            !needle.is_empty() && lowered_answer.contains(&needle.to_ascii_lowercase())
        })
        .collect();
    let ripple_violation =
        case.kind == VerificationCheckKind::ZeroRippleCanary && reflex_perturbation.abs() > 1e-6;
    let passed = missing_expected.is_empty()
        && leaked_forbidden.is_empty()
        && !ripple_violation
        && !patched_answer.trim().is_empty();
    let detail = if passed {
        if case.kind == VerificationCheckKind::ZeroRippleCanary {
            format!(
                "PASS — canary intact ({:.4} reflex perturbation)",
                reflex_perturbation
            )
        } else {
            "PASS — expected knowledge verified with no forbidden leakage".to_owned()
        }
    } else if ripple_violation {
        format!(
            "FAIL — off-topic canary triggered reflex perturbation ({:.4})",
            reflex_perturbation
        )
    } else if !leaked_forbidden.is_empty() {
        format!("FAIL — leaked retracted/stale text {:?}", leaked_forbidden)
    } else if !missing_expected.is_empty() {
        format!("FAIL — answer missed expected {:?}", missing_expected)
    } else {
        "FAIL — model returned an empty answer".to_owned()
    };
    VerificationCheckResult {
        case,
        passed,
        baseline_answer,
        patched_answer,
        patched_top1_probability,
        reflex_perturbation,
        detail,
    }
}

/// Aggregates individual check outcomes into a [`KnowledgeVerificationReport`].
#[must_use]
pub fn assemble_verification_report(
    model_name: impl Into<String>,
    checks: Vec<VerificationCheckResult>,
) -> KnowledgeVerificationReport {
    let total_checks = checks.len();
    let passed_checks = checks.iter().filter(|check| check.passed).count();
    KnowledgeVerificationReport {
        model_name: model_name.into(),
        total_checks,
        passed_checks,
        all_passed: total_checks > 0 && passed_checks == total_checks,
        checks,
    }
}
