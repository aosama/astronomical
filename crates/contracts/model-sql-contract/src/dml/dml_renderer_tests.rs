use std::path::Path;

use crate::explain::PredictedTokenCandidate;
use crate::patch::{ExecutionMode, KnowledgeEntryKind, RelationCardinality};

use super::dml_renderer::{render_mutation_outcome, render_select_report};
use super::dml_types::{
    AnswerProvenance, AnswerProvenanceKind, MutationOutcome, PromptFraming, SelectReport,
    TriggeredVirtualExpert,
};

#[test]
fn should_render_mutation_outcome_for_reflex_and_instant_rule_commits() {
    let outcome = MutationOutcome {
        record_id: 3,
        entry_kind: KnowledgeEntryKind::SingleFact,
        operation_verb: "UPDATE".to_owned(),
        cardinality: RelationCardinality::UniqueOneToOne,
        target_layer: 33,
        alpha: 12.0,
        beta: 12.0,
        way2_statement: "UPDATED FACT: The capital of France is Lyon.".to_owned(),
        base_top_prediction: None,
    };
    let rendered = render_mutation_outcome(&outcome, Path::new("/tmp/facts.patch.json"));
    assert!(rendered.contains("UPDATE COMMITTED: record=#3"));
    assert!(rendered.contains("kind=Single Fact (1:1)"));
    assert!(rendered.contains("L33 reflex alpha=+12.0, beta=-12.0"));

    let rule_outcome = MutationOutcome {
        record_id: 4,
        entry_kind: KnowledgeEntryKind::Rule,
        operation_verb: "INSERT".to_owned(),
        alpha: 0.0,
        beta: 0.0,
        way2_statement: "RULE: A brother of your father is your uncle.".to_owned(),
        ..outcome
    };
    let rendered_rule = render_mutation_outcome(&rule_outcome, Path::new("/tmp/facts.patch.json"));
    assert!(rendered_rule.contains("session cartridge only (instant rule/collection commit)"));
}

#[test]
fn should_resolve_auto_prompt_framing_for_questions_and_completion_stems() {
    assert_eq!(
        PromptFraming::Auto.resolve_for_prompt("who is the king of zotopia?"),
        PromptFraming::ConversationalChat
    );
    assert_eq!(
        PromptFraming::Auto.resolve_for_prompt("What is the latest version of mlx-bridge"),
        PromptFraming::ConversationalChat
    );
    assert_eq!(
        PromptFraming::Auto.resolve_for_prompt("The capital of France is"),
        PromptFraming::RawCompletion
    );
    assert_eq!(
        PromptFraming::RawCompletion.resolve_for_prompt("who is the king of zotopia?"),
        PromptFraming::RawCompletion
    );
}

#[test]
fn should_render_select_report_for_zero_ripple_chat_and_provenance() {
    let zero_ripple = SelectReport {
        model_name: "Qwen4-35B-A3B".to_owned(),
        mode: ExecutionMode::Way1,
        effective_framing: PromptFraming::RawCompletion,
        prompt: "The capital of Germany is".to_owned(),
        way2_prefix_applied: false,
        triggered_way1_experts: Vec::new(),
        provenance: Some(AnswerProvenance {
            kind: AnswerProvenanceKind::ConfidentBaseKnowledge,
            top1_probability: 0.42,
            matched_record_ids: Vec::new(),
            summary: "Base checkpoint knowledge (42.0% top-1 confidence)".to_owned(),
        }),
        top_predictions: vec![PredictedTokenCandidate {
            rank: 1,
            token_id: 1,
            decoded_text: " Berlin".to_owned(),
            logit: 14.2,
            probability: 0.42,
        }],
        generated_continuation: String::new(),
    };
    let rendered_idle = render_select_report(&zero_ripple);
    assert!(rendered_idle.contains("0 matches (0.0000 weight perturbation)"));
    assert!(rendered_idle.contains("Provenance: Base checkpoint knowledge"));

    let fired_chat = SelectReport {
        mode: ExecutionMode::Unified,
        effective_framing: PromptFraming::ConversationalChat,
        way2_prefix_applied: true,
        triggered_way1_experts: vec![TriggeredVirtualExpert {
            record_id: 1,
            layer_index: 33,
            cosine_score: 1.0,
            gate_strength: 1.0,
        }],
        generated_continuation: "The king of Zotopia is Rakoon.".to_owned(),
        ..zero_ripple
    };
    let rendered_fired = render_select_report(&fired_chat);
    assert!(rendered_fired.contains("FIRED: record=#1 at L33 (cosine=1.0000, gate=1.000)"));
    assert!(rendered_fired.contains("ASSISTANT ANSWER:\n  The king of Zotopia is Rakoon."));
}
