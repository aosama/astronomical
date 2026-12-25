use std::path::Path;

use crate::explain::PredictedTokenCandidate;
use crate::patch::{ExecutionMode, RelationCardinality};

use super::dml_renderer::{render_mutation_outcome, render_select_report};
use super::dml_types::{MutationOutcome, SelectReport, TriggeredVirtualExpert};

#[test]
fn should_render_mutation_outcome_with_layer_gains_and_path() {
    let outcome = MutationOutcome {
        record_id: 3,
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
    assert!(rendered.contains("layer=L33"));
    assert!(rendered.contains("alpha=+12.0, beta=-12.0"));
    assert!(rendered.contains("/tmp/facts.patch.json"));
}

#[test]
fn should_render_select_report_for_zero_ripple_and_fired_virtual_expert() {
    let zero_ripple = SelectReport {
        model_name: "Qwen4-35B-A3B".to_owned(),
        mode: ExecutionMode::Way1,
        prompt: "The capital of Germany is".to_owned(),
        way2_prefix_applied: false,
        triggered_way1_experts: Vec::new(),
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
    assert!(rendered_idle.contains("0 matches (0.0000 perturbation)"));
    assert!(!rendered_idle.contains("GENERATED CONTINUATION:"));

    let fired = SelectReport {
        mode: ExecutionMode::Dual,
        way2_prefix_applied: true,
        triggered_way1_experts: vec![TriggeredVirtualExpert {
            record_id: 1,
            layer_index: 33,
            cosine_score: 1.0,
            gate_strength: 1.0,
        }],
        generated_continuation: " Lyon.".to_owned(),
        ..zero_ripple
    };
    let rendered_fired = render_select_report(&fired);
    assert!(rendered_fired.contains("FIRED: record=#1 at L33 (cosine=1.0000, gate=1.000)"));
    assert!(rendered_fired.contains("GENERATED CONTINUATION:"));
}
