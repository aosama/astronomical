//! Human-readable renderers for [`MutationOutcome`] and [`SelectReport`].

use std::fmt::Write as _;
use std::path::Path;

use crate::explain::append_predicted_candidates_section;

use super::dml_types::{MutationOutcome, SelectReport};

/// Formats a committed [`MutationOutcome`] for terminal output.
#[must_use]
pub fn render_mutation_outcome(outcome: &MutationOutcome, patch_path: &Path) -> String {
    format!(
        "{} COMMITTED: record=#{} | cardinality={} | layer=L{:02} | Way1 alpha=+{:.1}, beta=-{:.1}\n  Way2: {}\n  Saved: {}\n",
        outcome.operation_verb,
        outcome.record_id,
        outcome.cardinality.label(),
        outcome.target_layer,
        outcome.alpha,
        outcome.beta,
        outcome.way2_statement,
        patch_path.display()
    )
}

/// Formats a [`SelectReport`] as human-readable SQL query output.
#[must_use]
pub fn render_select_report(report: &SelectReport) -> String {
    let mut output = String::new();
    let _ = writeln!(
        output,
        "SELECT — {} (mode={:?}, way2_cartridge={})",
        report.model_name, report.mode, report.way2_prefix_applied
    );
    let _ = writeln!(output, "Prompt: {:?}", report.prompt);
    if report.triggered_way1_experts.is_empty() {
        let _ = writeln!(
            output,
            "Way 1 Virtual 257th Expert: 0 matches (0.0000 perturbation)"
        );
    } else {
        for trigger in &report.triggered_way1_experts {
            let _ = writeln!(
                output,
                "Way 1 Virtual 257th Expert FIRED: record=#{} at L{:02} (cosine={:.4}, gate={:.3})",
                trigger.record_id, trigger.layer_index, trigger.cosine_score, trigger.gate_strength
            );
        }
    }
    let heading = format!("\nTOP {} PREDICTIONS:", report.top_predictions.len());
    append_predicted_candidates_section(&mut output, &heading, &report.top_predictions);
    if !report.generated_continuation.is_empty() {
        let _ = writeln!(
            output,
            "\nGENERATED CONTINUATION:\n  {}{}",
            report.prompt, report.generated_continuation
        );
    }
    output
}
