//! Human-readable renderers for [`MutationOutcome`] and [`SelectReport`].

use std::fmt::Write as _;
use std::path::Path;

use crate::explain::append_predicted_candidates_section;

use super::dml_types::{MutationOutcome, PromptFraming, SelectReport};

/// Formats a committed [`MutationOutcome`] for terminal output.
#[must_use]
pub fn render_mutation_outcome(outcome: &MutationOutcome, patch_path: &Path) -> String {
    let reflex_note = if outcome.alpha == 0.0 && outcome.beta == 0.0 {
        "session cartridge only (instant rule/collection commit)".to_owned()
    } else {
        format!(
            "L{:02} reflex alpha=+{:.1}, beta=-{:.1}",
            outcome.target_layer, outcome.alpha, outcome.beta
        )
    };
    format!(
        "{} COMMITTED: record=#{} | kind={} | {}\n  Entry: {}\n  Saved: {}\n",
        outcome.operation_verb,
        outcome.record_id,
        outcome.entry_kind.label(),
        reflex_note,
        outcome.way2_statement,
        patch_path.display()
    )
}

/// Formats a [`SelectReport`] as human-readable SQL / `Ask & Inspect` output.
#[must_use]
pub fn render_select_report(report: &SelectReport) -> String {
    let mut output = String::new();
    let _ = writeln!(
        output,
        "SELECT — {} (mode={:?}, framing={:?}, knowledge_pack_cartridge={})",
        report.model_name, report.mode, report.effective_framing, report.way2_prefix_applied
    );
    let _ = writeln!(output, "Prompt: {:?}", report.prompt);
    if let Some(provenance) = &report.provenance {
        let _ = writeln!(output, "Provenance: {}", provenance.summary);
    }
    if report.triggered_way1_experts.is_empty() {
        let _ = writeln!(
            output,
            "Reflex Override: 0 matches (0.0000 weight perturbation)"
        );
    } else {
        for trigger in &report.triggered_way1_experts {
            let _ = writeln!(
                output,
                "Reflex Override FIRED: record=#{} at L{:02} (cosine={:.4}, gate={:.3})",
                trigger.record_id, trigger.layer_index, trigger.cosine_score, trigger.gate_strength
            );
        }
    }
    let heading = format!("\nTOP {} PREDICTIONS:", report.top_predictions.len());
    append_predicted_candidates_section(&mut output, &heading, &report.top_predictions);
    if !report.generated_continuation.is_empty() {
        match report.effective_framing {
            PromptFraming::ConversationalChat => {
                let _ = writeln!(
                    output,
                    "\nASSISTANT ANSWER:\n  {}",
                    report.generated_continuation.trim()
                );
            }
            PromptFraming::RawCompletion | PromptFraming::Auto => {
                let _ = writeln!(
                    output,
                    "\nGENERATED CONTINUATION:\n  {}{}",
                    report.prompt, report.generated_continuation
                );
            }
        }
    }
    output
}
