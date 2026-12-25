//! Human-readable terminal renderer for [`KnowledgeVerificationReport`].

use std::fmt::Write as _;

use super::verification_types::KnowledgeVerificationReport;

/// Formats a [`KnowledgeVerificationReport`] as a clear 4-Check scorecard.
#[must_use]
pub fn render_verification_report(report: &KnowledgeVerificationReport) -> String {
    let mut output = String::new();
    let overall_badge = if report.all_passed {
        "VERIFIED (ALL CHECKS PASSED)"
    } else {
        "ATTENTION NEEDED (CHECKS FAILED)"
    };
    let _ = writeln!(
        output,
        "KNOWLEDGE PACK SCORECARD — {} — {} ({}/{})",
        report.model_name, overall_badge, report.passed_checks, report.total_checks
    );
    let _ = writeln!(
        output,
        "=============================================================================="
    );
    for check in &report.checks {
        let status = if check.passed { "[PASS]" } else { "[FAIL]" };
        let _ = writeln!(
            output,
            "{status} {} — {}",
            check.case.kind.label(),
            check.case.title
        );
        let _ = writeln!(output, "  Prompt: {:?}", check.case.prompt);
        if let Some(baseline) = &check.baseline_answer {
            let _ = writeln!(output, "  Before: {}", baseline.trim());
        }
        let _ = writeln!(
            output,
            "  After:  {} (top-1 {:.1}%)",
            check.patched_answer.trim(),
            check.patched_top1_probability * 100.0
        );
        let _ = writeln!(output, "  Verdict: {}\n", check.detail);
    }
    output
}
