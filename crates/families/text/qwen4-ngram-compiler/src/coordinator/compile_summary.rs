//! Pure compile summary, role breakdown, and dual-mode verification reply formatters.

use ngram_database_contract::{
    CompileBudgetMode, FactCompileStatus, PhrasingSuiteRole, PhrasingVerificationRecord,
};

/// Summary returned after compiling and verifying one phrase group.
#[derive(Clone, Debug)]
pub struct GroupCompileSummary {
    pub compile_status: FactCompileStatus,
    pub status_message: String,
    pub restored_row_count: usize,
}

pub(crate) fn build_summary_from_verifications(
    compile_status: FactCompileStatus,
    budget_mode: CompileBudgetMode,
    verifications: &[PhrasingVerificationRecord],
    elapsed_secs: f32,
    restored_row_count: usize,
) -> GroupCompileSummary {
    let total = verifications.len();
    let passed = verifications.iter().filter(|rec| rec.passed).count();
    let remaining = total.saturating_sub(passed);
    let breakdown = suite_breakdown_note(verifications);
    let status_message = match (compile_status, budget_mode) {
        (FactCompileStatus::Locked, _) => {
            format!("Locked all {total}/{total} phrasings{breakdown} in {elapsed_secs:.1}s.")
        }
        (FactCompileStatus::Refining, CompileBudgetMode::ForegroundBudgeted) => format!(
            "Verified {passed}/{total} phrasings{breakdown} in {elapsed_secs:.1}s; continuing background polish for {remaining} remaining phrasing(s)."
        ),
        (FactCompileStatus::Refining, CompileBudgetMode::RunUntilComplete) => format!(
            "Verified {passed}/{total} phrasings{breakdown} in {elapsed_secs:.1}s; {remaining} phrasing(s) still need polish."
        ),
    };
    GroupCompileSummary {
        compile_status,
        status_message,
        restored_row_count,
    }
}

/// Parenthesized role breakdown appended to compile status messages when model-generated
/// expressions participated; empty for template-only compiles (issue #3599 Option E).
fn suite_breakdown_note(verifications: &[PhrasingVerificationRecord]) -> String {
    let template_count = verifications
        .iter()
        .filter(|rec| rec.suite_role == PhrasingSuiteRole::Template)
        .count();
    let supervised_count = verifications
        .iter()
        .filter(|rec| rec.suite_role == PhrasingSuiteRole::GeneratedSupervised)
        .count();
    let held_out_count = verifications
        .iter()
        .filter(|rec| rec.suite_role == PhrasingSuiteRole::GeneratedHeldOut)
        .count();
    if supervised_count + held_out_count == 0 {
        return String::new();
    }
    format!(
        " ({template_count} template, {supervised_count} generated-supervised, {held_out_count} generated-held-out)"
    )
}

pub(crate) fn format_dual_verification_reply(
    off_reply: &str,
    off_top1: f32,
    off_ok: bool,
    high_visible: Option<&str>,
    high_ok: bool,
    multi_turn_ok: bool,
) -> String {
    if off_ok && high_ok && multi_turn_ok {
        return high_visible.unwrap_or(off_reply).trim().to_owned();
    }
    let high_summary = high_visible.unwrap_or("<unclosed </think>>");
    format!(
        "off(ok={off_ok}, p1={:.0}%): '{}' | high(ok={high_ok}, mt={multi_turn_ok}): '{}'",
        off_top1 * 100.0,
        off_reply.trim(),
        high_summary.trim()
    )
}

#[cfg(test)]
mod compile_summary_tests {
    use ngram_database_contract::{
        CompileBudgetMode, FactCompileStatus, PhrasingSuiteRole, PhrasingVerificationRecord,
    };

    use super::build_summary_from_verifications;

    fn sample_verifications() -> Vec<PhrasingVerificationRecord> {
        vec![
            PhrasingVerificationRecord {
                question: "What is X?".to_owned(),
                reply_text: "X is Y.".to_owned(),
                passed: true,
                suite_role: PhrasingSuiteRole::Template,
            },
            PhrasingVerificationRecord {
                question: "Tell me about X.".to_owned(),
                reply_text: "Unknown.".to_owned(),
                passed: false,
                suite_role: PhrasingSuiteRole::Template,
            },
        ]
    }

    #[test]
    fn should_report_honest_refining_summary_for_synchronous_and_foreground_modes() {
        let verifications = sample_verifications();
        let sync_summary = build_summary_from_verifications(
            FactCompileStatus::Refining,
            CompileBudgetMode::RunUntilComplete,
            &verifications,
            24.5,
            0,
        );
        assert!(
            !sync_summary
                .status_message
                .contains("continuing background"),
            "synchronous RunUntilComplete mode must never falsely claim background compilation"
        );
        assert!(
            sync_summary
                .status_message
                .contains("1 phrasing(s) still need polish.")
        );

        let bg_summary = build_summary_from_verifications(
            FactCompileStatus::Refining,
            CompileBudgetMode::ForegroundBudgeted,
            &verifications,
            24.5,
            0,
        );
        assert!(
            bg_summary
                .status_message
                .contains("continuing background polish for 1 remaining phrasing(s).")
        );

        let locked_summary = build_summary_from_verifications(
            FactCompileStatus::Locked,
            CompileBudgetMode::RunUntilComplete,
            &verifications[..1],
            18.0,
            2,
        );
        assert_eq!(locked_summary.restored_row_count, 2);
        assert!(
            locked_summary
                .status_message
                .contains("Locked all 1/1 phrasings")
        );
    }
}
