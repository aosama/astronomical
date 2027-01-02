//! The checked-in duplication baseline and the ratchet rule over it: the
//! repeated-line count of each language's production and test corpus may stay
//! where it is or go down, never up.

use serde_json::{Value, json};

pub(crate) const BASELINE_RELATIVE_PATH: &str = "duplication-baseline.json";

const PRODUCTION_FIELD: &str = "production_repeated_lines";
const TEST_FIELD: &str = "test_repeated_lines";
const SWIFT_PRODUCTION_FIELD: &str = "swift_production_repeated_lines";
const SWIFT_TEST_FIELD: &str = "swift_test_repeated_lines";
const TYPESCRIPT_PRODUCTION_FIELD: &str = "typescript_production_repeated_lines";
const TYPESCRIPT_TEST_FIELD: &str = "typescript_test_repeated_lines";

/// The repeated-line count of every measured corpus: what `--write` records
/// and what a workspace run measures.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct RepeatedLineCounts {
    pub(crate) production_repeated_lines: usize,
    pub(crate) test_repeated_lines: usize,
    pub(crate) swift_production_repeated_lines: usize,
    pub(crate) swift_test_repeated_lines: usize,
    pub(crate) typescript_production_repeated_lines: usize,
    pub(crate) typescript_test_repeated_lines: usize,
}

/// Counts parsed from a committed `duplication-baseline.json`. The Rust counts
/// have existed since the file's introduction and are always required; the
/// Swift and TypeScript counts are `None` only when judging against an older
/// baseline commit that predates multi-language coverage (issue #3379).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CommittedBaselineCounts {
    pub(crate) production_repeated_lines: usize,
    pub(crate) test_repeated_lines: usize,
    pub(crate) swift_production_repeated_lines: Option<usize>,
    pub(crate) swift_test_repeated_lines: Option<usize>,
    pub(crate) typescript_production_repeated_lines: Option<usize>,
    pub(crate) typescript_test_repeated_lines: Option<usize>,
}

impl From<RepeatedLineCounts> for CommittedBaselineCounts {
    fn from(repeated_line_counts: RepeatedLineCounts) -> Self {
        Self {
            production_repeated_lines: repeated_line_counts.production_repeated_lines,
            test_repeated_lines: repeated_line_counts.test_repeated_lines,
            swift_production_repeated_lines: Some(
                repeated_line_counts.swift_production_repeated_lines,
            ),
            swift_test_repeated_lines: Some(repeated_line_counts.swift_test_repeated_lines),
            typescript_production_repeated_lines: Some(
                repeated_line_counts.typescript_production_repeated_lines,
            ),
            typescript_test_repeated_lines: Some(
                repeated_line_counts.typescript_test_repeated_lines,
            ),
        }
    }
}

/// How one corpus compares with its baseline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum CorpusComparison {
    Held,
    Lowered,
    Grown,
}

/// One corpus judged against the baseline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CorpusVerdict {
    pub(crate) corpus_name: &'static str,
    pub(crate) baseline_repeated_lines: usize,
    pub(crate) measured_repeated_lines: usize,
    pub(crate) comparison: CorpusComparison,
}

impl CorpusVerdict {
    fn judge(corpus_name: &'static str, baseline_lines: usize, measured_lines: usize) -> Self {
        let comparison = if measured_lines > baseline_lines {
            CorpusComparison::Grown
        } else if measured_lines < baseline_lines {
            CorpusComparison::Lowered
        } else {
            CorpusComparison::Held
        };
        Self {
            corpus_name,
            baseline_repeated_lines: baseline_lines,
            measured_repeated_lines: measured_lines,
            comparison,
        }
    }
}

/// Judges every corpus recorded in `baseline_counts` against `measured_counts`.
pub(crate) fn judge_against_baseline(
    baseline_counts: CommittedBaselineCounts,
    measured_counts: RepeatedLineCounts,
) -> Vec<CorpusVerdict> {
    let mut verdicts = vec![
        CorpusVerdict::judge(
            "production",
            baseline_counts.production_repeated_lines,
            measured_counts.production_repeated_lines,
        ),
        CorpusVerdict::judge(
            "test",
            baseline_counts.test_repeated_lines,
            measured_counts.test_repeated_lines,
        ),
    ];
    let optional_corpora = [
        (
            "swift_production",
            baseline_counts.swift_production_repeated_lines,
            measured_counts.swift_production_repeated_lines,
        ),
        (
            "swift_test",
            baseline_counts.swift_test_repeated_lines,
            measured_counts.swift_test_repeated_lines,
        ),
        (
            "typescript_production",
            baseline_counts.typescript_production_repeated_lines,
            measured_counts.typescript_production_repeated_lines,
        ),
        (
            "typescript_test",
            baseline_counts.typescript_test_repeated_lines,
            measured_counts.typescript_test_repeated_lines,
        ),
    ];
    for (corpus_name, baseline_lines, measured_lines) in optional_corpora {
        if let Some(baseline_lines) = baseline_lines {
            verdicts.push(CorpusVerdict::judge(
                corpus_name,
                baseline_lines,
                measured_lines,
            ));
        }
    }
    verdicts
}

/// Judges the measured counts against the baseline committed at the ref the
/// run is checked against. `None` when that ref holds no baseline yet, which
/// is the case for the commit that first added the baseline file.
pub(crate) fn judge_committed_baseline(
    committed_baseline_text: Option<&str>,
    measured_counts: RepeatedLineCounts,
) -> Result<Option<Vec<CorpusVerdict>>, String> {
    let Some(committed_baseline_text) = committed_baseline_text else {
        return Ok(None);
    };
    let baseline_counts = parse_baseline(committed_baseline_text)?;
    Ok(Some(judge_against_baseline(
        baseline_counts,
        measured_counts,
    )))
}

/// Whether git's refusal to show a file means the file is absent at that
/// ref, as opposed to the ref itself being unknown, which must fail the run
/// rather than skip the ratchet.
pub(crate) fn is_absent_at_ref_message(git_show_stderr: &str) -> bool {
    git_show_stderr.contains("does not exist in")
        || git_show_stderr.contains("exists on disk, but not in")
}

/// Whether any corpus grew past its baseline.
pub(crate) fn has_grown_corpus(corpus_verdicts: &[CorpusVerdict]) -> bool {
    for corpus_verdict in corpus_verdicts {
        if corpus_verdict.comparison == CorpusComparison::Grown {
            return true;
        }
    }
    false
}

/// Parses a baseline JSON document. Present fields must be whole numbers;
/// malformed JSON or non-count values always fail.
pub(crate) fn parse_baseline(baseline_text: &str) -> Result<CommittedBaselineCounts, String> {
    let baseline_document = parse_baseline_object(baseline_text)?;
    read_committed_counts(&baseline_document)
}

fn parse_baseline_object(baseline_text: &str) -> Result<Value, String> {
    let baseline_document: Value = serde_json::from_str(baseline_text).map_err(|parse_error| {
        format!("[check-duplication] status=failed reason=malformed-baseline error={parse_error}")
    })?;
    if !baseline_document.is_object() {
        return Err(
            "[check-duplication] status=failed reason=malformed-baseline error=expected JSON object"
                .to_owned(),
        );
    }
    Ok(baseline_document)
}

fn read_committed_counts(baseline_document: &Value) -> Result<CommittedBaselineCounts, String> {
    Ok(CommittedBaselineCounts {
        production_repeated_lines: read_required_count_field(baseline_document, PRODUCTION_FIELD)?,
        test_repeated_lines: read_required_count_field(baseline_document, TEST_FIELD)?,
        swift_production_repeated_lines: read_optional_count_field(
            baseline_document,
            SWIFT_PRODUCTION_FIELD,
        )?,
        swift_test_repeated_lines: read_optional_count_field(baseline_document, SWIFT_TEST_FIELD)?,
        typescript_production_repeated_lines: read_optional_count_field(
            baseline_document,
            TYPESCRIPT_PRODUCTION_FIELD,
        )?,
        typescript_test_repeated_lines: read_optional_count_field(
            baseline_document,
            TYPESCRIPT_TEST_FIELD,
        )?,
    })
}

fn read_required_count_field(baseline_document: &Value, field_name: &str) -> Result<usize, String> {
    read_optional_count_field(baseline_document, field_name)?.ok_or_else(|| {
        format!(
            "[check-duplication] status=failed reason=baseline-field-missing-or-not-a-count field={field_name}"
        )
    })
}

fn read_optional_count_field(
    baseline_document: &Value,
    field_name: &str,
) -> Result<Option<usize>, String> {
    let Some(field_value) = baseline_document.get(field_name) else {
        return Ok(None);
    };
    let Some(repeated_line_count) = field_value.as_u64() else {
        return Err(format!(
            "[check-duplication] status=failed reason=baseline-field-missing-or-not-a-count field={field_name}"
        ));
    };
    usize::try_from(repeated_line_count).map(Some).map_err(|conversion_error| {
        format!(
            "[check-duplication] status=failed reason=baseline-count-out-of-range field={field_name} error={conversion_error}"
        )
    })
}

/// The baseline file's text: pretty-printed with a trailing newline, so a
/// lowered count shows in review as a one-line change.
pub(crate) fn render_baseline(repeated_line_counts: RepeatedLineCounts) -> String {
    let baseline_document = json!({
        PRODUCTION_FIELD: repeated_line_counts.production_repeated_lines,
        TEST_FIELD: repeated_line_counts.test_repeated_lines,
        SWIFT_PRODUCTION_FIELD: repeated_line_counts.swift_production_repeated_lines,
        SWIFT_TEST_FIELD: repeated_line_counts.swift_test_repeated_lines,
        TYPESCRIPT_PRODUCTION_FIELD: repeated_line_counts.typescript_production_repeated_lines,
        TYPESCRIPT_TEST_FIELD: repeated_line_counts.typescript_test_repeated_lines,
    });
    let mut baseline_text = match serde_json::to_string_pretty(&baseline_document) {
        Ok(pretty_text) => pretty_text,
        Err(_) => baseline_document.to_string(),
    };
    baseline_text.push('\n');
    baseline_text
}
