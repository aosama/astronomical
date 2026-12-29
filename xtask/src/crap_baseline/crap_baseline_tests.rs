use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;

use serde_json::json;

use crate::crap_baseline::admissions::parse_admissions;
use crate::crap_baseline::verdict::{
    MAXIMUM_FREE_GROWTH_CYCLOMATIC_COMPLEXITY, MAXIMUM_NEW_FUNCTION_CYCLOMATIC_COMPLEXITY,
    judge_delta_report,
};
use crate::crap_baseline::{
    BASELINE_RELATIVE_PATH, CrapBaselineInvocation, CrapReportSource, run_with_source,
};

const LOOKUP_TABLE_FILE: &str = "crates/contracts/ipc-protocol/src/worker_event_diagnostics.rs";
const LOOKUP_TABLE_FUNCTION: &str = "WorkerEvent::diagnostic_event_name";
const COMMITTED_BASELINE_TEXT: &str = "{\"committed\": true}\n";

fn lookup_table_label() -> String {
    format!("{LOOKUP_TABLE_FILE}:{LOOKUP_TABLE_FUNCTION}")
}

/// One delta entry shaped like cargo-crap 0.9's `delta-v2` report. A grown
/// entry's baseline score is one complexity step lower, as cargo-crap
/// reports it; a new entry has none.
fn delta_entry(file: &str, function: &str, status: &str, cyclomatic: f64) -> serde_json::Value {
    let crap_score = cyclomatic * cyclomatic + cyclomatic;
    let baseline_crap = match status {
        "new" => serde_json::Value::Null,
        "regressed" => json!((cyclomatic - 1.0) * (cyclomatic - 1.0) + cyclomatic - 1.0),
        _ => json!(crap_score),
    };
    json!({
        "file": file,
        "function": function,
        "line": 1,
        "cyclomatic": cyclomatic,
        "coverage": null,
        "crap": crap_score,
        "crate": "astronomical-example",
        "baseline_crap": baseline_crap,
        "status": status,
    })
}

fn delta_report(entries: Vec<serde_json::Value>, removed_count: usize) -> String {
    let mut removed_entries = Vec::with_capacity(removed_count);
    for removed_index in 0..removed_count {
        removed_entries.push(json!({
            "function": format!("removed_{removed_index}"),
            "file": "src/gone.rs",
            "baseline_crap": 2.0,
        }));
    }
    json!({
        "$schema": "https://raw.githubusercontent.com/minikin/cargo-crap/main/schemas/delta-v2.json",
        "version": "0.9.0",
        "entries": entries,
        "removed": removed_entries,
    })
    .to_string()
}

fn fresh_baseline_report() -> String {
    json!({
        "$schema": "https://raw.githubusercontent.com/minikin/cargo-crap/main/schemas/report-v1.json",
        "version": "0.9.0",
        "entries": [delta_entry("src/parse.rs", "parse_command", "unchanged", 5.0)],
    })
    .to_string()
}

fn admissions_document(admitted_labels: &[&str]) -> String {
    let admitted_entries: Vec<serde_json::Value> = admitted_labels
        .iter()
        .map(|admitted_label| json!({"function": admitted_label, "reason": "a lookup table"}))
        .collect();
    json!({"admitted_functions": admitted_entries}).to_string()
}

fn no_admissions() -> BTreeSet<String> {
    BTreeSet::new()
}

/// Canned scans; counts the fresh-baseline scans so a test can prove a check
/// never pays for one, and records which ref the delta was judged against.
struct CannedReportSource {
    delta_report_text: String,
    fresh_baseline_outcome: Result<String, String>,
    fresh_baseline_scan_count: Cell<usize>,
    judged_baseline_ref: RefCell<Option<String>>,
}

impl CannedReportSource {
    fn new(delta_report_text: String, fresh_baseline_text: String) -> Self {
        Self::with_fresh_outcome(delta_report_text, Ok(fresh_baseline_text))
    }

    fn with_fresh_outcome(
        delta_report_text: String,
        fresh_baseline_outcome: Result<String, String>,
    ) -> Self {
        Self {
            delta_report_text,
            fresh_baseline_outcome,
            fresh_baseline_scan_count: Cell::new(0),
            judged_baseline_ref: RefCell::new(None),
        }
    }
}

impl CrapReportSource for CannedReportSource {
    fn delta_against_committed_baseline(&self, baseline_ref: &str) -> Result<String, String> {
        *self.judged_baseline_ref.borrow_mut() = Some(baseline_ref.to_owned());
        Ok(self.delta_report_text.clone())
    }

    fn fresh_baseline_report(&self) -> Result<String, String> {
        self.fresh_baseline_scan_count
            .set(self.fresh_baseline_scan_count.get() + 1);
        self.fresh_baseline_outcome.clone()
    }
}

fn repository_with_committed_baseline() -> tempfile::TempDir {
    let repository_root = tempfile::tempdir().expect("a temporary repository");
    std::fs::write(
        repository_root.path().join(BASELINE_RELATIVE_PATH),
        COMMITTED_BASELINE_TEXT,
    )
    .expect("the baseline writes");
    repository_root
}

fn baseline_text(repository_root: &tempfile::TempDir) -> String {
    std::fs::read_to_string(repository_root.path().join(BASELINE_RELATIVE_PATH))
        .expect("the baseline reads")
}

fn write_invocation() -> CrapBaselineInvocation {
    CrapBaselineInvocation {
        should_write_baseline: true,
        ..CrapBaselineInvocation::default()
    }
}

/// Runs a write against a repository holding the committed baseline and
/// returns the outcome with the baseline text afterwards.
fn write_with(report_source: &CannedReportSource) -> (Result<(), String>, String) {
    let repository_root = repository_with_committed_baseline();
    let write_outcome = run_with_source(
        repository_root.path(),
        &write_invocation(),
        &admissions_document(&[]),
        report_source,
    );
    (write_outcome, baseline_text(&repository_root))
}

#[test]
fn should_enforce_baseline_growth_and_free_growth_thresholds() {
    let passing_report = delta_report(
        vec![
            delta_entry("src/parse.rs", "parse_command", "improved", 12.0),
            delta_entry("src/parse.rs", "flag_value", "unchanged", 5.0),
            delta_entry("src/shared/engine.rs", "advance", "moved", 40.0),
            delta_entry("src/parse.rs", "tiny_regressed", "regressed", 2.0),
            delta_entry(
                "src/parse.rs",
                "parse_at_limit",
                "regressed",
                MAXIMUM_FREE_GROWTH_CYCLOMATIC_COMPLEXITY,
            ),
        ],
        3,
    );
    let passing_verdict =
        judge_delta_report(&passing_report, &no_admissions()).expect("the report parses");
    assert!(passing_verdict.passes());
    assert_eq!(passing_verdict.new_function_count, 0);
    assert_eq!(
        passing_verdict.removed_functions[0],
        "src/gone.rs:removed_0 baseline_crap=2"
    );

    let over_limit_report = delta_report(
        vec![
            delta_entry(
                "src/parse.rs",
                "parse_fractional",
                "regressed",
                MAXIMUM_FREE_GROWTH_CYCLOMATIC_COMPLEXITY + 0.5,
            ),
            delta_entry(
                "src/parse.rs",
                "parse_past_limit",
                "regressed",
                MAXIMUM_FREE_GROWTH_CYCLOMATIC_COMPLEXITY + 1.0,
            ),
            delta_entry("src/parse.rs", "parse_command", "regressed", 19.0),
        ],
        0,
    );
    let over_limit_verdict =
        judge_delta_report(&over_limit_report, &no_admissions()).expect("the report parses");
    assert!(!over_limit_verdict.passes());
    assert_eq!(over_limit_verdict.grown_functions.len(), 3);
    assert_eq!(
        over_limit_verdict.grown_functions[1],
        "src/parse.rs:parse_past_limit baseline_crap=72 crap=90 cyclomatic=9"
    );
    assert_eq!(
        over_limit_verdict.grown_functions[2],
        "src/parse.rs:parse_command baseline_crap=342 crap=380 cyclomatic=19"
    );
}

#[test]
fn should_cap_new_functions_unless_explicitly_admitted() {
    let within_cap_report = delta_report(
        vec![
            delta_entry("src/route.rs", "route_small", "new", 3.0),
            delta_entry(
                "src/route.rs",
                "route_at_limit",
                "new",
                MAXIMUM_NEW_FUNCTION_CYCLOMATIC_COMPLEXITY,
            ),
        ],
        0,
    );
    let within_cap_verdict =
        judge_delta_report(&within_cap_report, &no_admissions()).expect("the report parses");
    assert!(within_cap_verdict.passes());
    assert_eq!(within_cap_verdict.new_function_count, 2);

    let over_cap_report = delta_report(
        vec![
            delta_entry(
                "src/route.rs",
                "route_fractional",
                "new",
                MAXIMUM_NEW_FUNCTION_CYCLOMATIC_COMPLEXITY + 0.5,
            ),
            delta_entry(
                "src/route.rs",
                "route_request",
                "new",
                MAXIMUM_NEW_FUNCTION_CYCLOMATIC_COMPLEXITY + 1.0,
            ),
        ],
        0,
    );
    let over_cap_verdict =
        judge_delta_report(&over_cap_report, &no_admissions()).expect("the report parses");
    assert!(!over_cap_verdict.passes());
    assert_eq!(over_cap_verdict.over_cap_new_functions.len(), 2);
    assert_eq!(
        over_cap_verdict.over_cap_new_functions[1],
        "src/route.rs:route_request cyclomatic=16"
    );

    let admissions = BTreeSet::from([lookup_table_label()]);
    for admitted_status in ["new", "unchanged"] {
        let admitted_report = delta_report(
            vec![delta_entry(
                LOOKUP_TABLE_FILE,
                LOOKUP_TABLE_FUNCTION,
                admitted_status,
                33.0,
            )],
            0,
        );
        assert!(
            judge_delta_report(&admitted_report, &admissions)
                .expect("the report parses")
                .passes()
        );
    }
}

#[test]
fn should_reject_regressed_stale_and_ambiguous_admissions() {
    let admissions = BTreeSet::from([lookup_table_label()]);
    let regressed_admitted = delta_report(
        vec![delta_entry(
            LOOKUP_TABLE_FILE,
            LOOKUP_TABLE_FUNCTION,
            "regressed",
            34.0,
        )],
        0,
    );
    assert_eq!(
        judge_delta_report(&regressed_admitted, &admissions)
            .expect("the report parses")
            .grown_functions
            .len(),
        1
    );

    let unrelated_report = delta_report(
        vec![delta_entry("src/route.rs", "route_small", "new", 3.0)],
        0,
    );
    let stale_verdict =
        judge_delta_report(&unrelated_report, &admissions).expect("the report parses");
    assert_eq!(stale_verdict.stale_admissions, vec![lookup_table_label()]);

    for duplicate_statuses in [("new", "new"), ("unchanged", "new")] {
        let ambiguous_report = delta_report(
            vec![
                delta_entry(
                    LOOKUP_TABLE_FILE,
                    LOOKUP_TABLE_FUNCTION,
                    duplicate_statuses.0,
                    33.0,
                ),
                delta_entry(
                    LOOKUP_TABLE_FILE,
                    LOOKUP_TABLE_FUNCTION,
                    duplicate_statuses.1,
                    20.0,
                ),
            ],
            0,
        );
        let ambiguous_verdict =
            judge_delta_report(&ambiguous_report, &admissions).expect("the report parses");
        assert_eq!(
            ambiguous_verdict.ambiguous_admissions,
            vec![lookup_table_label()]
        );
    }
}

#[test]
fn should_fail_closed_on_malformed_delta_reports_and_invalid_admissions_files() {
    let unknown_status = delta_report(vec![delta_entry("src/a.rs", "a", "renamed", 1.0)], 0);
    let grown_without_baseline_score = json!({
        "entries": [{"file": "src/a.rs", "function": "a", "status": "regressed", "cyclomatic": 3.0, "crap": 12.0}],
        "removed": [],
    })
    .to_string();
    let removed_without_score = json!({
        "entries": [],
        "removed": [{"file": "src/gone.rs", "function": "gone"}],
    })
    .to_string();
    for malformed_report in [
        "not json",
        r#"{"entries": []}"#,
        unknown_status.as_str(),
        grown_without_baseline_score.as_str(),
        removed_without_score.as_str(),
    ] {
        assert!(judge_delta_report(malformed_report, &no_admissions()).is_err());
    }

    let admitted_label = lookup_table_label();
    assert_eq!(
        parse_admissions(&admissions_document(&[&admitted_label])).expect("admissions parse"),
        BTreeSet::from([admitted_label.clone()])
    );
    assert!(
        parse_admissions(r#"{"admitted_functions": []}"#)
            .expect("an empty list parses")
            .is_empty()
    );

    let without_reason =
        json!({"admitted_functions": [{"function": admitted_label, "reason": " "}]}).to_string();
    let without_file =
        json!({"admitted_functions": [{"function": "route", "reason": "table"}]}).to_string();
    let duplicate_labels = admissions_document(&[&admitted_label, &admitted_label]);
    for invalid_admissions_text in [
        without_reason.as_str(),
        without_file.as_str(),
        duplicate_labels.as_str(),
        "[]",
    ] {
        assert!(parse_admissions(invalid_admissions_text).is_err());
    }
}

#[test]
fn should_parse_cli_flags_and_reject_unknown_or_incomplete_arguments() {
    let default_invocation =
        CrapBaselineInvocation::parse(&[]).expect("no arguments parses as a HEAD check");
    assert_eq!(default_invocation, CrapBaselineInvocation::default());
    assert_eq!(default_invocation.baseline_ref, "HEAD");
    assert!(!default_invocation.should_write_baseline);

    let write_parsed =
        CrapBaselineInvocation::parse(&["--write".to_owned()]).expect("--write parses");
    assert!(write_parsed.should_write_baseline);

    let against_main =
        CrapBaselineInvocation::parse(&["--against".to_owned(), "origin/main".to_owned()])
            .expect("--against parses");
    assert_eq!(against_main.baseline_ref, "origin/main");
    assert!(!against_main.should_write_baseline);

    for invalid_cli_arguments in [
        vec!["--admit".to_owned()],
        vec!["--against".to_owned()],
        vec!["--against".to_owned(), "--write".to_owned()],
    ] {
        assert!(CrapBaselineInvocation::parse(&invalid_cli_arguments).is_err());
    }
}

#[test]
fn should_check_against_the_selected_ref_without_running_a_fresh_scan_or_writing() {
    let repository_root = repository_with_committed_baseline();
    let against_main =
        CrapBaselineInvocation::parse(&["--against".to_owned(), "origin/main".to_owned()])
            .expect("--against parses");
    let clean_report_source =
        CannedReportSource::new(delta_report(Vec::new(), 0), fresh_baseline_report());

    run_with_source(
        repository_root.path(),
        &against_main,
        &admissions_document(&[]),
        &clean_report_source,
    )
    .expect("an empty report passes");
    assert_eq!(
        clean_report_source.judged_baseline_ref.borrow().as_deref(),
        Some("origin/main")
    );
    assert_eq!(clean_report_source.fresh_baseline_scan_count.get(), 0);
    assert_eq!(baseline_text(&repository_root), COMMITTED_BASELINE_TEXT);

    let grown_report_source = CannedReportSource::new(
        delta_report(
            vec![delta_entry(
                "src/parse.rs",
                "parse_command",
                "regressed",
                19.0,
            )],
            0,
        ),
        fresh_baseline_report(),
    );
    let check_outcome = run_with_source(
        repository_root.path(),
        &CrapBaselineInvocation::default(),
        &admissions_document(&[]),
        &grown_report_source,
    );
    assert!(check_outcome.is_err_and(|failure_line| failure_line.contains("grown=1")));
    assert_eq!(grown_report_source.fresh_baseline_scan_count.get(), 0);
}

#[test]
fn should_write_the_fresh_baseline_only_when_both_delta_check_and_report_validation_pass() {
    let repository_root = repository_with_committed_baseline();
    let valid_source = CannedReportSource::new(
        delta_report(
            vec![delta_entry(
                LOOKUP_TABLE_FILE,
                LOOKUP_TABLE_FUNCTION,
                "new",
                33.0,
            )],
            1,
        ),
        fresh_baseline_report(),
    );
    run_with_source(
        repository_root.path(),
        &write_invocation(),
        &admissions_document(&[&lookup_table_label()]),
        &valid_source,
    )
    .expect("an admitted function passes and writes");
    assert_eq!(baseline_text(&repository_root), fresh_baseline_report());

    let empty_delta = delta_report(Vec::new(), 0);
    let grown_delta = delta_report(
        vec![delta_entry(
            "src/parse.rs",
            "parse_command",
            "regressed",
            19.0,
        )],
        0,
    );
    let wrong_schema =
        json!({"$schema": "https://example.invalid/schemas/delta-v2.json", "entries": []})
            .to_string();
    let missing_entries = json!({
        "$schema": "https://raw.githubusercontent.com/minikin/cargo-crap/main/schemas/report-v1.json"
    })
    .to_string();

    for rejected_source in [
        CannedReportSource::new(grown_delta, fresh_baseline_report()),
        CannedReportSource::with_fresh_outcome(
            empty_delta.clone(),
            Err("cargo-crap exited".to_owned()),
        ),
        CannedReportSource::new(empty_delta.clone(), empty_delta.clone()),
        CannedReportSource::new(empty_delta.clone(), wrong_schema),
        CannedReportSource::new(empty_delta, missing_entries),
    ] {
        let (write_outcome, baseline_after) = write_with(&rejected_source);
        assert!(write_outcome.is_err());
        assert_eq!(baseline_after, COMMITTED_BASELINE_TEXT);
    }
}
