//! Appends the classifier verdict and macOS Rust test-lane selection outputs
//! to `GITHUB_OUTPUT` and writes structured summary lines to stderr.

use std::io::Write;
use std::path::Path;

use crate::rust_test_selection::{
    RustTestSelection, rust_lane_requirements_for, selection_output_value,
};

use super::ChangeScopeVerdict;

pub(super) fn publish_verdict(
    github_output_path: &str,
    event_name: &str,
    verdict: &ChangeScopeVerdict,
    started_at: std::time::Instant,
) {
    let mut github_output = std::fs::OpenOptions::new()
        .append(true)
        .open(github_output_path)
        .expect("GITHUB_OUTPUT should be appendable");
    writeln!(github_output, "code_changed={}", verdict.code_changed).unwrap();
    writeln!(
        github_output,
        "native_inputs_changed={}",
        verdict.native_inputs_changed
    )
    .unwrap();
    writeln!(
        github_output,
        "macos_verification_required={}",
        verdict.macos_verification_required
    )
    .unwrap();
    writeln!(
        github_output,
        "swift_node_required={}",
        verdict.swift_node_required
    )
    .unwrap();
    writeln!(
        github_output,
        "notices_inputs_changed={}",
        verdict.notices_inputs_changed
    )
    .unwrap();
    writeln!(
        github_output,
        "catalog_check_required={}",
        verdict.catalog_check_required
    )
    .unwrap();
    writeln!(
        github_output,
        "opencode_plugin_check_required={}",
        verdict.opencode_plugin_check_required
    )
    .unwrap();
    writeln!(
        github_output,
        "release_speed_check_required={}",
        verdict.release_speed_check_required
    )
    .unwrap();
    eprintln!(
        "[ci-change-scope] release_speed_check_required={}",
        verdict.release_speed_check_required
    );
    writeln!(
        github_output,
        "rust_contracts_required={}",
        verdict.rust_contracts_required
    )
    .unwrap();
    eprintln!(
        "[ci-change-scope] rust_contracts_required={}",
        verdict.rust_contracts_required
    );
    eprintln!(
        "[ci-change-scope] status=complete event={event_name} classification={} changed_files={} code_changed={} native_inputs_changed={} macos_verification_required={} notices_inputs_changed={} catalog_check_required={} opencode_plugin_check_required={} elapsed_seconds={}",
        verdict.classification,
        verdict.changed_file_count,
        verdict.code_changed,
        verdict.native_inputs_changed,
        verdict.macos_verification_required,
        verdict.notices_inputs_changed,
        verdict.catalog_check_required,
        verdict.opencode_plugin_check_required,
        started_at.elapsed().as_secs()
    );
}

/// Publishes the selection and the macOS Rust lanes it needs. A pull request
/// that ran only some packages is never recorded as a verified tree (see
/// `record-verified-work`), so its merge runs every lane on the default branch.
pub(super) fn publish_rust_test_selection(
    repository_root: &Path,
    github_output_path: &str,
    verdict: &ChangeScopeVerdict,
    rust_test_selection: &RustTestSelection,
) {
    let lane_requirements = rust_lane_requirements_for(
        repository_root,
        verdict.macos_verification_required,
        rust_test_selection,
    );
    let selection_value = selection_output_value(rust_test_selection);
    let mut github_output = std::fs::OpenOptions::new()
        .append(true)
        .open(github_output_path)
        .expect("GITHUB_OUTPUT should be appendable");
    writeln!(github_output, "rust_test_selection={selection_value}").unwrap();
    writeln!(
        github_output,
        "rust_core_required={}",
        lane_requirements.rust_core
    )
    .unwrap();
    writeln!(
        github_output,
        "integration_contracts_required={}",
        lane_requirements.integration_contracts
    )
    .unwrap();
    writeln!(
        github_output,
        "rest_contracts_required={}",
        lane_requirements.rest_contracts
    )
    .unwrap();
    writeln!(
        github_output,
        "e2e_journeys_required={}",
        lane_requirements.e2e_journeys
    )
    .unwrap();
    writeln!(
        github_output,
        "unit_slice_2_required={}",
        lane_requirements.unit_slice_2
    )
    .unwrap();
    let selection_reason = match rust_test_selection {
        RustTestSelection::All { reason } => reason.as_str(),
        RustTestSelection::Packages(_) => "affected packages",
    };
    eprintln!(
        "[ci-change-scope] rust_test_selection={selection_value} reason=\"{selection_reason}\" rust_core_required={} integration_contracts_required={} rest_contracts_required={} e2e_journeys_required={} unit_slice_2_required={}",
        lane_requirements.rust_core,
        lane_requirements.integration_contracts,
        lane_requirements.rest_contracts,
        lane_requirements.e2e_journeys,
        lane_requirements.unit_slice_2
    );
}
