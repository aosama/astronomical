use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use super::acceptance_feature_lint::{
    AcceptanceLintMode, AcceptanceStagedDecision, acceptance_feature_lint_command, parse_mode,
    run_where_buildable, should_lint_staged_acceptance,
};
use crate::rust_test_selection::workspace_graph_tests::fictional_graph;

fn command_arguments(repository_root: &Path) -> Vec<String> {
    let lint_command = acceptance_feature_lint_command(repository_root);
    let mut command_arguments = Vec::new();
    for command_argument in lint_command.get_args() {
        command_arguments.push(command_argument.to_string_lossy().into_owned());
    }
    command_arguments
}

#[test]
fn should_lint_the_acceptance_tests_with_every_feature_on() {
    let lint_command = acceptance_feature_lint_command(Path::new("/repository"));

    assert_eq!(lint_command.get_program(), "cargo");
    assert_eq!(
        command_arguments(Path::new("/repository")),
        [
            "clippy",
            "--package",
            "astronomical-acceptance",
            "--tests",
            "--all-features"
        ]
    );
}

/// Naming features one by one would leave a feature added later unchecked,
/// which is the gap this command exists to close.
#[test]
fn should_not_name_individual_features() {
    let lint_arguments = command_arguments(Path::new("/repository"));

    assert!(
        !lint_arguments
            .iter()
            .any(|argument| argument == "--features")
    );
    assert!(
        !lint_arguments
            .iter()
            .any(|argument| argument == "--workspace")
    );
}

/// The hook may run from any directory of a checkout whose path holds
/// spaces; cargo must still resolve the workspace it was asked about.
#[test]
fn should_run_in_the_repository_root_even_when_its_path_holds_spaces() {
    let spaced_repository_root = Path::new("/Volumes/Work Disk/astronomical checkout");

    let lint_command = acceptance_feature_lint_command(spaced_repository_root);

    assert_eq!(lint_command.get_current_dir(), Some(spaced_repository_root));
}

#[test]
fn should_parse_unconditional_and_staged_modes_and_refuse_unknown_arguments() {
    assert_eq!(parse_mode(&[]), Ok(AcceptanceLintMode::Unconditional));
    assert_eq!(
        parse_mode(&["--staged".to_owned()]),
        Ok(AcceptanceLintMode::Staged)
    );
    let refusal = run_where_buildable(
        Path::new("/nonexistent/repository"),
        &["--features".to_owned(), "direct-mlx".to_owned()],
    );
    assert_eq!(
        refusal,
        Err("usage: cargo xtask lint-acceptance-features [--staged]".to_owned())
    );
}

#[test]
fn should_skip_staged_acceptance_lint_for_packages_outside_dependency_closure() {
    let decision = should_lint_staged_acceptance(
        &[
            "tools/tool/src/main.rs".to_owned(),
            "verification/e2e/tests/e2e.rs".to_owned(),
        ],
        &fictional_graph(),
        &BTreeMap::new(),
        "daemon",
    );

    assert_eq!(
        decision,
        AcceptanceStagedDecision::Skip {
            reason: "staged-changes-outside-acceptance-closure",
        }
    );
    assert_eq!(
        should_lint_staged_acceptance(&[], &fictional_graph(), &BTreeMap::new(), "daemon"),
        AcceptanceStagedDecision::Skip {
            reason: "staged-changes-outside-acceptance-closure",
        }
    );
}

#[test]
fn should_run_staged_acceptance_lint_for_transitive_dependencies_readers_and_global_inputs() {
    for staged_path in [
        "crates/core/src/lib.rs",
        "apps/daemon/src/main.rs",
        "Cargo.lock",
        "tools/tool/Cargo.toml",
        "clippy.toml",
        "scripts/unowned.rs",
    ] {
        let decision = should_lint_staged_acceptance(
            &[staged_path.to_owned()],
            &fictional_graph(),
            &BTreeMap::new(),
            "e2e",
        );
        assert!(
            matches!(decision, AcceptanceStagedDecision::Run { .. }),
            "expected Run for {staged_path}, got {decision:?}"
        );
    }

    let mut external_readers: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    external_readers.insert(
        "fixtures/prompt.txt".to_owned(),
        BTreeSet::from(["core".to_owned()]),
    );
    let reader_decision = should_lint_staged_acceptance(
        &["fixtures/prompt.txt".to_owned()],
        &fictional_graph(),
        &external_readers,
        "e2e",
    );
    assert!(matches!(
        reader_decision,
        AcceptanceStagedDecision::Run { .. }
    ));

    let missing_target_decision = should_lint_staged_acceptance(
        &["tools/tool/src/main.rs".to_owned()],
        &fictional_graph(),
        &BTreeMap::new(),
        "nonexistent-package",
    );
    assert!(matches!(
        missing_target_decision,
        AcceptanceStagedDecision::Run { .. }
    ));
}
