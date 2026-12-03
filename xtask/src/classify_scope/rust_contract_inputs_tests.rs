use super::classifier_test_support::verdict_for;
use super::{CiEvent, fail_safe_verdict};

#[test]
fn should_compile_nothing_on_the_contracts_lane_for_content_documentation_and_the_skill() {
    for event in [CiEvent::PullRequest, CiEvent::Push] {
        let verdict = verdict_for(
            event,
            &[
                "README.md",
                "docs/glossary.md",
                "site/index.html",
                "site/skill/manifest.json",
                "skill/release.json",
                "skill/astronomical/SKILL.md",
                ".gitignore",
            ],
        );

        assert!(!verdict.rust_contracts_required);
    }
}

#[test]
fn should_run_the_contract_tests_for_anything_under_github_even_documentation() {
    for github_path in [
        ".github/workflows/ci.yml",
        ".github/workflows/pages.yml",
        ".github/actions/provision-xtask/action.yml",
        ".github/assets/download-for-mac.svg",
        ".github/pull_request_template.md",
    ] {
        let verdict = verdict_for(CiEvent::PullRequest, &["README.md", github_path]);

        assert!(verdict.rust_contracts_required, "{github_path}");
    }
}

#[test]
fn should_run_the_contract_tests_for_rust_xtask_and_cargo_settings() {
    for code_path in [
        "xtask/src/main.rs",
        "apps/daemon/src/lib.rs",
        ".cargo/config.toml",
        ".config/nextest.toml",
        "Cargo.lock",
        "rust-toolchain.toml",
        "third-party/tool-pins/Cargo.toml",
        "registry/release_speed/0.2.144.json",
    ] {
        let verdict = verdict_for(CiEvent::PullRequest, &[code_path]);

        assert!(verdict.rust_contracts_required, "{code_path}");
    }
}

#[test]
fn should_run_the_contract_tests_when_the_range_is_unknown_or_the_run_is_manual() {
    assert!(fail_safe_verdict().rust_contracts_required);
    assert!(verdict_for(CiEvent::WorkflowDispatch, &[]).rust_contracts_required);
}

#[test]
fn should_compile_nothing_for_an_empty_change() {
    assert!(!verdict_for(CiEvent::PullRequest, &[]).rust_contracts_required);
}
