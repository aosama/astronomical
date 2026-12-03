use super::{ChangeScopeVerdict, CiEvent, classify_change_scope};

const LEDGER_PATH: &str = "registry/release_speed/0.2.140.json";

fn verdict_for(event: CiEvent, changed_paths: &[&str]) -> ChangeScopeVerdict {
    let owned_paths: Vec<String> = changed_paths
        .iter()
        .map(|changed_path| (*changed_path).to_owned())
        .collect();
    classify_change_scope(event, &owned_paths, false, false)
}

#[test]
fn should_check_a_new_ledger_alone_without_the_macos_lanes_on_a_pull_request_and_its_merge() {
    for event in [CiEvent::PullRequest, CiEvent::Push] {
        let verdict = verdict_for(event, &[LEDGER_PATH]);

        assert_eq!(verdict.classification, "release_speed_record_only");
        assert!(verdict.code_changed);
        assert!(verdict.release_speed_check_required);
        assert!(!verdict.macos_verification_required);
        assert!(!verdict.swift_node_required);
    }
}

#[test]
fn should_keep_a_ledger_with_static_content_and_the_reference_set_beside_it_ledger_only() {
    let verdict = verdict_for(
        CiEvent::PullRequest,
        &[
            LEDGER_PATH,
            "registry/release_speed/reference_set.json",
            "docs/release-notes.md",
        ],
    );

    assert_eq!(verdict.classification, "release_speed_record_only");
    assert!(!verdict.macos_verification_required);
}

#[test]
fn should_run_the_macos_lanes_when_a_ledger_comes_with_code() {
    let verdict = verdict_for(
        CiEvent::PullRequest,
        &[LEDGER_PATH, "apps/daemon/src/rest/openai/chat.rs"],
    );

    assert_eq!(verdict.classification, "code_or_build");
    assert!(verdict.macos_verification_required);
    assert!(verdict.release_speed_check_required);
}

#[test]
fn should_open_the_ledger_check_for_its_code_and_its_workflow_but_keep_them_code() {
    for check_input in [
        "xtask/src/release_speed/speed_ledger.rs",
        "xtask/src/measure_speed/reference_set.rs",
        ".github/workflows/ci.yml",
    ] {
        let verdict = verdict_for(CiEvent::PullRequest, &[check_input]);

        assert!(verdict.release_speed_check_required, "{check_input}");
        assert!(verdict.macos_verification_required, "{check_input}");
    }
}

#[test]
fn should_not_open_the_ledger_check_for_other_registry_data_or_ordinary_code() {
    for other_path in [
        "registry/download_catalog.json",
        "registry/release_speedometer/0.2.140.json",
        "crates/families/text/qwen35/src/lib.rs",
        "README.md",
    ] {
        let verdict = verdict_for(CiEvent::PullRequest, &[other_path]);

        assert!(!verdict.release_speed_check_required, "{other_path}");
        assert_ne!(verdict.classification, "release_speed_record_only");
    }
}

/// What a release's speed record really touches when the website's figures
/// move: the ledger, the release notes, the share image and its source page.
#[test]
fn should_skip_the_macos_lanes_for_a_ledger_with_the_website_figures_and_share_image() {
    for event in [CiEvent::PullRequest, CiEvent::Push] {
        let verdict = verdict_for(
            event,
            &[
                LEDGER_PATH,
                "scripts/release/social-memory-ladder.html",
                "site/assets/social-memory-ladder.png",
                "site/index.html",
                "scripts/release/README.md",
            ],
        );

        assert_eq!(verdict.classification, "release_speed_record_only");
        assert!(!verdict.macos_verification_required);
    }
}

#[test]
fn should_keep_other_release_scripts_code() {
    let verdict = verdict_for(
        CiEvent::PullRequest,
        &[LEDGER_PATH, "scripts/release/render-dmg-background.swift"],
    );

    assert!(verdict.macos_verification_required);
}
