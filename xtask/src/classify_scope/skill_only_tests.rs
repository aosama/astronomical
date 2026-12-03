use super::{ChangeScopeVerdict, CiEvent, classify_change_scope};

const SKILL_PAGE_PATH: &str = "skill/astronomical/references/models-and-memory.md";
const SKILL_RELEASE_PATH: &str = "skill/release.json";
const PUBLISHED_SKILL_PAGE_PATH: &str = "site/skill/astronomical/references/models-and-memory.md";

fn verdict_for(event: CiEvent, changed_paths: &[&str]) -> ChangeScopeVerdict {
    let mut owned_paths = Vec::new();
    for changed_path in changed_paths {
        owned_paths.push((*changed_path).to_owned());
    }
    classify_change_scope(event, &owned_paths, false, false)
}

#[test]
fn should_prove_a_skill_update_on_linux_alone_on_a_pull_request_and_its_merge() {
    for event in [CiEvent::PullRequest, CiEvent::Push] {
        let verdict = verdict_for(
            event,
            &[
                SKILL_PAGE_PATH,
                SKILL_RELEASE_PATH,
                PUBLISHED_SKILL_PAGE_PATH,
                "site/skill/manifest.json",
            ],
        );

        assert_eq!(verdict.classification, "skill_only");
        assert!(verdict.code_changed);
        assert!(!verdict.macos_verification_required);
        assert!(!verdict.swift_node_required);
    }
}

#[test]
fn should_classify_the_release_record_alone_as_skill_only() {
    let verdict = verdict_for(CiEvent::PullRequest, &[SKILL_RELEASE_PATH]);

    assert_eq!(verdict.classification, "skill_only");
    assert!(!verdict.macos_verification_required);
}

#[test]
fn should_keep_a_skill_page_edit_without_the_release_record_static() {
    let verdict = verdict_for(
        CiEvent::PullRequest,
        &[SKILL_PAGE_PATH, PUBLISHED_SKILL_PAGE_PATH],
    );

    assert_eq!(verdict.classification, "static_only");
    assert!(!verdict.macos_verification_required);
}

#[test]
fn should_run_the_macos_lanes_when_a_skill_update_comes_with_code() {
    for code_path in [
        "apps/daemon/src/astronomical_skill.rs",
        "apps/astronomical-cli/src/arguments/help_text.txt",
    ] {
        let verdict = verdict_for(CiEvent::PullRequest, &[SKILL_RELEASE_PATH, code_path]);

        assert_eq!(verdict.classification, "code_or_build", "{code_path}");
        assert!(verdict.macos_verification_required, "{code_path}");
    }
}

#[test]
fn should_not_take_a_folder_that_only_starts_with_the_name_for_the_skill() {
    let verdict = verdict_for(CiEvent::PullRequest, &["skills/release.json"]);

    assert_ne!(verdict.classification, "skill_only");
    assert!(verdict.macos_verification_required);
}
