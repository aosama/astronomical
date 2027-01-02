use super::verified_tree_reuse::{
    VerifiedTreeReuse, publish_verified_tree_reuse, verdict_after_reuse, verified_tree_reuse,
};
use super::{CiEvent, classify_change_scope};

fn full_run_verdict() -> super::ChangeScopeVerdict {
    classify_change_scope(
        CiEvent::Push,
        &["crates/engine/src/lib.rs".to_owned()],
        false,
        false,
    )
}

#[test]
fn should_reuse_nothing_when_the_tree_is_not_proven_whatever_there_is_to_publish() {
    assert_eq!(verified_tree_reuse(false, true), VerifiedTreeReuse::Nothing);
    assert_eq!(
        verified_tree_reuse(false, false),
        VerifiedTreeReuse::Nothing
    );
}

#[test]
fn should_keep_the_build_and_leave_out_the_test_runs_when_a_proven_tree_must_publish() {
    assert_eq!(verified_tree_reuse(true, true), VerifiedTreeReuse::TestRuns);
}

#[test]
fn should_leave_out_every_macos_lane_when_a_proven_tree_has_nothing_to_publish() {
    assert_eq!(
        verified_tree_reuse(true, false),
        VerifiedTreeReuse::MacosLanes
    );
}

#[test]
fn should_keep_the_macos_lanes_and_name_the_run_when_it_only_publishes() {
    let verdict = verdict_after_reuse(full_run_verdict(), VerifiedTreeReuse::TestRuns);
    assert!(verdict.macos_verification_required);
    assert_eq!(verdict.classification, "verified_tree_publishing_only");
}

#[test]
fn should_leave_the_verdict_alone_when_nothing_is_reused() {
    assert_eq!(
        verdict_after_reuse(full_run_verdict(), VerifiedTreeReuse::Nothing),
        full_run_verdict()
    );
}

#[test]
fn should_close_the_macos_lanes_when_they_are_all_reused() {
    let verdict = verdict_after_reuse(full_run_verdict(), VerifiedTreeReuse::MacosLanes);
    assert!(!verdict.macos_verification_required);
    assert_eq!(verdict.classification, "already_verified_tree");
}

fn published_output_for(tree_reuse: VerifiedTreeReuse) -> String {
    let output_folder = tempfile::tempdir().expect("a temporary directory");
    let output_path = output_folder.path().join("github-output");
    std::fs::write(&output_path, "").expect("the output file writes");
    publish_verified_tree_reuse(output_path.to_str().expect("a text path"), tree_reuse);
    std::fs::read_to_string(&output_path).expect("the output file reads")
}

#[test]
fn should_require_the_test_runs_in_every_case_but_a_publishing_only_run() {
    assert_eq!(
        published_output_for(VerifiedTreeReuse::TestRuns),
        "rust_test_runs_required=false\n"
    );
    assert_eq!(
        published_output_for(VerifiedTreeReuse::Nothing),
        "rust_test_runs_required=true\n"
    );
    assert_eq!(
        published_output_for(VerifiedTreeReuse::MacosLanes),
        "rust_test_runs_required=true\n"
    );
}
