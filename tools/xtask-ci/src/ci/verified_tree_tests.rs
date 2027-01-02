use std::path::Path;

use super::{
    is_tree_already_verified, listing_proves_verified_tree, newest_default_branch_run_commit,
};

const TREE: &str = "4b825dc642cb6eb9a060e54bf8d69288fbee4904";

fn listing(name: &str, expired: bool, repository_id: u64, head_repository_id: u64) -> String {
    serde_json::json!({
        "total_count": 1,
        "artifacts": [{
            "name": name,
            "expired": expired,
            "workflow_run": {
                "repository_id": repository_id,
                "head_repository_id": head_repository_id,
            }
        }]
    })
    .to_string()
}

fn name_for_tree() -> String {
    format!("verified-tree-{TREE}")
}

fn default_branch_record(
    created_at: &str,
    commit: &str,
    expired: bool,
    head_repository_id: u64,
) -> serde_json::Value {
    serde_json::json!({
        "name": "default-branch-macos-run",
        "expired": expired,
        "created_at": created_at,
        "workflow_run": {
            "repository_id": 7,
            "head_repository_id": head_repository_id,
            "head_sha": commit,
        }
    })
}

fn listing_of(records: &[serde_json::Value]) -> String {
    serde_json::json!({ "artifacts": records }).to_string()
}

#[test]
fn should_accept_only_live_same_repository_verified_tree_artifacts_for_this_tree() {
    let artifact_name = name_for_tree();
    assert!(listing_proves_verified_tree(
        &listing(&artifact_name, false, 7, 7),
        TREE
    ));

    let without_details = serde_json::json!({
        "artifacts": [{"name": artifact_name, "expired": false}]
    })
    .to_string();
    let without_expiry = serde_json::json!({
        "artifacts": [{
            "name": name_for_tree(),
            "workflow_run": {"repository_id": 7, "head_repository_id": 7}
        }]
    })
    .to_string();

    for rejected_listing in [
        listing(&name_for_tree(), true, 7, 7),
        listing(&name_for_tree(), false, 7, 8),
        listing("verified-tree-0000", false, 7, 7),
        listing(&format!("{}-extra", name_for_tree()), false, 7, 7),
        r#"{"artifacts":[]}"#.to_owned(),
        without_details,
        without_expiry,
        String::new(),
        "not json".to_owned(),
        r#"{"message":"Not Found"}"#.to_owned(),
    ] {
        assert!(!listing_proves_verified_tree(&rejected_listing, TREE));
    }
}

#[test]
fn should_report_tree_unverified_when_repository_or_commit_is_unreadable() {
    let not_a_repository = tempfile::tempdir().expect("a temporary directory");
    assert!(!is_tree_already_verified(
        not_a_repository.path(),
        "0000000000000000000000000000000000000000"
    ));
    assert!(!is_tree_already_verified(
        Path::new("/nonexistent-directory-for-this-test"),
        "HEAD"
    ));
}

#[test]
fn should_select_the_newest_live_same_repository_default_branch_run_commit() {
    let unordered_listing = listing_of(&[
        default_branch_record("2026-11-05T10:00:00Z", "older", false, 7),
        default_branch_record("2026-11-06T10:00:00Z", "newest", false, 7),
        default_branch_record("2026-11-04T10:00:00Z", "oldest", false, 7),
    ]);
    assert_eq!(
        newest_default_branch_run_commit(&unordered_listing).as_deref(),
        Some("newest")
    );

    let filtered_listing = listing_of(&[
        default_branch_record("2026-11-06T10:00:00Z", "expired", true, 7),
        default_branch_record("2026-11-06T11:00:00Z", "forked", false, 8),
        default_branch_record("2026-11-01T10:00:00Z", "live", false, 7),
    ]);
    assert_eq!(
        newest_default_branch_run_commit(&filtered_listing).as_deref(),
        Some("live")
    );

    let without_commit = serde_json::json!({"artifacts": [{
        "name": "default-branch-macos-run",
        "expired": false,
        "created_at": "2026-11-06T10:00:00Z",
        "workflow_run": {"repository_id": 7, "head_repository_id": 7}
    }]})
    .to_string();
    let other_artifact = serde_json::json!({"artifacts": [{
        "name": "verified-tree-abc",
        "expired": false,
        "created_at": "2026-11-06T10:00:00Z",
        "workflow_run": {"repository_id": 7, "head_repository_id": 7, "head_sha": "abc"}
    }]})
    .to_string();

    for empty_or_invalid_listing in [
        listing_of(&[]),
        "not json".to_owned(),
        r#"{"message":"Not Found"}"#.to_owned(),
        without_commit,
        other_artifact,
    ] {
        assert_eq!(
            newest_default_branch_run_commit(&empty_or_invalid_listing),
            None
        );
    }
}
