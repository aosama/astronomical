//! Publisher decisions, tested as pure functions over manifests, appcast
//! text, and `gh` JSON. These cover the retired shell suite's journeys:
//! resuming an interrupted draft, repairing a mismatched upload, refusing a
//! prerelease, matching the remote tag, and never touching GitHub while
//! preparing.

use std::path::{Path, PathBuf};

use super::command::{ReleaseCommand, parse_release_command};
use super::github_publication::{
    DraftAssetAction, TagObject, draft_asset_action, next_tag_object, release_state_problems,
    uploaded_asset_problems,
};
use super::publication_entry::resolve_credential_map;
use super::release_identity::{
    ReleaseIdentity, check_output_directory, parse_release_version, repository_slug,
};
use super::release_manifest::{ArtifactRecord, ReleaseManifest, record_artifact, verify_artifact};
use super::release_preparation::{
    appcast_problems, notary_profile_access_problem, release_download_prefix,
};

fn arguments(argument_words: &[&str]) -> Vec<String> {
    argument_words
        .iter()
        .map(|argument_word| (*argument_word).to_owned())
        .collect()
}

fn release_identity() -> ReleaseIdentity {
    ReleaseIdentity {
        release_tag: "v0.2.88".to_owned(),
        release_version: "0.2.88".to_owned(),
        release_commit: "0123456789abcdef".to_owned(),
        repository_slug: "example-owner/astronomical".to_owned(),
        update_feed_url: "https://example-owner.github.io/astronomical/appcast.xml".to_owned(),
        output_directory: PathBuf::from("/target/releases/v0.2.88"),
    }
}

fn artifact(artifact_name: &str, sha256: &str, size_bytes: u64) -> ArtifactRecord {
    ArtifactRecord {
        artifact_name: artifact_name.to_owned(),
        sha256: sha256.to_owned(),
        size_bytes,
    }
}

fn release_manifest() -> ReleaseManifest {
    ReleaseManifest {
        release_tag: "v0.2.88".to_owned(),
        release_commit: "0123456789abcdef".to_owned(),
        release_version: "0.2.88".to_owned(),
        disk_image: artifact("Astronomical-0.2.88-macOS-arm64.dmg", "aaaa", 1024),
        release_notes: artifact("Astronomical-0.2.88-macOS-arm64.md", "bbbb", 64),
        appcast: artifact("appcast.xml", "cccc", 512),
    }
}

fn uploaded_asset(digest: &str, size_bytes: u64, upload_state: &str) -> serde_json::Value {
    serde_json::json!({
        "name": "Astronomical-0.2.88-macOS-arm64.dmg",
        "digest": digest,
        "size": size_bytes,
        "state": upload_state,
    })
}

#[test]
fn should_validate_semver_tags_repository_slugs_and_output_directories() {
    assert_eq!(parse_release_version("v0.2.88"), Ok("0.2.88".to_owned()));
    for rejected_tag in [
        "0.2.88",
        "v0.2",
        "v0.2.88.1",
        "v0.2.x",
        "v.2.88",
        "v0..88",
        "",
    ] {
        assert!(parse_release_version(rejected_tag).is_err());
    }

    assert_eq!(
        repository_slug("https://github.com/example-owner/astronomical.git"),
        Ok("example-owner/astronomical".to_owned())
    );
    assert!(repository_slug("git@github.com:example-owner/astronomical.git").is_err());

    let fixture_directory = tempfile::tempdir().expect("a fixture directory");
    let absent_directory = fixture_directory.path().join("v0.2.88");
    assert_eq!(check_output_directory(&absent_directory, false), Ok(()));
    assert!(
        check_output_directory(fixture_directory.path(), false)
            .expect_err("existing directory cannot be prepared over")
            .contains("already exists")
    );
    assert!(
        check_output_directory(&absent_directory, true)
            .expect_err("absent directory cannot be published")
            .contains("unavailable")
    );
    assert_eq!(
        check_output_directory(fixture_directory.path(), true),
        Ok(())
    );
}

#[test]
fn should_parse_release_cli_commands_and_refuse_conflicting_or_incomplete_flags() {
    let Ok(ReleaseCommand::PrepareAndPublish(prepare_request)) =
        parse_release_command(&arguments(&[
            "prepare-and-publish",
            "--tag",
            "v0.2.88",
            "--notes-file",
            "/notes.md",
            "--signing-identity",
            "Dev",
            "--team-id",
            "ABCDE12345",
            "--notary-profile",
            "Astronomical Notarization",
        ]))
    else {
        panic!("prepare-and-publish should parse");
    };
    assert!(!prepare_request.is_publish);
    assert_eq!(
        prepare_request.team_identifier.as_deref(),
        Some("ABCDE12345")
    );

    let Ok(ReleaseCommand::PrepareSigned(publish_request)) = parse_release_command(&arguments(&[
        "prepare-signed",
        "--tag",
        "v0.2.88",
        "--publish",
        "--output-directory",
        "/out",
    ])) else {
        panic!("prepare-signed should parse");
    };
    assert!(publish_request.is_publish);
    assert_eq!(
        publish_request.output_directory,
        Some(PathBuf::from("/out"))
    );

    assert!(
        parse_release_command(&arguments(&[
            "prepare-signed",
            "--tag",
            "v0.2.88",
            "--signing-identity",
            "Dev",
        ]))
        .is_err()
    );
    assert!(
        parse_release_command(&arguments(&[
            "prepare-and-publish",
            "--notes-file",
            "/notes.md",
        ]))
        .is_err()
    );
}

#[test]
fn should_round_trip_manifests_verify_artifacts_and_validate_signed_appcasts() {
    let manifest_text = release_manifest().to_json_text();
    assert_eq!(
        ReleaseManifest::from_json_text(&manifest_text),
        Ok(release_manifest())
    );
    assert!(ReleaseManifest::from_json_text("{}").is_err());
    assert!(ReleaseManifest::from_json_text("not json").is_err());

    let fixture_directory = tempfile::tempdir().expect("a fixture directory");
    let disk_image = fixture_directory.path().join("Astronomical.dmg");
    std::fs::write(&disk_image, "reviewed bytes").expect("fixture DMG writes");
    let reviewed_record = record_artifact(&disk_image).expect("recordable artifact");
    assert_eq!(
        verify_artifact(&disk_image, &reviewed_record, "DMG"),
        Ok(())
    );

    std::fs::write(&disk_image, "tampered bytes").expect("tampered DMG writes");
    assert!(
        verify_artifact(&disk_image, &reviewed_record, "DMG")
            .expect_err("tampered bytes fail")
            .contains("DMG digest")
    );
    assert!(
        verify_artifact(Path::new("/absent.dmg"), &reviewed_record, "DMG")
            .expect_err("missing DMG fails")
            .contains("incomplete")
    );

    let download_prefix = release_download_prefix(&release_identity());
    let dmg_name = "Astronomical-0.2.88-macOS-arm64.dmg";
    let signed_appcast = format!(
        "<!-- sparkle-signatures:\nedSignature: x -->\n<enclosure url=\"{download_prefix}{dmg_name}\" sparkle:edSignature=\"y\"/>"
    );
    assert_eq!(
        download_prefix,
        "https://github.com/example-owner/astronomical/releases/download/v0.2.88/"
    );
    assert!(appcast_problems(&signed_appcast, &download_prefix, dmg_name).is_empty());
    assert_eq!(
        appcast_problems("<rss/>", &download_prefix, dmg_name),
        vec![
            "appcast archive signature is missing",
            "signed appcast envelope is missing",
            "appcast release URL is incorrect",
        ]
    );
    assert_eq!(
        appcast_problems(
            &format!("{signed_appcast}\n| Model | Reply |\n|---|---|\n"),
            &download_prefix,
            dmg_name
        ),
        vec!["appcast release notes hold a table, which Sparkle's update window cannot show"]
    );
}

#[test]
fn should_peel_tags_and_classify_draft_asset_upload_actions() {
    assert_eq!(
        next_tag_object(&serde_json::json!({"object": {"type": "tag", "sha": "tag-sha"}})),
        Ok(TagObject::AnnotatedTag("tag-sha".to_owned()))
    );
    assert_eq!(
        next_tag_object(
            &serde_json::json!({"object": {"type": "commit", "sha": "0123456789abcdef"}})
        ),
        Ok(TagObject::Commit("0123456789abcdef".to_owned()))
    );
    assert!(next_tag_object(&serde_json::json!({"object": {"type": "tree", "sha": "x"}})).is_err());

    let manifest = release_manifest();
    assert_eq!(
        draft_asset_action(&serde_json::json!({"assets": []}), &manifest),
        Ok(DraftAssetAction::Upload)
    );
    let verified_assets =
        serde_json::json!({"assets": [uploaded_asset("sha256:aaaa", 1024, "uploaded")]});
    assert_eq!(
        draft_asset_action(&verified_assets, &manifest),
        Ok(DraftAssetAction::KeepVerifiedUpload)
    );
    for mismatched_asset in [
        uploaded_asset("sha256:ffff", 1024, "uploaded"),
        uploaded_asset("sha256:aaaa", 1024, "starter"),
    ] {
        assert_eq!(
            draft_asset_action(
                &serde_json::json!({"assets": [mismatched_asset]}),
                &manifest
            ),
            Ok(DraftAssetAction::ReplaceMismatchedUpload)
        );
    }
}

#[test]
fn should_validate_uploaded_assets_and_github_release_states() {
    let manifest = release_manifest();
    let verified_assets =
        serde_json::json!({"assets": [uploaded_asset("sha256:aaaa", 1024, "uploaded")]});
    let unexpected_assets = serde_json::json!({"assets": [
        uploaded_asset("sha256:aaaa", 1024, "uploaded"),
        {"name": "extra.zip", "digest": "sha256:0", "size": 1, "state": "uploaded"}
    ]});
    assert!(draft_asset_action(&unexpected_assets, &manifest).is_err());
    assert!(
        uploaded_asset_problems(&unexpected_assets, &manifest)
            .contains(&"GitHub Release contains unexpected assets".to_owned())
    );
    assert!(uploaded_asset_problems(&verified_assets, &manifest).is_empty());
    assert_eq!(
        uploaded_asset_problems(
            &serde_json::json!({"assets": [uploaded_asset("sha256:ffff", 999, "starter")]}),
            &manifest,
        ),
        vec![
            "GitHub Release asset digest does not match prepared DMG",
            "GitHub Release asset size does not match prepared DMG",
            "GitHub Release asset upload is incomplete",
        ]
    );
    assert_eq!(
        uploaded_asset_problems(&serde_json::json!({"assets": []}), &manifest),
        vec!["GitHub Release must contain exactly one expected DMG"]
    );

    let identity = release_identity();
    let matching_state = serde_json::json!({"tagName": "v0.2.88", "name": "Astronomical 0.2.88", "body": "Notes\n", "isPrerelease": false});
    let prerelease_state = serde_json::json!({"tagName": "v0.2.88", "name": "Astronomical 0.2.88", "body": "Notes", "isPrerelease": true});
    let conflicting_state = serde_json::json!({"tagName": "v0.2.87", "name": "Astronomical 0.2.87", "body": "Other", "isPrerelease": false});
    assert!(release_state_problems(&matching_state, &identity, "Notes").is_empty());
    assert_eq!(
        release_state_problems(&prerelease_state, &identity, "Notes"),
        vec!["Stable publication cannot use a prerelease GitHub Release"]
    );
    assert_eq!(
        release_state_problems(&conflicting_state, &identity, "Notes").len(),
        3
    );
}

#[test]
fn should_resolve_single_developer_id_credential_and_reject_ambiguous_or_invalid_teams() {
    let one_identity = "  1) ABC \"Developer ID Application: Example (ABCDE12345)\"\n  2) DEF \"Apple Development: Example (ZZZZZ99999)\"\n";
    let two_identities = "  1) ABC \"Developer ID Application: Example (ABCDE12345)\"\n  2) DEF \"Developer ID Application: Other (FGHIJ67890)\"\n";

    assert_eq!(
        resolve_credential_map(one_identity),
        Ok((
            "Developer ID Application: Example (ABCDE12345)".to_owned(),
            "ABCDE12345".to_owned(),
        ))
    );
    assert!(
        resolve_credential_map(two_identities)
            .expect_err("two identities must fail")
            .contains("exactly one")
    );
    assert!(
        resolve_credential_map("  0 valid identities found\n")
            .expect_err("zero identities must fail")
            .contains("exactly one")
    );
    assert!(
        resolve_credential_map("  1) ABC \"Developer ID Application: Example (SHORT)\"\n")
            .expect_err("short team ID must fail")
            .contains("Team ID")
    );
}

#[test]
fn should_format_notary_profile_access_diagnostics_and_bound_long_replies() {
    let apple_refusal =
        "Error: HTTP status code: 403. A required agreement is missing or has expired.";
    let agreement_problem = notary_profile_access_problem(apple_refusal, "");
    assert!(agreement_problem.contains(apple_refusal));
    assert!(agreement_problem.contains("accept the pending agreement"));
    assert!(!agreement_problem.contains("Unlock this Mac"));

    let stdout_fallback_problem =
        notary_profile_access_problem("  \n", "Error: No Keychain password item found.");
    assert!(stdout_fallback_problem.contains("No Keychain password item found."));
    assert!(stdout_fallback_problem.contains("unlock this Mac and retry"));

    let silent_problem = notary_profile_access_problem("", "\n");
    assert!(silent_problem.contains("gave no reason"));
    assert!(silent_problem.contains("Unlock this Mac and retry"));

    let long_reply = "x".repeat(5_000);
    let bounded_problem = notary_profile_access_problem(&long_reply, "");
    assert!(bounded_problem.contains(&"x".repeat(600)));
    assert!(!bounded_problem.contains(&"x".repeat(601)));
}
