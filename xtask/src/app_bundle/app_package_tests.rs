//! Release packaging contracts, tested through the typed seams of the
//! pipeline (signing plan, Cargo arguments, layout and plist checks, the
//! disposable-lane re-entry, smoke-test parsing) instead of running a
//! shell builder against fake tools. These replace the retired app-builder
//! journeys and the validator's shell contract suite.

use std::path::Path;

#[cfg(target_os = "macos")]
use super::build_identity::BuildIdentity;
use super::bundle_check::plist_identity_problems;
use super::channel_profile::{Channel, ChannelProfile};
use super::code_signing::{
    APPLICATION_ENTITLEMENTS_PATH, DIRECT_APPLICATION_ENTITLEMENTS_PATH,
    INHERITED_ENTITLEMENTS_PATH, SigningInvocation, SigningRequest, signing_plan,
};
use super::command::{AppCommand, parse_app_command};
use super::info_plist::EXPORT_DECLARATION_KEY;
use super::package_pipeline::{PackageRequest, disposable_reentry_arguments};
use super::release_build_steps::release_cargo_arguments;
use super::smoke_test::{
    BundleInstanceIdentity, advertises_model, has_assistant_output, instance_identity_from_plist,
    status_identity_problem,
};

pub(super) const DEVELOPER_ID: &str = "Developer ID Application: Example (ABCDE12345)";

fn arguments(argument_words: &[&str]) -> Vec<String> {
    argument_words
        .iter()
        .map(|argument_word| (*argument_word).to_owned())
        .collect()
}

/// Shared with the bundle fixtures, which assemble with a macOS tool.
#[cfg(target_os = "macos")]
pub(super) fn release_identity(is_dirty: bool) -> BuildIdentity {
    BuildIdentity {
        application_version: "0.2.88".to_owned(),
        repository_url: "https://github.com/example-owner/astronomical".to_owned(),
        build_commit: "49af41bd9bba".to_owned(),
        build_number: "4242".to_owned(),
        build_date_utc: "20261102".to_owned(),
        is_dirty,
    }
}

fn plan_for(
    channel: Channel,
    signing_identity: Option<&str>,
) -> Result<Vec<SigningInvocation>, String> {
    let channel_profile = ChannelProfile::for_channel(channel);
    signing_plan(&SigningRequest {
        bundle_path: Path::new("/fixture/Astronomical.app"),
        channel_profile: &channel_profile,
        signing_identity,
        repository_root: Path::new("/repository"),
    })
}

fn invocation_arguments_for(
    signing_invocations: &[SigningInvocation],
    code_object_suffix: &str,
) -> String {
    for signing_invocation in signing_invocations {
        if signing_invocation
            .code_object_path
            .ends_with(code_object_suffix)
        {
            return signing_invocation.codesign_arguments.join(" ");
        }
    }
    panic!("no signing invocation for {code_object_suffix}");
}

fn plist_document_for(channel: Channel, is_dirty: bool) -> serde_json::Value {
    let channel_profile = ChannelProfile::for_channel(channel);
    let mut plist_document = serde_json::json!({
        "AstronomicalChannel": channel.as_channel_name(),
        "CFBundleIdentifier": channel_profile.bundle_identifier,
        "CFBundleIconFile": "Astronomical.icns",
        "AstronomicalDaemonPort": channel_profile.daemon_port,
        "CFBundleVersion": "4242",
        "AstronomicalBuildDate": "20261102",
        "AstronomicalBuildDirty": is_dirty,
        "CFBundleURLTypes": [{"CFBundleURLSchemes": [channel_profile.chat_url_scheme]}]
    });
    if let Some(state_directory_name) = channel_profile.state_directory_name {
        plist_document["AstronomicalStateDirectoryName"] = serde_json::json!(state_directory_name);
    }
    if channel_profile.ships_sparkle {
        for sparkle_key in ["SUFeedURL", "SUPublicEDKey", "SUEnableAutomaticChecks"] {
            plist_document[sparkle_key] = serde_json::json!("present");
        }
    }
    if channel == Channel::AppStore {
        plist_document[EXPORT_DECLARATION_KEY] = serde_json::json!(false);
    }
    plist_document
}

fn stable_bundle_instance_identity() -> BundleInstanceIdentity {
    instance_identity_from_plist(&serde_json::json!({
        "AstronomicalChannel": "stable",
        "AstronomicalDaemonPort": 6732,
        "CFBundleShortVersionString": "0.2.88",
        "AstronomicalBuildCommit": "49af41bd9bba"
    }))
    .expect("the plist names its instance identity")
}

#[test]
fn should_plan_stable_developer_id_and_ad_hoc_signing_with_direct_app_entitlements() {
    let signing_invocations =
        plan_for(Channel::Stable, Some(DEVELOPER_ID)).expect("a Developer ID plan is valid");
    let direct_application_entitlements =
        format!("--entitlements /repository/{DIRECT_APPLICATION_ENTITLEMENTS_PATH}");

    assert_eq!(signing_invocations.len(), 12);
    for signing_invocation in &signing_invocations {
        let joined_arguments = signing_invocation.codesign_arguments.join(" ");
        assert!(joined_arguments.starts_with(&format!(
            "--force --sign {DEVELOPER_ID} --options runtime --timestamp"
        )));
        let is_main_chat_app = signing_invocation
            .code_object_path
            .ends_with("MacOS/astronomical-app")
            || signing_invocation
                .code_object_path
                .ends_with("Astronomical.app");
        if is_main_chat_app {
            assert!(joined_arguments.ends_with(&direct_application_entitlements));
        } else {
            assert!(
                !signing_invocation
                    .codesign_arguments
                    .contains(&"--entitlements".to_owned())
            );
        }
    }
    assert!(
        !invocation_arguments_for(&signing_invocations, "MacOS/astronomical")
            .contains("--entitlements ")
    );

    let ad_hoc_invocations =
        plan_for(Channel::Stable, None).expect("an ad-hoc Stable candidate is valid");
    assert!(
        invocation_arguments_for(&ad_hoc_invocations, "Astronomical.app")
            .starts_with("--force --sign -")
    );
}

#[test]
fn should_plan_app_store_sandbox_signing_without_terminal_command_and_require_identity() {
    let missing_identity_error =
        plan_for(Channel::AppStore, None).expect_err("store entitlements need a real signature");
    assert!(missing_identity_error.contains("--signing-identity"));

    let signing_invocations =
        plan_for(Channel::AppStore, Some(DEVELOPER_ID)).expect("an identity is supplied");
    assert_eq!(signing_invocations.len(), 6);

    // Rendered beside the bundle at signing time because it names the team's app group.
    let application_entitlements = "--entitlements /fixture/Astronomical.application.entitlements";
    let inherited_entitlements =
        format!("--entitlements /repository/{INHERITED_ENTITLEMENTS_PATH}");
    for sandboxed_application_suffix in [
        "MacOS/astronomical-app",
        "MacOS/astronomical-menu",
        "LoginItems/Astronomical Agent.app",
        "Astronomical.app",
    ] {
        assert!(
            invocation_arguments_for(&signing_invocations, sandboxed_application_suffix)
                .ends_with(application_entitlements)
        );
    }
    for helper_suffix in ["MacOS/astronomicald", "MacOS/astronomical-inference-worker"] {
        assert!(
            invocation_arguments_for(&signing_invocations, helper_suffix)
                .ends_with(&inherited_entitlements)
        );
    }
    // Store bundles omit the unsandboxed terminal command (issue #2183).
    for signing_invocation in &signing_invocations {
        assert!(
            !signing_invocation
                .code_object_path
                .ends_with("MacOS/astronomical")
        );
    }
}

/// App Store Connect error 90296 requires inheriting helpers to declare only
/// `app-sandbox` + `inherit`; store applications carry user-selected file
/// read-write (issue #2198) and audio-input, while direct Hardened Runtime
/// builds carry only `device.audio-input` (issue #3290).
#[test]
fn should_verify_checked_in_store_and_direct_entitlements_files() {
    let repository_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("the xtask crate sits in the repository root");
    let inherited_text = std::fs::read_to_string(repository_root.join(INHERITED_ENTITLEMENTS_PATH))
        .expect("the inherited entitlements file is checked in");
    let application_text =
        std::fs::read_to_string(repository_root.join(APPLICATION_ENTITLEMENTS_PATH))
            .expect("the application entitlements file is checked in");
    let direct_text =
        std::fs::read_to_string(repository_root.join(DIRECT_APPLICATION_ENTITLEMENTS_PATH))
            .expect("the direct application entitlements file is checked in");

    assert!(inherited_text.contains("<key>com.apple.security.app-sandbox</key>"));
    assert!(inherited_text.contains("<key>com.apple.security.inherit</key>"));
    assert_eq!(inherited_text.matches("<key>").count(), 2);
    assert_eq!(inherited_text.matches("<true/>").count(), 2);

    let file_key = "<key>com.apple.security.files.user-selected.read-write</key>";
    let audio_key = "<key>com.apple.security.device.audio-input</key>";
    assert!(application_text.contains(file_key));
    assert!(application_text.contains(audio_key));
    assert!(!application_text.contains("user-selected.read-only"));
    assert!(!inherited_text.contains(file_key));
    assert!(!inherited_text.contains(audio_key));

    assert!(direct_text.contains(audio_key));
    assert!(!direct_text.contains("com.apple.security.app-sandbox"));
    assert_eq!(direct_text.matches("<key>").count(), 1);
    assert_eq!(direct_text.matches("<true/>").count(), 1);
}

#[test]
fn should_configure_channel_executables_release_cargo_flags_and_disposable_lane_reentry() {
    for direct_channel in [Channel::Stable, Channel::Development] {
        assert_eq!(
            ChannelProfile::for_channel(direct_channel).bundled_rust_executable_names(),
            [
                "astronomicald",
                "astronomical-inference-worker",
                "astronomical"
            ]
        );
    }
    assert_eq!(
        ChannelProfile::for_channel(Channel::AppStore).bundled_rust_executable_names(),
        ["astronomicald", "astronomical-inference-worker"]
    );

    // sccache keys objects on every `CARGO_*` env var, so `--target-dir` must be passed as a flag.
    let lane_dir = Path::new("/lane-fixture/app-release");
    let stable_cargo_args = release_cargo_arguments(
        &ChannelProfile::for_channel(Channel::Stable),
        "aarch64-apple-darwin",
        lane_dir,
    );
    let store_cargo_args = release_cargo_arguments(
        &ChannelProfile::for_channel(Channel::AppStore),
        "aarch64-apple-darwin",
        lane_dir,
    );
    assert_eq!(
        &stable_cargo_args[..6],
        [
            "build",
            "--release",
            "--target",
            "aarch64-apple-darwin",
            "--target-dir",
            "/lane-fixture/app-release"
        ]
    );
    assert!(!stable_cargo_args.contains(&"--features".to_owned()));
    assert!(stable_cargo_args.contains(&"astronomical".to_owned()));
    assert_eq!(
        &store_cargo_args[store_cargo_args.len() - 2..],
        ["--features", "astronomical-daemon/app-store-state-root"]
    );

    let store_request = PackageRequest {
        channel: Channel::AppStore,
        signing_identity: Some(DEVELOPER_ID.to_owned()),
    };
    let expected_reentry = [
        "xtask",
        "disposable-target",
        "--lane",
        "app-release",
        "--",
        "/repository/target/debug/xtask",
        "--repository-root",
        "/repository",
        "app",
        "package",
        "--channel",
        "app-store",
        "--signing-identity",
        DEVELOPER_ID,
    ];
    assert_eq!(
        disposable_reentry_arguments(
            Path::new("/repository"),
            &store_request,
            Path::new("/repository/target/debug/xtask"),
        ),
        arguments(&expected_reentry)
    );
}

#[test]
fn should_parse_package_and_smoke_test_commands_and_reject_malformed_flags() {
    assert_eq!(
        parse_app_command(&arguments(&[
            "package",
            "--channel",
            "stable",
            "--signing-identity",
            DEVELOPER_ID,
        ])),
        Ok(AppCommand::Package(PackageRequest {
            channel: Channel::Stable,
            signing_identity: Some(DEVELOPER_ID.to_owned()),
        }))
    );
    assert!(matches!(
        parse_app_command(&arguments(&[
            "smoke-test",
            "--app-bundle",
            "/fixture/A.app",
            "--real-model",
            "qwen",
        ])),
        Ok(AppCommand::SmokeTest(_))
    ));

    for invalid_command in [
        &["package", "--channel", "development"][..],
        &["package"],
        &["package", "--channel", "--signing-identity"],
        &["package", "--channel", "stable", "--channel", "stable"],
        &["package", "--channel", "stable", "--dry-run"],
        &["smoke-test"],
        &["smoke-test", "--app-bundle"],
    ] {
        assert!(parse_app_command(&arguments(invalid_command)).is_err());
    }
}

#[test]
fn should_accept_matching_channel_plists_and_reject_dirty_cross_channel_or_scheme_mismatches() {
    for channel in [Channel::Development, Channel::Stable, Channel::AppStore] {
        assert!(
            plist_identity_problems(
                &plist_document_for(channel, false),
                &ChannelProfile::for_channel(channel),
            )
            .is_empty()
        );
    }
    let development_profile = ChannelProfile::for_channel(Channel::Development);
    let stable_profile = ChannelProfile::for_channel(Channel::Stable);
    assert!(
        plist_identity_problems(
            &plist_document_for(Channel::Development, true),
            &development_profile
        )
        .is_empty()
    );
    assert!(
        plist_identity_problems(&plist_document_for(Channel::Stable, true), &stable_profile)
            .contains(&"a release bundle must not be dirty".to_owned())
    );
    assert!(
        plist_identity_problems(
            &plist_document_for(Channel::Development, false),
            &stable_profile
        )
        .contains(&"bundle channel and daemon port disagree".to_owned())
    );

    for bad_dev_schemes in [
        serde_json::json!(["astronomical"]),
        serde_json::json!(["astronomical-dev", "astronomical"]),
    ] {
        let mut dev_plist = plist_document_for(Channel::Development, true);
        dev_plist["CFBundleURLTypes"] =
            serde_json::json!([{"CFBundleURLSchemes": bad_dev_schemes}]);
        assert!(plist_identity_problems(&dev_plist, &development_profile).contains(
            &"the bundle must register only the astronomical-dev URL scheme for the chat handoff"
                .to_owned()
        ));
    }

    let mut bad_stable_plist = plist_document_for(Channel::Stable, false);
    bad_stable_plist["CFBundleURLTypes"] =
        serde_json::json!([{"CFBundleURLSchemes": ["astronomical-dev"]}]);
    assert!(
        plist_identity_problems(&bad_stable_plist, &stable_profile).contains(
            &"the bundle must register only the astronomical URL scheme for the chat handoff"
                .to_owned()
        )
    );

    let mut bad_store_plist = plist_document_for(Channel::AppStore, false);
    bad_store_plist["SUFeedURL"] = serde_json::json!("https://example.invalid/appcast.xml");
    bad_store_plist["AstronomicalStateDirectoryName"] = serde_json::json!(".astronomical");
    bad_store_plist["CFBundleURLTypes"] = serde_json::json!([]);
    bad_store_plist["AstronomicalBuildDate"] = serde_json::json!("2026-11-02");
    let store_problems = plist_identity_problems(
        &bad_store_plist,
        &ChannelProfile::for_channel(Channel::AppStore),
    );
    for expected_problem in [
        "an App Store bundle must not contain the SUFeedURL update key",
        "an App Store bundle must not embed a state directory name",
        "the bundle must register only the astronomical URL scheme for the chat handoff",
        "bundle build date must use YYYYMMDD",
    ] {
        assert!(store_problems.contains(&expected_problem.to_owned()));
    }
}

fn instance_plist(channel_name: &str, daemon_port: u16) -> serde_json::Value {
    serde_json::json!({
        "AstronomicalChannel": channel_name,
        "AstronomicalDaemonPort": daemon_port,
        "CFBundleShortVersionString": "0.2.88",
        "AstronomicalBuildCommit": "49af41bd9bba"
    })
}

/// A store bundle's channel is `app-store`, yet its daemon reports the
/// `"stable"` runtime instance (issue #2190).
#[test]
fn should_validate_smoke_test_instance_identity_and_real_model_probe_responses() {
    let stable_identity = stable_bundle_instance_identity();
    assert_eq!(stable_identity.runtime_instance_name, "stable");
    assert!(!stable_identity.is_sandboxed);

    let development_identity = instance_identity_from_plist(&instance_plist("development", 6733))
        .expect("development plist parses");
    assert_eq!(development_identity.runtime_instance_name, "development");
    assert!(!development_identity.is_sandboxed);

    let store_identity = instance_identity_from_plist(&instance_plist("app-store", 6732))
        .expect("store plist parses");
    assert_eq!(store_identity.runtime_instance_name, "stable");
    assert!(store_identity.is_sandboxed);

    assert!(
        instance_identity_from_plist(&serde_json::json!({"AstronomicalChannel": "stable"}))
            .is_err()
    );
    assert!(instance_identity_from_plist(&instance_plist("nightly", 6732)).is_err());

    let matching_status = serde_json::json!({"application": {"channel": "stable", "version": "0.2.88", "commit": "49af41bd9bba"}});
    let stale_status = serde_json::json!({"application": {"channel": "stable", "version": "0.2.87", "commit": "49af41bd9bba"}});
    let misnamed_store_status = serde_json::json!({"application": {"channel": "app-store", "version": "0.2.88", "commit": "49af41bd9bba"}});
    assert_eq!(
        status_identity_problem(&matching_status, &stable_identity),
        None
    );
    assert_eq!(
        status_identity_problem(&matching_status, &store_identity),
        None
    );
    assert!(status_identity_problem(&stale_status, &stable_identity).is_some());
    assert!(status_identity_problem(&serde_json::json!({}), &stable_identity).is_some());
    assert!(status_identity_problem(&misnamed_store_status, &store_identity).is_some());

    let models_document = serde_json::json!({"data": [{"id": "qwen-fixture"}]});
    assert!(advertises_model(&models_document, "qwen-fixture"));
    assert!(!advertises_model(&models_document, "absent-model"));
    assert!(!advertises_model(&serde_json::json!({}), "qwen-fixture"));
    assert!(has_assistant_output(
        &serde_json::json!({"choices": [{"message": {"content": "Romeo"}}]})
    ));
    assert!(has_assistant_output(
        &serde_json::json!({"choices": [{"message": {"content": "", "reasoning_content": "thinking"}}]})
    ));
    assert!(!has_assistant_output(
        &serde_json::json!({"choices": [{"message": {"content": ""}}]})
    ));
}
