use std::path::Path;

use super::{
    SigningRequest, ad_hoc_executable_identifier, code_signing_identifier_from_output,
    is_ephemeral_adhoc_uuid_identifier, signing_plan,
};
use crate::app_bundle::channel_profile::{Channel, ChannelProfile};

const SAMPLE_DEVELOPER_ID: &str = "Developer ID Application: Example (ABCDE12345)";

#[test]
fn should_assign_stable_channel_scoped_identifiers_to_ad_hoc_rust_executables() {
    for channel in [Channel::Development, Channel::Stable] {
        let channel_profile = ChannelProfile::for_channel(channel);
        let signing_invocations = signing_plan(&SigningRequest {
            bundle_path: Path::new("/fixture/Astronomical.app"),
            channel_profile: &channel_profile,
            signing_identity: None,
            repository_root: Path::new("/repository"),
        })
        .expect("ad-hoc signing plan should succeed");

        for executable_name in channel_profile.bundled_rust_executable_names() {
            let expected_identifier =
                ad_hoc_executable_identifier(&channel_profile, executable_name);
            let target_suffix = format!("Contents/MacOS/{executable_name}");
            let matching_invocation = signing_invocations
                .iter()
                .find(|entry| entry.code_object_path.ends_with(&target_suffix))
                .expect("bundled rust executable must appear in signing plan");

            let identifier_flag_position = matching_invocation
                .codesign_arguments
                .iter()
                .position(|argument| argument == "--identifier")
                .expect("ad-hoc bare executable must specify --identifier");
            assert_eq!(
                matching_invocation.codesign_arguments[identifier_flag_position + 1],
                expected_identifier
            );
            assert!(
                !is_ephemeral_adhoc_uuid_identifier(&expected_identifier),
                "stable ad-hoc identifier must never resemble an ephemeral UUID"
            );
        }
        // The main app executable is bound to `CFBundleIdentifier` by the outer
        // bundle seal, so it must not receive a conflicting `--identifier`.
        let main_app_invocation = signing_invocations
            .iter()
            .find(|entry| {
                entry
                    .code_object_path
                    .ends_with("Contents/MacOS/astronomical-app")
            })
            .expect("main app executable must appear in signing plan");
        assert!(
            !main_app_invocation
                .codesign_arguments
                .contains(&"--identifier".to_owned()),
            "main app executable inherits CFBundleIdentifier from the bundle"
        );
    }
}

#[test]
fn should_not_override_identifiers_for_developer_id_or_app_store_signing() {
    for channel in [Channel::Stable, Channel::AppStore] {
        let channel_profile = ChannelProfile::for_channel(channel);
        let signing_invocations = signing_plan(&SigningRequest {
            bundle_path: Path::new("/fixture/Astronomical.app"),
            channel_profile: &channel_profile,
            signing_identity: Some(SAMPLE_DEVELOPER_ID),
            repository_root: Path::new("/repository"),
        })
        .expect("certificate-signed plan should succeed");

        for signing_invocation in &signing_invocations {
            assert!(
                !signing_invocation
                    .codesign_arguments
                    .contains(&"--identifier".to_owned()),
                "certificate signing keeps Apple's default identifier: {signing_invocation:?}"
            );
        }
    }
}

#[test]
fn should_parse_code_signing_identifier_from_codesign_output_and_reject_empty_values() {
    let sample_output = "\
Executable=/fixture/Astronomical Development.app/Contents/MacOS/astronomical-inference-worker
Identifier=dev.astronomical.app.development.astronomical-inference-worker
Format=Mach-O thin (arm64)
Signature=adhoc
";
    assert_eq!(
        code_signing_identifier_from_output(sample_output),
        Some("dev.astronomical.app.development.astronomical-inference-worker")
    );
    assert_eq!(
        code_signing_identifier_from_output("Identifier=   \n"),
        None
    );
    assert_eq!(code_signing_identifier_from_output("Format=Mach-O\n"), None);
    assert_eq!(code_signing_identifier_from_output(""), None);
}

#[test]
fn should_detect_ephemeral_adhoc_uuid_identifiers_and_accept_stable_identifiers() {
    // Positive: standard 32-hex-digit Mach-O LC_UUID suffix stamped by codesign.
    assert!(is_ephemeral_adhoc_uuid_identifier(
        "astronomical-inference-worker-55554944fd7d3a2c911d310b8782874d0cfe13f9"
    ));
    // Boundary: minimum 16 hex digits after the -55554944 marker.
    assert!(is_ephemeral_adhoc_uuid_identifier(
        "worker-555549440123456789abcdef"
    ));
    // Boundary: 15 hex digits (just below threshold) is not treated as an LC_UUID.
    assert!(!is_ephemeral_adhoc_uuid_identifier(
        "worker-555549440123456789abcde"
    ));
    // Negative: non-hex suffix or normal stable identifiers.
    assert!(!is_ephemeral_adhoc_uuid_identifier(
        "worker-55554944zzzzzzzzzzzzzzzz"
    ));
    assert!(!is_ephemeral_adhoc_uuid_identifier(
        "astronomical-inference-worker"
    ));
    assert!(!is_ephemeral_adhoc_uuid_identifier(
        "dev.astronomical.app.development.astronomical-inference-worker"
    ));
    assert!(!is_ephemeral_adhoc_uuid_identifier(
        "-555549440123456789abcdef"
    ));
    assert!(!is_ephemeral_adhoc_uuid_identifier(""));
}
