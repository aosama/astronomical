use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use super::build_identity::{BuildIdentity, daemon_package_identity, github_pages_feed_url};
use super::build_steps::{npm_install_is_current, swift_product_build_command};
use super::bundle_assembly::{BundleInputs, missing_inputs};
use super::bundle_check::daemon_version_matches;
use super::channel_profile::{Channel, ChannelProfile, SandboxPolicy};
use super::command::{AppCommand, DevOpenPlacement, PlistSubject, parse_app_command};
use super::dev_pipeline::DevPipelinePaths;
use super::info_plist::{escape_xml_text, render_agent_info_plist, render_info_plist};
use super::instance_control::{InstanceAction, status_report_lines};
use super::native_metallib::metallib_store_path;
use super::rendered_icon_memo::rendered_icon_file_name;
use super::running_instance::open_bundle_arguments;
use super::step_reporter::estimate_remaining_seconds;

const APPCAST_FEED_URL: &str = "https://example-owner.github.io/astronomical/appcast.xml";

fn sample_build_identity(is_dirty: bool) -> BuildIdentity {
    BuildIdentity {
        application_version: "0.2.88".to_owned(),
        repository_url: "https://github.com/example-owner/astronomical".to_owned(),
        build_commit: "49af41bd9bba".to_owned(),
        build_number: "4242".to_owned(),
        build_date_utc: "20261102".to_owned(),
        is_dirty,
    }
}

fn arguments(argument_words: &[&str]) -> Vec<String> {
    argument_words
        .iter()
        .map(|argument_word| (*argument_word).to_owned())
        .collect()
}

fn command_arguments(tool_command: &std::process::Command) -> Vec<String> {
    tool_command
        .get_args()
        .map(|argument| argument.to_string_lossy().into_owned())
        .collect()
}

fn fixture_status_document(daemon_commit: &str) -> serde_json::Value {
    serde_json::json!({
        "status": "ready",
        "activity": "idle",
        "ready_model_id": "qwen-fixture",
        "expert_memory_mode": null,
        "mlx_memory_ceiling_bytes": 36_507_222_016_u64,
        "machine_mlx_memory_ceiling_bytes": 42_949_672_960_u64,
        "configured_maximum_mlx_memory_gb": 34,
        "serving_session": {
            "completed_request_count": 2,
            "average_prefill_tok_per_second": 812.4,
            "average_generation_tok_per_second": 41.6
        },
        "application": { "commit": daemon_commit, "is_dirty": true }
    })
}

#[test]
fn should_isolate_channel_profiles_and_round_trip_valid_channel_names() {
    for channel in [Channel::Development, Channel::Stable, Channel::AppStore] {
        assert_eq!(
            Channel::from_channel_name(channel.as_channel_name()),
            Ok(channel)
        );
    }
    assert!(Channel::from_channel_name("beta").is_err());
    assert!(Channel::from_channel_name("").is_err());

    let development_profile = ChannelProfile::for_channel(Channel::Development);
    let stable_profile = ChannelProfile::for_channel(Channel::Stable);
    assert_ne!(development_profile.daemon_port, stable_profile.daemon_port);
    assert_ne!(
        development_profile.bundle_identifier,
        stable_profile.bundle_identifier
    );
    assert_ne!(
        development_profile.state_directory_name,
        stable_profile.state_directory_name
    );
    assert!(!development_profile.requires_clean_worktree);
    assert!(stable_profile.requires_clean_worktree);

    let app_store_profile = ChannelProfile::for_channel(Channel::AppStore);
    assert!(!app_store_profile.ships_sparkle);
    assert_eq!(app_store_profile.state_directory_name, None);
    assert_eq!(
        app_store_profile.sandbox_policy,
        SandboxPolicy::AppStoreSandbox
    );
    assert_eq!(
        app_store_profile.daemon_cargo_features,
        Some("astronomical-daemon/app-store-state-root")
    );
}

/// App Store Connect refuses a Mac app with no category, so every channel's
/// main app names the decided one; the agent is a helper and names none.
#[test]
fn should_render_channel_specific_info_plists_and_escape_xml_entities() {
    assert_eq!(escape_xml_text("a&b<c>\"d"), "a&amp;b&lt;c&gt;&quot;d");
    assert_eq!(escape_xml_text(""), "");
    assert_eq!(escape_xml_text("plain"), "plain");

    let dev_plist_text = render_info_plist(
        &ChannelProfile::for_channel(Channel::Development),
        &sample_build_identity(true),
        APPCAST_FEED_URL,
    );
    assert!(dev_plist_text.contains(
        "<key>CFBundleIdentifier</key><string>dev.astronomical.app.development</string>"
    ));
    assert!(dev_plist_text.contains(&format!(
        "<key>SUFeedURL</key><string>{APPCAST_FEED_URL}</string>"
    )));
    assert!(
        dev_plist_text.contains(
            "<key>AstronomicalStateDirectoryName</key><string>.astronomical-dev</string>"
        )
    );
    assert!(dev_plist_text.contains("<key>AstronomicalDaemonPort</key><integer>6733</integer>"));
    assert!(dev_plist_text.contains("<key>AstronomicalBuildDirty</key><true/>"));
    assert!(!dev_plist_text.contains("<string>astronomical</string>"));
    assert!(dev_plist_text.ends_with("</dict>\n</plist>\n"));

    let app_store_plist_text = render_info_plist(
        &ChannelProfile::for_channel(Channel::AppStore),
        &sample_build_identity(false),
        APPCAST_FEED_URL,
    );
    assert!(!app_store_plist_text.contains("SUFeedURL"));
    assert!(!app_store_plist_text.contains("SUPublicEDKey"));
    assert!(!app_store_plist_text.contains("AstronomicalStateDirectoryName"));
    assert!(app_store_plist_text.contains("<key>AstronomicalBuildDirty</key><false/>"));

    for (channel, chat_scheme_entry) in [
        (Channel::Development, "<string>astronomical-dev</string>"),
        (Channel::Stable, "<string>astronomical</string>"),
        (Channel::AppStore, "<string>astronomical</string>"),
    ] {
        let channel_profile = ChannelProfile::for_channel(channel);
        let application_plist_text = render_info_plist(
            &channel_profile,
            &sample_build_identity(false),
            APPCAST_FEED_URL,
        );
        let agent_plist_text =
            render_agent_info_plist(&channel_profile, &sample_build_identity(false));

        assert!(application_plist_text.contains(chat_scheme_entry));
        assert!(application_plist_text.contains(
            "<key>LSApplicationCategoryType</key><string>public.app-category.productivity</string>"
        ));
        assert!(application_plist_text.contains("<key>NSMicrophoneUsageDescription</key>"));
        assert!(!agent_plist_text.contains("LSApplicationCategoryType"));
        assert!(!agent_plist_text.contains("NSMicrophoneUsageDescription"));
    }
}

#[cfg(target_os = "macos")]
#[test]
fn should_render_a_plist_that_plutil_accepts_for_every_channel() {
    let plist_directory = tempfile::tempdir().expect("a temporary directory should be available");
    for channel in [Channel::Development, Channel::Stable, Channel::AppStore] {
        let plist_path = plist_directory
            .path()
            .join(format!("{}.plist", channel.as_channel_name()));
        let plist_text = render_info_plist(
            &ChannelProfile::for_channel(channel),
            &sample_build_identity(false),
            "https://example-owner.github.io/astronomical/appcast.xml?a=1&b=2",
        );
        std::fs::write(&plist_path, plist_text).expect("the plist should be writable");

        let lint_status = std::process::Command::new("plutil")
            .arg("-lint")
            .arg(&plist_path)
            .output()
            .expect("plutil should run on macOS");

        assert!(
            lint_status.status.success(),
            "plutil rejected the {channel:?} plist"
        );
    }
}

#[test]
fn should_derive_build_identity_feed_urls_and_match_daemon_versions() {
    for valid_repo_url in [
        "https://github.com/example-owner/astronomical.git",
        "https://github.com/example-owner/astronomical",
    ] {
        assert_eq!(
            github_pages_feed_url(valid_repo_url),
            Ok(APPCAST_FEED_URL.to_owned())
        );
    }
    for invalid_repo_url in [
        "git@github.com:example-owner/astronomical.git",
        "https://github.com/example-owner",
        "https://github.com/example-owner/astronomical/extra",
    ] {
        assert!(github_pages_feed_url(invalid_repo_url).is_err());
    }

    let cargo_metadata_text = r#"{"packages":[
        {"name":"astronomical-cli","version":"9.9.9","repository":"https://github.com/other/cli"},
        {"name":"astronomical-daemon","version":"0.2.88","repository":"https://github.com/example-owner/astronomical"}
    ]}"#;
    assert_eq!(
        daemon_package_identity(cargo_metadata_text),
        Ok((
            "0.2.88".to_owned(),
            "https://github.com/example-owner/astronomical".to_owned()
        ))
    );
    for invalid_metadata in [
        r#"{"packages":[]}"#,
        "not json",
        r#"{"packages":[{"name":"astronomical-daemon","version":"1.0.0"}]}"#,
    ] {
        assert!(daemon_package_identity(invalid_metadata).is_err());
    }

    let build_identity = sample_build_identity(false);
    assert!(daemon_version_matches(
        "astronomicald 0.2.88 (49af41bd9bba)",
        &build_identity
    ));
    for mismatched_daemon_banner in [
        "astronomicald 0.2.87 (49af41bd9bba)",
        "astronomicald 0.2.88 (000000000000)",
        "",
    ] {
        assert!(!daemon_version_matches(
            mismatched_daemon_banner,
            &build_identity
        ));
    }
}

#[test]
fn should_compute_step_eta_npm_currency_icon_names_and_native_store_paths() {
    assert!(npm_install_is_current("abc123", "abc123\n", true));
    assert!(!npm_install_is_current("abc123", "abc123", false));
    assert!(!npm_install_is_current("abc123", "def456", true));
    assert!(!npm_install_is_current("", "", true));

    let mut previous_step_seconds = BTreeMap::new();
    previous_step_seconds.insert("compile".to_owned(), 10.0);
    assert_eq!(
        estimate_remaining_seconds(&["compile", "sign"], 0, 0.0, &previous_step_seconds),
        None
    );

    previous_step_seconds.insert("sign".to_owned(), 2.0);
    assert_eq!(
        estimate_remaining_seconds(&["compile", "sign"], 0, 4.0, &previous_step_seconds),
        Some(8.0)
    );
    // A step running longer than last time contributes zero, never negative.
    assert_eq!(
        estimate_remaining_seconds(&["compile", "sign"], 0, 30.0, &previous_step_seconds),
        Some(2.0)
    );
    assert_eq!(
        estimate_remaining_seconds(&["compile", "sign"], 2, 0.0, &previous_step_seconds),
        Some(0.0)
    );

    assert_eq!(
        rendered_icon_file_name("development", "0123456789abcdef0123"),
        "development-0123456789abcdef.icns"
    );
    assert_eq!(rendered_icon_file_name("stable", "abc"), "stable-abc.icns");
    assert_eq!(
        metallib_store_path(Path::new("/home-fixture"), 3, "feedface"),
        PathBuf::from(
            "/home-fixture/Library/Caches/Astronomical/native-builds/v3/entries/feedface/share/mlx/mlx.metallib"
        )
    );
}

#[test]
fn should_parse_app_and_instance_commands_and_reject_invalid_invocations() {
    assert_eq!(
        parse_app_command(&arguments(&["dev"])),
        Ok(AppCommand::Dev(DevOpenPlacement::InFront))
    );
    assert_eq!(
        parse_app_command(&arguments(&["dev", "--background"])),
        Ok(AppCommand::Dev(DevOpenPlacement::InBackground))
    );
    assert_eq!(
        parse_app_command(&arguments(&["info-plist", "--channel", "stable"])),
        Ok(AppCommand::InfoPlist(
            Channel::Stable,
            PlistSubject::MainApplication
        ))
    );
    assert_eq!(
        parse_app_command(&arguments(&[
            "info-plist",
            "--channel",
            "development",
            "--agent"
        ])),
        Ok(AppCommand::InfoPlist(
            Channel::Development,
            PlistSubject::Agent
        ))
    );
    assert_eq!(
        parse_app_command(&arguments(&["instance", "status"])),
        Ok(AppCommand::Instance(InstanceAction::Status))
    );
    assert_eq!(
        parse_app_command(&arguments(&["instance", "restart"])),
        Ok(AppCommand::Instance(InstanceAction::Restart))
    );
    assert_eq!(
        InstanceAction::from_action_name("start"),
        Ok(InstanceAction::Start)
    );
    assert_eq!(
        InstanceAction::from_action_name("stop"),
        Ok(InstanceAction::Stop)
    );

    // `app dev` takes no channel selection, unknown flags, or duplicate placement flags.
    for rejected_command in [
        &[][..],
        &["dev", "--background", "--background"],
        &["dev", "--front"],
        &["dev", "--release"],
        &["dev", "--channel", "stable"],
        &["info-plist", "--channel"],
        &["info-plist", "--channel", "beta"],
        &["info-plist", "--channel", "stable", "--helper"],
        &["instance"],
        &["instance", "kill"],
    ] {
        assert!(
            parse_app_command(&arguments(rejected_command)).is_err(),
            "{rejected_command:?}"
        );
    }
}

/// `.build/release` is the only output path both SwiftPM build systems
/// provide; `out/Products` exists only under swiftbuild, so a native-build
/// runner (the CI image's Swift) would miss any input read from there.
#[test]
fn should_resolve_pipeline_staging_paths_and_swift_release_bundle_inputs() {
    let pipeline_paths = DevPipelinePaths::for_profile(
        Path::new("/repository"),
        &ChannelProfile::for_channel(Channel::Development),
    );
    assert_eq!(
        pipeline_paths.bundle_path,
        PathBuf::from(
            "/repository/target/astronomical-macos-development.noindex/Astronomical Development.app"
        )
    );
    assert!(
        pipeline_paths
            .staging_bundle_path
            .starts_with("/repository/target/astronomical-macos-development.noindex/.staging")
    );
    assert_eq!(
        pipeline_paths.step_timings_and_icons_directory,
        PathBuf::from("/repository/target/app-dev-cache")
    );

    let swift_build_directory = Path::new("/absent-repo/apps/astronomical-menu/.build");
    for channel in [Channel::Development, Channel::Stable, Channel::AppStore] {
        let bundle_inputs = BundleInputs::for_repository(
            Path::new("/absent-repo"),
            &ChannelProfile::for_channel(channel),
            Path::new("/absent-repo/target/release"),
            PathBuf::from("/absent-repo/mlx.metallib"),
            PathBuf::from("/absent-repo/icon.icns"),
        );
        let missing_paths = missing_inputs(&bundle_inputs);
        assert_eq!(missing_paths.len(), bundle_inputs.every_source_path().len());
        assert!(missing_paths.contains(&PathBuf::from("/absent-repo/mlx.metallib")));
        for source_path in bundle_inputs.every_source_path() {
            assert!(!source_path.to_string_lossy().contains("out/Products"));
            if let Ok(path_inside_swift_build) = source_path.strip_prefix(swift_build_directory) {
                assert!(
                    path_inside_swift_build.starts_with("release")
                        || path_inside_swift_build.starts_with("checkouts")
                );
            }
        }
    }
}

#[test]
fn should_build_swift_product_commands_with_sdk_and_dev_open_arguments() {
    let swift_command = swift_product_build_command(
        Path::new("/repository"),
        "astronomical-app-app-store",
        "/Applications/Xcode Beta.app/SDKs/MacOSX.sdk",
    );
    assert_eq!(swift_command.get_program(), "swift");
    assert_eq!(
        command_arguments(&swift_command),
        vec![
            "build",
            "--configuration",
            "release",
            "--package-path",
            "/repository/apps/astronomical-menu",
            "--product",
            "astronomical-app-app-store",
            "-Xswiftc",
            "-warnings-as-errors",
            "-Xswiftc",
            "-Xclang-linker",
            "-Xswiftc",
            "-isysroot",
            "-Xswiftc",
            "-Xclang-linker",
            "-Xswiftc",
            "/Applications/Xcode Beta.app/SDKs/MacOSX.sdk",
        ]
    );

    // `open -g` launches inactive, and `--launch-in-background` stops the app from raising itself.
    let bundle_path = Path::new("/builds/Astronomical Development.app");
    assert_eq!(
        open_bundle_arguments(bundle_path, DevOpenPlacement::InFront),
        vec![OsString::from(bundle_path)]
    );
    assert_eq!(
        open_bundle_arguments(bundle_path, DevOpenPlacement::InBackground),
        vec![
            OsString::from("-g"),
            OsString::from(bundle_path),
            OsString::from("--args"),
            OsString::from("--launch-in-background"),
        ]
    );
}

#[test]
fn should_format_development_instance_status_lines_across_matching_stale_and_sparse_daemons() {
    let matching_lines =
        status_report_lines(&fixture_status_document("49af41bd9bba"), "49af41bd9bba0000");
    assert_eq!(matching_lines[0], "Development instance: ready (idle)");
    assert_eq!(matching_lines[1], "  model:             qwen-fixture  [-]");
    assert_eq!(
        matching_lines[2],
        "  memory ceiling:    34.00 GB effective of 40.00 GB (configured 34)"
    );
    assert_eq!(
        matching_lines[3],
        "  session:           2 requests · 812 tok/s prefill · 42 tok/s decode"
    );
    assert_eq!(
        matching_lines[4],
        "  build: 49af41bd9bba (matches HEAD; dirty true)"
    );

    let stale_lines =
        status_report_lines(&fixture_status_document("0123456789ab"), "49af41bd9bba0000");
    assert!(stale_lines[4].starts_with("  WARNING: built from 0123456789ab"));
    assert!(stale_lines[4].ends_with("rebuild with: cargo xtask app dev"));

    let sparse_lines = status_report_lines(&serde_json::json!({}), "49af41bd9bba");
    assert_eq!(sparse_lines[0], "Development instance: - (-)");
    assert_eq!(
        sparse_lines[2],
        "  memory ceiling:    - effective of - (configured -)"
    );
    assert_eq!(sparse_lines[4], "  build: unknown");
}
