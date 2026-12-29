//! `cargo xtask app thin-talk`: its argument rule, its build order, the plist
//! that points the standalone chat app at the Development engine, and the
//! canvas check that refuses a build whose conversation would open blank.

use std::ffi::OsString;
use std::fs;
use std::path::Path;

use super::channel_profile::{Channel, ChannelProfile};
use super::command::{AppCommand, DevOpenPlacement, parse_app_command};
use super::thin_talk_pipeline::{
    THIN_TALK_STEP_NAMES, check_canvas_resources, missing_canvas_client_assets,
    render_thin_talk_info_plist, thin_talk_bundle_path, thin_talk_open_arguments,
    thin_talk_process_pattern,
};

fn thin_talk_step_position(step_name: &str) -> usize {
    THIN_TALK_STEP_NAMES
        .iter()
        .position(|listed_step| *listed_step == step_name)
        .unwrap_or_else(|| panic!("app thin-talk has no {step_name} step"))
}

#[test]
fn should_parse_thin_talk_commands_open_arguments_and_reject_invalid_flags() {
    assert_eq!(
        parse_app_command(&["thin-talk".to_owned()]),
        Ok(AppCommand::ThinTalk(DevOpenPlacement::InFront))
    );
    assert_eq!(
        parse_app_command(&["thin-talk".to_owned(), "--background".to_owned()]),
        Ok(AppCommand::ThinTalk(DevOpenPlacement::InBackground))
    );

    for refused_argument in ["--channel", "stable", "--front"] {
        let refusal = parse_app_command(&["thin-talk".to_owned(), refused_argument.to_owned()])
            .expect_err("extra thin-talk flag must be refused");
        assert!(
            refusal.contains("takes only --background"),
            "{refused_argument}: {refusal}"
        );
    }
    assert!(parse_app_command(&["thin-talks".to_owned()]).is_err());

    let bundle_path = Path::new("/checkout/Thin Talk Development.app");
    assert_eq!(
        thin_talk_open_arguments(bundle_path, DevOpenPlacement::InFront),
        vec![OsString::from(bundle_path)]
    );
    assert_eq!(
        thin_talk_open_arguments(bundle_path, DevOpenPlacement::InBackground),
        vec![OsString::from("-g"), OsString::from(bundle_path)]
    );
}

#[test]
fn should_render_development_info_plist_and_order_unique_pipeline_steps_and_paths() {
    let plist_text =
        render_thin_talk_info_plist(&ChannelProfile::for_channel(Channel::Development));
    for expected_entry in [
        "<key>AstronomicalChannel</key><string>development</string>",
        "<key>AstronomicalDaemonPort</key><integer>6733</integer>",
        "<key>AstronomicalStateDirectoryName</key><string>.astronomical-dev</string>",
        "<key>CFBundleName</key><string>Thin Talk Development</string>",
        "<key>CFBundleExecutable</key><string>ThinTalk</string>",
        "<key>CFBundleIdentifier</key><string>dev.astronomical.thin-talk.development</string>",
        "<key>CFBundleIconFile</key><string>Astronomical.icns</string>",
        "<key>NSMicrophoneUsageDescription</key><string>",
    ] {
        assert!(plist_text.contains(expected_entry), "{expected_entry}");
    }
    assert!(plist_text.starts_with("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"));
    assert!(plist_text.ends_with("</dict>\n</plist>\n"));

    assert_eq!(thin_talk_step_position("thin-talk-web"), 0);
    assert!(thin_talk_step_position("thin-talk-web") < thin_talk_step_position("swift-build"));
    for (step_index, step_name) in THIN_TALK_STEP_NAMES.iter().enumerate() {
        assert!(
            !THIN_TALK_STEP_NAMES[step_index + 1..].contains(step_name),
            "{step_name} is listed twice"
        );
    }

    assert_eq!(
        thin_talk_bundle_path(Path::new("/checkout")),
        Path::new("/checkout/target/thin-talk-development.noindex/Thin Talk Development.app")
    );
    assert_eq!(
        thin_talk_process_pattern(),
        "/thin-talk-development.noindex/Thin Talk Development.app/Contents/MacOS/ThinTalk"
    );
}

#[test]
fn should_validate_built_canvas_assets_and_report_missing_or_empty_resources() {
    let canvas_web_directory = tempfile::tempdir().expect("a canvas folder should be creatable");
    assert_eq!(
        missing_canvas_client_assets(canvas_web_directory.path()),
        vec!["bundle.js", "bundle.css"]
    );

    fs::write(canvas_web_directory.path().join("bundle.js"), "").expect("bundle.js writes");
    fs::write(canvas_web_directory.path().join("bundle.css"), "body{}").expect("bundle.css writes");
    assert_eq!(
        missing_canvas_client_assets(canvas_web_directory.path()),
        vec!["bundle.js"]
    );

    fs::write(canvas_web_directory.path().join("bundle.js"), "x=1").expect("bundle.js updates");
    assert!(missing_canvas_client_assets(canvas_web_directory.path()).is_empty());

    let missing_bundle_refusal =
        check_canvas_resources(&canvas_web_directory.path().join("Missing.bundle"))
            .expect_err("a missing resource bundle must be refused");
    assert!(missing_bundle_refusal.contains("canvas resources are unavailable"));

    let resource_bundle = tempfile::tempdir().expect("a resource bundle should be creatable");
    fs::create_dir_all(resource_bundle.path().join("Contents/Resources/web"))
        .expect("the web folder should be creatable");
    let unbuilt_refusal = check_canvas_resources(resource_bundle.path())
        .expect_err("an unbuilt web client must be refused");
    assert!(unbuilt_refusal.starts_with("bundle.js and bundle.css missing"));
    assert!(unbuilt_refusal.contains("npm install && npm run build"));
}
