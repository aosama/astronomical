//! `astronomical launch pi`: Pi started on a local chat model through a
//! provider extension loaded for the one session, against a stub daemon and
//! a fake `pi` script. The real Pi never runs here.

use std::{
    ffi::OsString,
    path::{Path, PathBuf},
};

use astronomical_cli::{
    LaunchArguments, LaunchError, verbs::launch::pi_config::ASTRONOMICAL_PI_PROVIDER_VARIABLE,
};
use tempfile::TempDir;

use super::launch_session_fixtures::{
    install_fake_harness, path_value_of, prepare_session, prepare_session_with_arguments,
};
use crate::integration::support::stub_loopback_http::{
    StubAstronomical, image_model_json, mixed_library_json, ready_status_json,
};

/// The fake Pi prints the arguments it was given and whether the provider
/// settings reached it.
fn install_fake_pi(parent_directory: &Path) -> PathBuf {
    install_fake_harness(
        parent_directory,
        "pi",
        "#!/bin/sh\n[ -n \"$ASTRONOMICAL_PI_PROVIDER\" ] && echo provider-settings-present\necho \"arguments=$*\"\n",
    )
}

/// Removes the provider extension folder a successful launch writes, which
/// the real launch leaves for the operating system to reap.
fn remove_provider_extension_folder(extension_path: &Path) {
    let extension_folder = extension_path.parent().expect("the extension folder");
    std::fs::remove_dir_all(extension_folder).expect("remove the extension folder");
}

fn pi_launch_arguments(harness_arguments: Vec<OsString>) -> LaunchArguments {
    LaunchArguments {
        tool_slug: Some("pi".to_owned()),
        model_id: None,
        harness_arguments,
    }
}

#[test]
fn should_fail_with_the_install_hint_when_pi_is_missing() {
    let launch_error = prepare_session(
        Some("pi"),
        None,
        "127.0.0.1:1".parse().expect("unused port"),
        OsString::from("/tmp/astronomical-missing-pi-path"),
        false,
        "",
    )
    .expect_err("missing Pi");

    assert!(matches!(launch_error, LaunchError::PiMissing));
    assert_eq!(
        launch_error.to_string(),
        "Install Pi: curl -fsSL https://pi.dev/install.sh | sh"
    );
}

#[test]
fn should_refuse_when_astronomical_is_not_running() {
    let temporary_directory = TempDir::new().expect("temp dir");
    install_fake_pi(temporary_directory.path());

    let launch_error = prepare_session(
        Some("pi"),
        None,
        "127.0.0.1:1".parse().expect("unused port"),
        path_value_of(&temporary_directory),
        false,
        "",
    )
    .expect_err("no running daemon");

    assert!(matches!(launch_error, LaunchError::AstronomicalUnavailable));
}

#[test]
fn should_refuse_a_library_with_no_chat_model() {
    let temporary_directory = TempDir::new().expect("temp dir");
    install_fake_pi(temporary_directory.path());
    let stub_server = StubAstronomical::spawn(
        ready_status_json(),
        &image_model_json("library-image-model"),
    );

    let launch_error = prepare_session(
        Some("pi"),
        None,
        stub_server.bind_address,
        path_value_of(&temporary_directory),
        false,
        "",
    )
    .expect_err("an image model cannot drive Pi");

    assert!(matches!(launch_error, LaunchError::NoChatModels));
}

#[test]
fn should_start_pi_with_the_provider_extension_on_the_local_chat_model() {
    let temporary_directory = TempDir::new().expect("temp dir");
    let fake_pi = install_fake_pi(temporary_directory.path());
    // An image, a chat and an embedding model: only the chat model can drive
    // Pi, so the launch picks it without asking.
    let stub_server = StubAstronomical::spawn(ready_status_json(), &mixed_library_json());

    let (prepared_launch, _stderr_text) = prepare_session(
        Some("pi"),
        None,
        stub_server.bind_address,
        path_value_of(&temporary_directory),
        false,
        "",
    )
    .expect("Pi launch");

    assert_eq!(prepared_launch.program, fake_pi);
    let provider_settings: serde_json::Value = serde_json::from_str(
        prepared_launch
            .environment_value(ASTRONOMICAL_PI_PROVIDER_VARIABLE)
            .expect("the provider settings"),
    )
    .expect("provider settings JSON");
    assert_eq!(
        provider_settings["config"]["baseUrl"],
        format!("http://{}/v1", stub_server.bind_address)
    );
    assert_eq!(
        provider_settings["config"]["models"][0]["id"],
        "library-chat-model"
    );
    let extension_path = PathBuf::from(&prepared_launch.arguments[1]);
    assert_eq!(prepared_launch.arguments[0], "--extension");
    assert!(extension_path.is_file(), "the extension file is written");
    remove_provider_extension_folder(&extension_path);
}

#[test]
fn should_put_the_persons_arguments_after_the_launchs_own() {
    let temporary_directory = TempDir::new().expect("temp dir");
    install_fake_pi(temporary_directory.path());
    let stub_server = StubAstronomical::spawn(ready_status_json(), &mixed_library_json());
    let (prepared_launch, _stderr_text) = prepare_session_with_arguments(
        pi_launch_arguments(vec!["-p".into(), "Say hello.".into()]),
        stub_server.bind_address,
        path_value_of(&temporary_directory),
        false,
        "",
    )
    .expect("Pi launch");

    let command_output = prepared_launch
        .harness_command()
        .output()
        .expect("run fake Pi");
    remove_provider_extension_folder(Path::new(&prepared_launch.arguments[1]));

    assert!(command_output.status.success());
    let printed = String::from_utf8(command_output.stdout).expect("stdout");
    assert!(printed.contains("provider-settings-present"), "{printed}");
    assert!(
        printed
            .contains("--provider astronomical-session --model library-chat-model -p Say hello."),
        "{printed}"
    );
}
