//! `astronomical launch copilot`: GitHub Copilot CLI started on a local chat
//! model through process-scoped provider variables, against a stub daemon
//! and a fake `copilot` script. The real Copilot CLI never runs here.

use std::{
    ffi::OsString,
    path::{Path, PathBuf},
};

use astronomical_cli::{
    LaunchError,
    verbs::launch::copilot_config::{
        COPILOT_MODEL_VARIABLE, COPILOT_OVERRIDING_VARIABLES, COPILOT_PROVIDER_BASE_URL_VARIABLE,
        COPILOT_PROVIDER_MAX_OUTPUT_TOKENS_VARIABLE, COPILOT_PROVIDER_MAX_PROMPT_TOKENS_VARIABLE,
        COPILOT_PROVIDER_VISION_VARIABLE, COPILOT_PROVIDER_WIRE_API_VARIABLE,
    },
};
use tempfile::TempDir;

use super::launch_session_fixtures::{
    install_fake_harness, path_value_of, prepare_session, removes_inherited_variable,
};
use crate::integration::support::stub_loopback_http::{
    StubAstronomical, chat_completions_only_model_json, chat_models_json, ready_status_json,
};

/// What the daemon advertises for a picture-reading chat model beside an
/// image model, which no coding harness can drive.
fn library_with_limits_json() -> String {
    r#"{"object":"list","data":[
        {"id":"library-image-model","object":"model","owned_by":"astronomical","supported_endpoints":["/v1/images/generations"],"output_modalities":["image"]},
        {"id":"library-chat-model","object":"model","owned_by":"astronomical","supported_endpoints":["/v1/chat/completions","/v1/responses","/v1/messages"],"input_modalities":["text","image"],"output_modalities":["text"],"context_window":262144,"max_input_tokens":262143,"max_output_tokens":65535}
    ]}"#
    .to_owned()
}

/// The fake Copilot CLI prints what the real one would read from its
/// environment, and the arguments it was given.
fn install_fake_copilot(parent_directory: &Path) -> PathBuf {
    install_fake_harness(
        parent_directory,
        "copilot",
        "#!/bin/sh\necho \"base=$COPILOT_PROVIDER_BASE_URL model=$COPILOT_MODEL wire=$COPILOT_PROVIDER_WIRE_API arguments=$*\"\n",
    )
}

#[test]
fn should_fail_with_the_install_hint_when_copilot_is_missing() {
    let launch_error = prepare_session(
        Some("copilot"),
        None,
        "127.0.0.1:1".parse().expect("unused port"),
        OsString::from("/tmp/astronomical-missing-copilot-path"),
        false,
        "",
    )
    .expect_err("missing Copilot CLI");

    assert!(matches!(launch_error, LaunchError::CopilotMissing));
    assert_eq!(
        launch_error.to_string(),
        "Install GitHub Copilot CLI: npm install -g @github/copilot"
    );
}

#[test]
fn should_refuse_when_astronomical_is_not_running() {
    let temporary_directory = TempDir::new().expect("temp dir");
    install_fake_copilot(temporary_directory.path());

    let launch_error = prepare_session(
        Some("copilot"),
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
fn should_not_offer_a_model_that_cannot_serve_the_responses_protocol() {
    let temporary_directory = TempDir::new().expect("temp dir");
    install_fake_copilot(temporary_directory.path());
    let stub_server = StubAstronomical::spawn(
        ready_status_json(),
        &chat_completions_only_model_json("chat-completions-only-model"),
    );

    let launch_error = prepare_session(
        Some("copilot"),
        None,
        stub_server.bind_address,
        path_value_of(&temporary_directory),
        false,
        "",
    )
    .expect_err("a Chat Completions-only model cannot drive Copilot over Responses");

    assert!(matches!(launch_error, LaunchError::NoChatModels));
}

#[test]
fn should_start_copilot_on_the_local_chat_model_with_its_limits() {
    let temporary_directory = TempDir::new().expect("temp dir");
    let fake_copilot = install_fake_copilot(temporary_directory.path());
    let stub_server = StubAstronomical::spawn(ready_status_json(), &library_with_limits_json());

    let (prepared_launch, _stderr_text) = prepare_session(
        Some("copilot"),
        None,
        stub_server.bind_address,
        path_value_of(&temporary_directory),
        false,
        "",
    )
    .expect("Copilot CLI launch");

    assert_eq!(prepared_launch.program, fake_copilot);
    assert_eq!(
        prepared_launch.environment_value(COPILOT_PROVIDER_BASE_URL_VARIABLE),
        Some(format!("http://{}/v1", stub_server.bind_address).as_str())
    );
    assert_eq!(
        prepared_launch.environment_value(COPILOT_MODEL_VARIABLE),
        Some("library-chat-model"),
        "the image model is not a Copilot launch target"
    );
    assert_eq!(
        prepared_launch.environment_value(COPILOT_PROVIDER_WIRE_API_VARIABLE),
        Some("responses")
    );
    assert_eq!(
        prepared_launch.environment_value(COPILOT_PROVIDER_MAX_PROMPT_TOKENS_VARIABLE),
        Some("262143")
    );
    assert_eq!(
        prepared_launch.environment_value(COPILOT_PROVIDER_MAX_OUTPUT_TOKENS_VARIABLE),
        Some("65535")
    );
    assert_eq!(
        prepared_launch.environment_value(COPILOT_PROVIDER_VISION_VARIABLE),
        Some("true")
    );
}

#[test]
fn should_hide_inherited_provider_settings_from_the_started_copilot() {
    let temporary_directory = TempDir::new().expect("temp dir");
    install_fake_copilot(temporary_directory.path());
    let stub_server = StubAstronomical::spawn(ready_status_json(), &library_with_limits_json());
    let (prepared_launch, _stderr_text) = prepare_session(
        Some("copilot"),
        None,
        stub_server.bind_address,
        path_value_of(&temporary_directory),
        false,
        "",
    )
    .expect("Copilot CLI launch");

    // The command `main` replaces itself with.
    let mut fake_copilot_command = prepared_launch.harness_command();
    let mut kept_overriding_variables = Vec::new();
    for overriding_variable in COPILOT_OVERRIDING_VARIABLES {
        if !removes_inherited_variable(&fake_copilot_command, overriding_variable) {
            kept_overriding_variables.push(overriding_variable);
        }
    }
    let command_output = fake_copilot_command
        .args(["-p", "Say hello."])
        .output()
        .expect("run fake Copilot CLI");

    assert!(
        kept_overriding_variables.is_empty(),
        "inherited provider variables reach Copilot: {kept_overriding_variables:?}"
    );
    assert!(command_output.status.success());
    let printed = String::from_utf8(command_output.stdout).expect("stdout");
    assert!(printed.contains("model=library-chat-model"), "{printed}");
    assert!(printed.contains("arguments=-p Say hello."), "{printed}");
}

#[test]
fn should_warn_about_a_narrow_window_in_copilots_name() {
    let temporary_directory = TempDir::new().expect("temp dir");
    install_fake_copilot(temporary_directory.path());
    let stub_server = StubAstronomical::spawn(
        ready_status_json(),
        &chat_models_json(&[("narrow-chat-model", 32_768)]),
    );

    let (_prepared_launch, stderr_text) = prepare_session(
        Some("copilot"),
        None,
        stub_server.bind_address,
        path_value_of(&temporary_directory),
        false,
        "",
    )
    .expect("Copilot CLI launch on a narrow model");

    assert!(
        stderr_text.contains("GitHub Copilot CLI works better with a 64k or larger context window"),
        "{stderr_text}"
    );
}
