//! The `astronomical respond` one-shot journey: prompt in, streamed answer
//! out, process exits. The daemon side is a stub speaking the real framed
//! protocol over a real unix socket. The structured-output journeys for
//! `--schema` live in the `schema` child module.

mod daemon_wait_support;
mod model_load;
mod request_progress;
mod respond_dependency_fixtures;
mod schema;

use astronomical_cli::RespondError;
use ipc_protocol::{ChatImageInput, ChatMessage};
use tokio::time::timeout;

use self::respond_dependency_fixtures::{
    resident_default_stub_config, respond_dependencies, run_respond_against_stub,
    run_respond_in_directory,
};
use crate::integration::support::environment::{
    SOCKET_FILE_NAME, TEST_TIMEOUT, fresh_test_directory, respond_arguments, respond_arguments_with,
};
use crate::integration::support::stub_daemon::{
    StubCatalogEntry, StubDaemonConfig, StubInstalledModel, stub_download_job,
};

#[tokio::test]
async fn should_report_a_missing_daemon_as_not_running() {
    let test_directory = fresh_test_directory("respond", "not-running");
    let missing_socket_path = test_directory.join(SOCKET_FILE_NAME);
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let mut respond_dependencies =
        respond_dependencies(vec![missing_socket_path.clone()], &mut stdout, &mut stderr);

    let respond_outcome = timeout(
        TEST_TIMEOUT,
        astronomical_cli::run_respond(
            &respond_arguments("Say hello", None, false),
            &mut respond_dependencies,
        ),
    )
    .await
    .expect("the respond journey should finish inside the test timeout");
    assert!(
        matches!(respond_outcome, Err(RespondError::DaemonNotRunning { .. })),
        "a missing socket must surface as the not-running error: {respond_outcome:?}"
    );
    assert!(
        format!("{respond_outcome:?}").contains("Astronomical (development channel) isn't running"),
        "the not-running error should name the channel the CLI is bound to: {respond_outcome:?}"
    );
    assert!(
        format!("{respond_outcome:?}").contains(missing_socket_path.to_string_lossy().as_ref()),
        "the not-running error should name the socket it probed: {respond_outcome:?}"
    );
    let _ = std::fs::remove_dir_all(&test_directory);
}

#[tokio::test]
async fn should_stream_generated_text_to_stdout() {
    let capture = run_respond_against_stub(
        "stream-text",
        resident_default_stub_config(),
        &respond_arguments("Say hello", None, false),
    )
    .await;
    capture
        .outcome
        .expect("the respond journey should complete against the stub daemon");
    assert_eq!(
        capture.stdout, "Hello world",
        "the streamed fragments should appear on stdout in order"
    );
}

#[tokio::test]
async fn should_print_the_finished_answer_once_with_no_stream() {
    let capture = run_respond_against_stub(
        "no-stream",
        resident_default_stub_config(),
        &respond_arguments("Say hello", None, true),
    )
    .await;
    capture
        .outcome
        .expect("the respond journey should complete against the stub daemon");
    assert_eq!(
        capture.stdout, "Hello world",
        "--no-stream should print the finished answer exactly once"
    );
}

#[tokio::test]
async fn should_fail_when_the_requested_model_is_unknown() {
    let capture = run_respond_against_stub(
        "unknown-model",
        StubDaemonConfig {
            installed_models: vec![StubInstalledModel::chat("test/other-model", true)],
            ..Default::default()
        },
        &respond_arguments("Say hello", Some("test/wanted-model"), false),
    )
    .await;
    assert!(
        matches!(
            &capture.outcome,
            Err(RespondError::ModelUnavailable { reason })
                if reason.contains("test/wanted-model")
        ),
        "requesting a model the machine cannot serve must fail with the model id: {:?}",
        capture.outcome
    );
    let rendered_outcome = format!("{:?}", capture.outcome);
    assert!(
        rendered_outcome.contains("did you mean: test/other-model"),
        "the rejection should list the near match the machine actually has: {rendered_outcome}"
    );
}

#[tokio::test]
async fn should_auto_load_the_builtin_default_when_nothing_is_resident() {
    let capture = run_respond_against_stub(
        "auto-load-default",
        StubDaemonConfig {
            catalog_entries: vec![StubCatalogEntry::chat(
                "mlx-community/Qwen3.5-2B-4bit",
                "Qwen3.5-2B-4bit",
                true,
            )],
            chat_fragments: vec!["Loaded".to_owned(), " fine".to_owned()],
            ..Default::default()
        },
        &respond_arguments("Say hello", None, false),
    )
    .await;
    capture
        .outcome
        .expect("a cold daemon with the built-in default on disk must serve the request");
    assert_eq!(
        capture.stdout, "Loaded fine",
        "the daemon loads the resident model itself; the CLI just streams"
    );
}

#[tokio::test]
async fn should_download_a_missing_model_before_streaming() {
    let missing_entry = StubCatalogEntry::chat("test/downloaded-model", "downloaded-model", false);
    let ready_entry = StubCatalogEntry::chat("test/downloaded-model", "downloaded-model", true);
    let capture = run_respond_against_stub(
        "auto-download",
        StubDaemonConfig {
            catalog_entries: vec![missing_entry],
            catalog_entries_after_download: Some(vec![ready_entry]),
            download_jobs: vec![
                Some(stub_download_job(
                    "test/downloaded-model",
                    "downloading",
                    1_000_000_000,
                    2_000_000_000,
                    None,
                )),
                None,
            ],
            chat_fragments: vec!["Downloaded".to_owned()],
            ..Default::default()
        },
        &respond_arguments("Say hello", Some("test/downloaded-model"), false),
    )
    .await;
    capture
        .outcome
        .expect("an auto-download must complete before the stream");
    assert_eq!(
        capture.stdout, "Downloaded",
        "the answer must stream only after the download finished"
    );
    assert!(
        capture.stderr.contains("0.93 GB / 1.86 GB"),
        "the live progress should report binary GB to stderr: {:?}",
        capture.stderr
    );
}

#[tokio::test]
async fn should_reject_a_chat_request_for_an_embeddings_only_model_before_downloading() {
    let capture = run_respond_against_stub(
        "capmismatch",
        StubDaemonConfig {
            catalog_entries: vec![StubCatalogEntry::embeddings(
                "test/only-embeddings",
                "only-embeddings",
                false,
            )],
            ..Default::default()
        },
        &respond_arguments("Say hello", Some("test/only-embeddings"), false),
    )
    .await;
    assert!(
        matches!(
            &capture.outcome,
            Err(RespondError::ModelUnavailable { reason })
                if reason.contains("not a chat model")
        ),
        "a chat request against an embeddings-only model must fail on capability: {:?}",
        capture.outcome
    );
    assert!(
        capture.stdout.is_empty(),
        "no answer may stream on a capability rejection"
    );
    assert!(
        !capture.stderr.contains("downloading"),
        "no download may start for a capability mismatch: {:?}",
        capture.stderr
    );
}

#[tokio::test]
async fn should_send_supplied_image_bytes_to_the_daemon() {
    use std::sync::{Arc, Mutex};
    let test_directory = fresh_test_directory("respond", "with-image");
    let image_capture = Arc::new(Mutex::new(None));
    let image_path = test_directory.join("picture.png");
    std::fs::write(&image_path, b"\x89PNG\r\n\x1a\npayload-bytes")
        .expect("the fixture image should be writable");
    let mut stub_config = resident_default_stub_config();
    stub_config.image_capture = image_capture.clone();
    let mut arguments = respond_arguments("Describe this", None, false);
    arguments.images = vec![image_path];
    let capture = run_respond_in_directory(&test_directory, stub_config, &arguments).await;
    capture
        .outcome
        .expect("the respond journey should complete against the stub daemon");

    let captured_images = image_capture
        .lock()
        .expect("the image capture lock should stay live")
        .take()
        .expect("the stub daemon should have captured the image the CLI sent");
    assert_eq!(captured_images.len(), 1);
    assert_eq!(captured_images[0].mime_type, "image/png");
    assert_eq!(
        captured_images[0].decoded_bytes,
        b"\x89PNG\r\n\x1a\npayload-bytes"
    );
    let _ = std::fs::remove_dir_all(&test_directory);
}

#[tokio::test]
async fn should_send_instructions_as_the_initial_system_message() {
    use std::sync::{Arc, Mutex};
    let messages_capture = Arc::new(Mutex::new(None));
    let mut stub_config = resident_default_stub_config();
    stub_config.messages_capture = messages_capture.clone();
    let capture = run_respond_against_stub(
        "instructions",
        stub_config,
        &respond_arguments_with("Say hello", Some("Be terse"), None),
    )
    .await;
    capture
        .outcome
        .expect("the respond journey should complete against the stub daemon");

    let captured_messages = messages_capture
        .lock()
        .expect("the messages capture lock should stay live")
        .take()
        .expect("the stub daemon should have captured the messages the CLI sent");
    assert_eq!(
        captured_messages,
        vec![
            ChatMessage::System {
                content: "Be terse".to_owned(),
            },
            ChatMessage::User {
                content: "Say hello".to_owned(),
                images: vec![],
            },
        ]
    );
}

#[tokio::test]
async fn should_send_instructions_and_image_together() {
    use std::sync::{Arc, Mutex};
    let test_directory = fresh_test_directory("respond", "instr-image");
    let messages_capture = Arc::new(Mutex::new(None));
    let image_capture = Arc::new(Mutex::new(None));
    let image_path = test_directory.join("picture.png");
    std::fs::write(&image_path, b"\x89PNG\r\n\x1a\npayload-bytes")
        .expect("the fixture image should be writable");
    let mut stub_config = resident_default_stub_config();
    stub_config.messages_capture = messages_capture.clone();
    stub_config.image_capture = image_capture.clone();
    let mut arguments = respond_arguments_with("Describe this", Some("Only list the colors"), None);
    arguments.images = vec![image_path];
    let capture = run_respond_in_directory(&test_directory, stub_config, &arguments).await;
    capture
        .outcome
        .expect("the respond journey should complete against the stub daemon");

    let captured_messages = messages_capture
        .lock()
        .expect("the messages capture lock should stay live")
        .take()
        .expect("the stub daemon should have captured the messages the CLI sent");
    assert!(matches!(
        captured_messages.first(),
        Some(ChatMessage::System { .. })
    ));
    assert!(matches!(
        captured_messages.last(),
        Some(ChatMessage::User { .. })
    ));
    let captured_images = image_capture
        .lock()
        .expect("the image capture lock should stay live")
        .take();
    assert_eq!(
        captured_images,
        Some(vec![ChatImageInput {
            mime_type: "image/png".to_owned(),
            decoded_bytes: b"\x89PNG\r\n\x1a\npayload-bytes".to_vec(),
        }])
    );
    let _ = std::fs::remove_dir_all(&test_directory);
}

#[tokio::test]
async fn should_send_the_thinking_budget_in_the_generation_settings() {
    use std::sync::{Arc, Mutex};
    let settings_capture = Arc::new(Mutex::new(None));
    let mut stub_config = resident_default_stub_config();
    stub_config.settings_capture = settings_capture.clone();
    let capture = run_respond_against_stub(
        "thinking-budget",
        stub_config,
        &respond_arguments_with("Say hello", None, Some(512)),
    )
    .await;
    capture
        .outcome
        .expect("the respond journey should complete against the stub daemon");

    let captured_settings = settings_capture
        .lock()
        .expect("the settings capture lock should stay live")
        .take()
        .expect("the stub daemon should have captured the settings the CLI sent");
    assert_eq!(captured_settings.thinking_budget, Some(512));
    assert_eq!(captured_settings.max_output_tokens, None);
}
