//! Acceptance coverage for the speech-to-text HTTP journey,
//! `POST /v1/audio/transcriptions` and `/v1/models` advertisement.

use std::path::PathBuf;

use astronomical_daemon::TranscriptionExecutionError;
use axum::{
    body::{Body, to_bytes},
    http::{Method, Request, StatusCode, header},
};
use config::{DiscoveredModel, ModelCapabilities, ModelLicense, TranscriptionModelCapabilities};
use tower::ServiceExt;
use transcription_contract::TranscriptionFailure;

use crate::rest_api::discovered_model_fixtures::chat_only_model;
use crate::support::ScriptedExecutor;

const WHISPER_BASE_ID: &str = "whisper-base";
const WHISPER_TURBO_ID: &str = "whisper-large-v3-turbo";
const MULTIPART_BOUNDARY: &str = "astro-whisper-test-boundary";

fn transcription_model(model_id: &str) -> DiscoveredModel {
    DiscoveredModel {
        model_id: model_id.to_owned(),
        provider_model_id: Some(format!("openai/{model_id}")),
        model_family: config::WHISPER_MODEL_FAMILY,
        revision: "fixture-revision".to_owned(),
        model_directory: PathBuf::from("fixtures/models/whisper"),
        capabilities: ModelCapabilities::Transcription(TranscriptionModelCapabilities {
            model_family: config::WHISPER_MODEL_FAMILY,
            is_multilingual: true,
        }),
        license: Some(ModelLicense::Apache20),
        model_size_bytes: 292_890_192,
    }
}

fn minimal_wav_bytes() -> Vec<u8> {
    let mut wav_bytes = Vec::with_capacity(48);
    wav_bytes.extend_from_slice(b"RIFF");
    wav_bytes.extend_from_slice(&40u32.to_le_bytes());
    wav_bytes.extend_from_slice(b"WAVE");
    wav_bytes.extend_from_slice(b"fmt ");
    wav_bytes.extend_from_slice(&16u32.to_le_bytes());
    wav_bytes.extend_from_slice(&1u16.to_le_bytes());
    wav_bytes.extend_from_slice(&1u16.to_le_bytes());
    wav_bytes.extend_from_slice(&16_000u32.to_le_bytes());
    wav_bytes.extend_from_slice(&32_000u32.to_le_bytes());
    wav_bytes.extend_from_slice(&2u16.to_le_bytes());
    wav_bytes.extend_from_slice(&16u16.to_le_bytes());
    wav_bytes.extend_from_slice(b"data");
    wav_bytes.extend_from_slice(&4u32.to_le_bytes());
    wav_bytes.extend_from_slice(&[0x00, 0x00, 0x00, 0x00]);
    wav_bytes
}

fn build_multipart_body(fields: &[(&str, &str)], audio_bytes: Option<&[u8]>) -> Vec<u8> {
    let mut body_bytes = Vec::new();
    for (field_name, field_value) in fields {
        body_bytes.extend_from_slice(format!("--{MULTIPART_BOUNDARY}\r\n").as_bytes());
        body_bytes.extend_from_slice(
            format!("Content-Disposition: form-data; name=\"{field_name}\"\r\n\r\n").as_bytes(),
        );
        body_bytes.extend_from_slice(field_value.as_bytes());
        body_bytes.extend_from_slice(b"\r\n");
    }
    if let Some(audio_payload) = audio_bytes {
        body_bytes.extend_from_slice(format!("--{MULTIPART_BOUNDARY}\r\n").as_bytes());
        body_bytes.extend_from_slice(
            b"Content-Disposition: form-data; name=\"file\"; filename=\"dictation.wav\"\r\n",
        );
        body_bytes.extend_from_slice(b"Content-Type: audio/wav\r\n\r\n");
        body_bytes.extend_from_slice(audio_payload);
        body_bytes.extend_from_slice(b"\r\n");
    }
    body_bytes.extend_from_slice(format!("--{MULTIPART_BOUNDARY}--\r\n").as_bytes());
    body_bytes
}

fn multipart_transcription_request(body_bytes: Vec<u8>) -> Request<Body> {
    Request::builder()
        .method(Method::POST)
        .uri("/v1/audio/transcriptions")
        .header(
            header::CONTENT_TYPE,
            format!("multipart/form-data; boundary={MULTIPART_BOUNDARY}"),
        )
        .body(Body::from(body_bytes))
        .expect("multipart transcription request should build")
}

async fn response_json(response: axum::response::Response) -> serde_json::Value {
    let body_bytes = to_bytes(response.into_body(), 64 * 1024)
        .await
        .expect("bounded response body should be readable");
    serde_json::from_slice(&body_bytes).expect("response body should be valid JSON")
}

// Positive: with one transcription model installed and `model` omitted,
// the endpoint resolves it automatically and returns OpenAI JSON + metadata headers.
#[tokio::test]
async fn should_transcribe_audio_as_json_with_the_only_installed_model() {
    let executor = ScriptedExecutor::ready(Vec::new());
    let received_commands = executor.received_transcription_commands();
    let application = astronomical_daemon::build_application_with_discovered_models(
        executor,
        vec![transcription_model(WHISPER_BASE_ID)],
    );
    let request_body = build_multipart_body(&[("language", "en")], Some(&minimal_wav_bytes()));

    let response = application
        .oneshot(multipart_transcription_request(request_body))
        .await
        .expect("application should answer");

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()["x-astronomical-language"], "en");
    assert_eq!(
        response.headers()["x-astronomical-duration-seconds"],
        "2.500"
    );
    let response_document = response_json(response).await;
    assert_eq!(
        response_document,
        serde_json::json!({ "text": "Astronomical runs locally on your Mac." })
    );
    let recorded_commands = received_commands
        .lock()
        .expect("transcription command log should remain available");
    assert_eq!(recorded_commands.len(), 1);
    assert_eq!(recorded_commands[0].model, WHISPER_BASE_ID);
    assert_eq!(recorded_commands[0].language.as_deref(), Some("en"));
}

fn transcription_app(discovered_models: Vec<DiscoveredModel>) -> axum::Router {
    astronomical_daemon::build_application_with_discovered_models(
        ScriptedExecutor::ready(Vec::new()),
        discovered_models,
    )
}

// Positive: `response_format=text` returns plain UTF-8 text.
#[tokio::test]
async fn should_return_plain_text_when_text_response_format_is_requested() {
    let application = transcription_app(vec![transcription_model(WHISPER_BASE_ID)]);
    let request_body = build_multipart_body(
        &[("model", WHISPER_BASE_ID), ("response_format", "text")],
        Some(&minimal_wav_bytes()),
    );

    let response = application
        .oneshot(multipart_transcription_request(request_body))
        .await
        .expect("application should answer");

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers()["content-type"],
        "text/plain; charset=utf-8"
    );
    let text_body = to_bytes(response.into_body(), 64 * 1024)
        .await
        .expect("plain text response should be readable");
    assert_eq!(
        std::str::from_utf8(&text_body).expect("response should be UTF-8"),
        "Astronomical runs locally on your Mac."
    );
}

// Positive: `/v1/models` advertises `/v1/audio/transcriptions` for Whisper models.
#[tokio::test]
async fn should_advertise_audio_transcriptions_endpoint_on_v1_models() {
    let application = transcription_app(vec![transcription_model(WHISPER_BASE_ID)]);

    let response = application
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/v1/models")
                .body(Body::empty())
                .expect("models request should build"),
        )
        .await
        .expect("application should answer");

    assert_eq!(response.status(), StatusCode::OK);
    let models_document = response_json(response).await;
    let listed_model = &models_document["data"][0];
    assert_eq!(listed_model["id"], WHISPER_BASE_ID);
    assert_eq!(
        listed_model["supported_endpoints"],
        serde_json::json!(["/v1/audio/transcriptions"])
    );
}

// Negative: when no transcription model is installed, returns 404 with a stable code
// so Thin Talk can offer a one-click install flow.
#[tokio::test]
async fn should_return_not_found_when_no_transcription_model_is_installed() {
    let application = transcription_app(vec![chat_only_model()]);
    let request_body = build_multipart_body(&[], Some(&minimal_wav_bytes()));

    let response = application
        .oneshot(multipart_transcription_request(request_body))
        .await
        .expect("application should answer");

    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let error_document = response_json(response).await;
    assert_eq!(
        error_document["error"]["code"],
        "transcription_model_not_installed"
    );
}

// Negative: naming a non-transcription model returns HTTP 400.
#[tokio::test]
async fn should_reject_non_transcription_model_with_bad_request() {
    let application = transcription_app(vec![
        chat_only_model(),
        transcription_model(WHISPER_BASE_ID),
    ]);
    let request_body =
        build_multipart_body(&[("model", "chat-only-model")], Some(&minimal_wav_bytes()));

    let response = application
        .oneshot(multipart_transcription_request(request_body))
        .await
        .expect("application should answer");

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let error_document = response_json(response).await;
    assert_eq!(
        error_document["error"]["code"],
        "model_not_transcription_capable"
    );
}

// Negative: missing audio file part returns HTTP 400.
#[tokio::test]
async fn should_reject_multipart_request_missing_audio_file() {
    let application = transcription_app(vec![transcription_model(WHISPER_BASE_ID)]);
    let request_body = build_multipart_body(&[("model", WHISPER_BASE_ID)], None);

    let response = application
        .oneshot(multipart_transcription_request(request_body))
        .await
        .expect("application should answer");

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let error_document = response_json(response).await;
    assert_eq!(error_document["error"]["code"], "invalid_request");
}

// Edge: when multiple non-default transcription models are installed and `model` is omitted,
// requires explicit model selection.
#[tokio::test]
async fn should_require_explicit_model_when_multiple_non_default_transcription_models_are_installed()
 {
    let application = transcription_app(vec![
        transcription_model("whisper-small"),
        transcription_model(WHISPER_TURBO_ID),
    ]);
    let request_body = build_multipart_body(&[], Some(&minimal_wav_bytes()));

    let response = application
        .oneshot(multipart_transcription_request(request_body))
        .await
        .expect("application should answer");

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let error_document = response_json(response).await;
    assert_eq!(error_document["error"]["code"], "model_required");
}

// Positive: when whisper-base and another transcription model are installed and `model` is omitted,
// resolves to the built-in default whisper-base.
#[tokio::test]
async fn should_pick_builtin_default_whisper_base_when_multiple_models_include_it() {
    let executor = ScriptedExecutor::ready(Vec::new());
    let received_commands = executor.received_transcription_commands();
    let application = astronomical_daemon::build_application_with_discovered_models(
        executor,
        vec![
            transcription_model(WHISPER_BASE_ID),
            transcription_model(WHISPER_TURBO_ID),
        ],
    );
    let request_body = build_multipart_body(&[], Some(&minimal_wav_bytes()));

    let response = application
        .oneshot(multipart_transcription_request(request_body))
        .await
        .expect("application should answer");

    assert_eq!(response.status(), StatusCode::OK);
    let recorded_commands = received_commands
        .lock()
        .expect("transcription command log should remain available");
    assert_eq!(recorded_commands[0].model, WHISPER_BASE_ID);
}

// Negative: worker-reported invalid request failure maps cleanly to HTTP 400.
#[tokio::test]
async fn should_map_worker_invalid_request_failure_to_bad_request() {
    let mut executor = ScriptedExecutor::ready(Vec::new());
    executor.transcription_outcome = Err(TranscriptionExecutionError::WorkerFailure(
        TranscriptionFailure::invalid_request("audio payload is not a valid WAV"),
    ));
    let application = astronomical_daemon::build_application_with_discovered_models(
        executor,
        vec![transcription_model(WHISPER_BASE_ID)],
    );
    let request_body = build_multipart_body(&[], Some(&minimal_wav_bytes()));

    let response = application
        .oneshot(multipart_transcription_request(request_body))
        .await
        .expect("application should answer");

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let error_document = response_json(response).await;
    assert_eq!(error_document["error"]["code"], "invalid_request");
}

// Positive: `GET /v1/models` advertises a ready Whisper worker even when
// `discovered_models` is empty (regression guard against `..` destructuring bug).
#[tokio::test]
async fn should_advertise_ready_transcription_worker_on_v1_models_without_discovered_models() {
    let mut executor = ScriptedExecutor::ready(Vec::new());
    executor.health_snapshot.ready_model_id = Some(WHISPER_BASE_ID.to_owned());
    executor.health_snapshot.ready_model_capabilities = Some(
        ipc_protocol::WorkerModelCapabilities::transcription(
            ipc_protocol::WorkerTranscriptionCapabilities {
                is_multilingual: true,
            },
        ),
    );
    let application = astronomical_daemon::build_application_with_discovered_models(
        executor,
        Vec::new(),
    );

    let response = application
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/v1/models")
                .body(Body::empty())
                .expect("models request should build"),
        )
        .await
        .expect("application should answer");

    assert_eq!(response.status(), StatusCode::OK);
    let models_document = response_json(response).await;
    assert_eq!(models_document["data"][0]["id"], WHISPER_BASE_ID);
    assert_eq!(
        models_document["data"][0]["supported_endpoints"],
        serde_json::json!(["/v1/audio/transcriptions"])
    );
}

// Negative: worker `FatalExecution` returns a generic safe HTTP 500 body and
// never leaks raw internal paths or runtime diagnostics to the client.
#[tokio::test]
async fn should_return_generic_safe_error_on_worker_fatal_transcription_failure() {
    let mut executor = ScriptedExecutor::ready(Vec::new());
    executor.transcription_outcome = Err(TranscriptionExecutionError::WorkerFailure(
        TranscriptionFailure::fatal_execution("/private/local/path/model.safetensors: EACCES"),
    ));
    let application = astronomical_daemon::build_application_with_discovered_models(
        executor,
        vec![transcription_model(WHISPER_BASE_ID)],
    );
    let request_body = build_multipart_body(&[], Some(&minimal_wav_bytes()));

    let response = application
        .oneshot(multipart_transcription_request(request_body))
        .await
        .expect("application should answer");

    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let error_document = response_json(response).await;
    assert_eq!(error_document["error"]["code"], "transcription_failed");
    let message = error_document["error"]["message"]
        .as_str()
        .expect("error message should be text");
    assert!(!message.contains("/private/local/path"));
    assert!(!message.contains("EACCES"));
}
