//! Wire-codec round trips for the ephemeral CLI daemon protocol: the
//! request and response frames a local `astronomical` CLI process and the
//! daemon exchange over the instance unix socket.

use ipc_protocol::{
    ChatGenerationCompletionReason, ChatGenerationFailureReason, ChatGenerationSettings,
    ChatMessage, DaemonCatalogEntry, DaemonDownloadJob, DaemonListedModel, DaemonRequest,
    DaemonResponse, DaemonWorkerStatus, EmbeddingsFailureReason, GeneratedImage,
    ImageGenerateRequest, ImageGenerationFailureReason, ImageGenerationResultMetadata,
    decode_daemon_request, decode_daemon_response, encode_daemon_request, encode_daemon_response,
};

fn chat_generate_request() -> DaemonRequest {
    DaemonRequest::ChatGenerate {
        model: "example/local-model".to_owned(),
        messages: vec![
            ChatMessage::System {
                content: "Be concise.".to_owned(),
            },
            ChatMessage::User {
                content: "Say hello".to_owned(),
                images: vec![],
            },
        ],
        settings: ChatGenerationSettings::with_max_output_tokens(128),
        schema_json: None,
    }
}

#[test]
fn should_round_trip_daemon_requests_through_the_wire_codec() {
    let daemon_requests = [
        DaemonRequest::Handshake,
        DaemonRequest::Status,
        chat_generate_request(),
        DaemonRequest::EmbedGenerate {
            model: Some("example/local-embedder".to_owned()),
            inputs: vec!["one text".to_owned(), "another text".to_owned()],
            dimensions: Some(256),
        },
        DaemonRequest::EmbedGenerate {
            model: None,
            inputs: vec!["embed whatever is resident".to_owned()],
            dimensions: None,
        },
        DaemonRequest::ImageGenerate(ImageGenerateRequest {
            model: "Qwen-Image-2.1-MLX-4bit".to_owned(),
            prompt: "a lighthouse at dusk".to_owned(),
            width_pixels: 1024,
            height_pixels: 576,
            seed: Some(42),
        }),
        DaemonRequest::ImageGenerate(ImageGenerateRequest {
            model: "Qwen-Image-2.1-MLX-4bit".to_owned(),
            prompt: "let the daemon pick the seed".to_owned(),
            width_pixels: 512,
            height_pixels: 512,
            seed: None,
        }),
        DaemonRequest::ModelsList,
        DaemonRequest::Catalog,
        DaemonRequest::DownloadStart {
            model_id: "Qwen3.5-2B-4bit".to_owned(),
        },
        DaemonRequest::DownloadStatus,
        DaemonRequest::DefaultModelSet {
            model_id: "Qwen3.5-2B-4bit".to_owned(),
        },
        DaemonRequest::NgramDatabase {
            model: Some("Qwen4-35B-A3B".to_owned()),
            action: ngram_database_contract::NgramDaemonAction::SelectAll,
        },
    ];
    for daemon_request in daemon_requests {
        let encoded_request = encode_daemon_request(&daemon_request)
            .expect("the daemon request should encode to a bounded frame");
        let decoded_request = decode_daemon_request(&encoded_request)
            .expect("the daemon request frame should decode");
        assert_eq!(
            decoded_request, daemon_request,
            "the codec should preserve the daemon request"
        );
    }
}

#[test]
fn should_round_trip_daemon_responses_through_the_wire_codec() {
    let mut daemon_responses = handshake_and_status_daemon_responses();
    daemon_responses.extend(model_listing_and_download_daemon_responses());
    daemon_responses.extend(chat_embedding_and_image_daemon_responses());
    for daemon_response in daemon_responses {
        let encoded_response = encode_daemon_response(&daemon_response)
            .expect("the daemon response should encode to a bounded frame");
        let decoded_response = decode_daemon_response(&encoded_response)
            .expect("the daemon response frame should decode");
        assert_eq!(
            decoded_response, daemon_response,
            "the codec should preserve the daemon response"
        );
    }
}

fn handshake_and_status_daemon_responses() -> Vec<DaemonResponse> {
    vec![
        DaemonResponse::HandshakeAccepted {
            protocol_version: 1,
            application_name: "Astronomical".to_owned(),
        },
        DaemonResponse::Status {
            worker_status: DaemonWorkerStatus::Ready,
            ready_model_id: Some("example/local-model".to_owned()),
            unloading_model_id: None,
            default_model_id: Some("Qwen3.5-2B-4bit".to_owned()),
            model_load_in_flight: None,
            request_progress_count: 7,
            neural_engine_prefill: None,
            draft_model: None,
            last_reply_drafting: None,
        },
        DaemonResponse::Status {
            worker_status: DaemonWorkerStatus::Loading,
            ready_model_id: None,
            unloading_model_id: None,
            default_model_id: None,
            model_load_in_flight: Some(ipc_protocol::ModelLoadInFlight::unnamed()),
            request_progress_count: 0,
            neural_engine_prefill: None,
            draft_model: None,
            last_reply_drafting: None,
        },
        DaemonResponse::Status {
            worker_status: DaemonWorkerStatus::Unloading,
            ready_model_id: None,
            unloading_model_id: Some("example/local-model".to_owned()),
            default_model_id: None,
            model_load_in_flight: None,
            request_progress_count: 0,
            neural_engine_prefill: None,
            draft_model: None,
            last_reply_drafting: None,
        },
        DaemonResponse::Status {
            worker_status: DaemonWorkerStatus::Unavailable,
            ready_model_id: None,
            unloading_model_id: None,
            default_model_id: None,
            model_load_in_flight: None,
            request_progress_count: 7,
            neural_engine_prefill: None,
            draft_model: None,
            last_reply_drafting: None,
        },
    ]
}

fn model_listing_and_download_daemon_responses() -> Vec<DaemonResponse> {
    vec![
        DaemonResponse::ModelsList {
            models: vec![DaemonListedModel {
                model_id: "example/local-model".to_owned(),
                family: "qwen".to_owned(),
                context_window: Some(32_768),
                supports_embeddings: false,
                supports_decisions: false,
                supports_speech: false,
                supports_transcription: false,
                supports_image_generation: false,
                is_resident: true,
                size_bytes: 1_750_000_000,
            }],
        },
        DaemonResponse::Catalog {
            entries: vec![DaemonCatalogEntry {
                huggingface_id: "example/local-model".to_owned(),
                model_id: "local-model".to_owned(),
                family: "qwen".to_owned(),
                approximate_size_bytes: 1_750_000_000,
                ready_on_this_mac: true,
                requestable_model_id: Some("local-model".to_owned()),
                download_state: None,
                context_window: Some(32_768),
                supports_reasoning: true,
                supports_vision: false,
                supports_tool_calls: true,
                supports_image_generation: false,
                supports_embeddings: false,
                supports_decisions: false,
                supports_speech: false,
                supports_transcription: false,
            }],
        },
        DaemonResponse::DownloadStarted {
            huggingface_id: "example/local-model".to_owned(),
        },
        DaemonResponse::DownloadStatus {
            job: Some(DaemonDownloadJob {
                huggingface_id: "example/local-model".to_owned(),
                state: "downloading".to_owned(),
                bytes_completed: 123,
                bytes_total: 456,
                error: None,
            }),
            waiting_huggingface_ids: vec!["example/next-model".to_owned()],
        },
        DaemonResponse::DownloadStatus {
            job: None,
            waiting_huggingface_ids: Vec::new(),
        },
        DaemonResponse::DefaultModelSet {
            default_model_id: "Qwen3.5-2B-4bit".to_owned(),
        },
        DaemonResponse::RequestRejected {
            reason: "the model is not in the catalog".to_owned(),
        },
        DaemonResponse::NgramDatabaseProgress {
            message: "[compile 50% 4bit-STE] Step 17/34".to_owned(),
        },
        DaemonResponse::NgramDatabaseCompleted {
            model: "Qwen4-35B-A3B".to_owned(),
            output: Box::new(ngram_database_contract::SqlExecutionOutput::Selected {
                facts: Vec::new(),
            }),
            elapsed_millis: 42,
        },
        DaemonResponse::NgramDatabaseFailed {
            reason: "syntax error".to_owned(),
        },
    ]
}

fn chat_embedding_and_image_daemon_responses() -> Vec<DaemonResponse> {
    vec![
        DaemonResponse::ChatGenerationText {
            text: "Hello".to_owned(),
        },
        DaemonResponse::ChatGenerationReasoning {
            text: "Thinking about it.".to_owned(),
        },
        DaemonResponse::ChatGenerationToolCall {
            tool_call_index: 0,
            function_name: "get_weather".to_owned(),
            arguments_json: r#"{"city":"Lisbon"}"#.to_owned(),
        },
        DaemonResponse::ChatGenerationCompleted {
            prompt_token_count: 12,
            generated_token_count: 2,
            reasoning_token_count: 0,
            astro_ssd_prompt_cache_restored_token_count: 4,
            reason: ChatGenerationCompletionReason::EndOfSequence,
        },
        DaemonResponse::ChatGenerationFailed {
            reason: ChatGenerationFailureReason::InvalidRequest {
                reason: "the worker rejected the request".to_owned(),
            },
        },
        DaemonResponse::GenerationRejected {
            reason: "the worker is not ready".to_owned(),
        },
        DaemonResponse::EmbeddingsCompleted {
            model: "example/local-embedder".to_owned(),
            vectors: vec![vec![0.25, -0.5, 1.0]],
            input_token_counts: vec![3],
        },
        DaemonResponse::EmbeddingsFailed {
            reason: EmbeddingsFailureReason::ContextLengthExceeded {
                actual_total_context_tokens: 5_000,
                maximum_context_tokens: 2_048,
            },
        },
        image_completed_response(1_024),
        DaemonResponse::ImageGenerationFailed {
            reason: ImageGenerationFailureReason::EngineBusy,
        },
        DaemonResponse::ImageGenerationFailed {
            reason: ImageGenerationFailureReason::invalid_request("width must be a multiple of 16"),
        },
    ]
}

/// The PNG bytes are opaque to the codec; only the frame size matters here.
fn image_completed_response(png_byte_count: usize) -> DaemonResponse {
    DaemonResponse::ImageGenerationCompleted {
        model: "Qwen-Image-2.1-MLX-4bit".to_owned(),
        image: GeneratedImage {
            mime_type: "image/png".to_owned(),
            encoded_bytes: vec![0x89; png_byte_count],
        },
        metadata: ImageGenerationResultMetadata {
            width_pixels: 1024,
            height_pixels: 576,
            steps: 20,
            guidance_thousandths: 1_000,
            seed: 42,
            elapsed_millis: 61_000,
        },
    }
}

/// An 8 MB PNG is larger than any supported size produces; base64 grows it by
/// a third, so the frame is about 11 MB, well inside the 32 MB ceiling.
#[test]
fn should_carry_a_large_generated_image_inside_the_frame_ceiling() {
    let large_response = image_completed_response(8 * 1024 * 1024);

    let encoded_response = encode_daemon_response(&large_response)
        .expect("an 8 MB image should fit one frame as base64");
    let decoded_response =
        decode_daemon_response(&encoded_response).expect("the large frame should decode");

    assert_eq!(decoded_response, large_response);
}

#[test]
fn should_refuse_an_image_whose_frame_would_exceed_the_ceiling() {
    let oversized_response = image_completed_response(30 * 1024 * 1024);

    assert!(encode_daemon_response(&oversized_response).is_err());
}

#[test]
fn should_encode_the_png_as_base64_text_not_an_integer_array() {
    let encoded_response =
        encode_daemon_response(&image_completed_response(3)).expect("a tiny image should encode");
    let frame_text = String::from_utf8(encoded_response).expect("the frame is JSON text");

    assert!(
        frame_text.contains("\"encoded_bytes\":\"iYmJ\""),
        "{frame_text}"
    );
}

#[tokio::test]
async fn should_detect_unix_peer_disconnect_via_wait_until_peer_closed() {
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    let unique_nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock")
        .as_nanos();
    let socket_path = std::env::temp_dir().join(format!(
        "astro-peer-close-{}-{unique_nanos}.sock",
        std::process::id()
    ));
    let mut listener = ipc_protocol::DaemonIpcListener::bind(socket_path.clone())
        .await
        .expect("bind socket");

    let client_path = socket_path.clone();
    let client_task = tokio::spawn(async move {
        let mut client = ipc_protocol::DaemonIpcClient::connect(client_path)
            .await
            .expect("connect");
        client
            .send_request(&DaemonRequest::Handshake)
            .await
            .expect("send request");
        client
    });

    let accepted = listener.accept_connection().await.expect("accept");
    let (_request, writer) = accepted
        .read_request()
        .await
        .expect("read request")
        .expect("request frame");
    let client = client_task.await.expect("join client");

    // Negative: while client stays connected, peer-closed must remain pending.
    let still_open =
        tokio::time::timeout(Duration::from_millis(40), writer.wait_until_peer_closed()).await;
    assert!(still_open.is_err(), "connected client must not look closed");

    // Positive: dropping client resolves wait_until_peer_closed promptly.
    drop(client);
    tokio::time::timeout(Duration::from_millis(500), writer.wait_until_peer_closed())
        .await
        .expect("peer disconnect must resolve wait_until_peer_closed");
    let _ = std::fs::remove_file(&socket_path);
}
