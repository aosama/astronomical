use crate::rest_api::http_exchange_fixtures::get_response;
use astronomical_daemon::{
    ActiveRequestProgress, ChatGenerationStreamEvent, WorkerActivity, build_application,
    build_application_with_discovered_models,
};
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode, header},
};
use config::DiscoveredModel;
use ipc_protocol::{ChatGenerationCompletionReason, ChatGenerationFailureReason};
use tower::ServiceExt;

use super::support;
use crate::support::{MODEL_ID, ScriptedExecutor};

#[tokio::test]
async fn should_report_health_readiness_and_the_loaded_model() {
    let application = build_application(ScriptedExecutor::ready(Vec::new()));
    assert_eq!(
        support::get_status(&application, "/health").await,
        StatusCode::OK
    );
    assert_eq!(
        support::get_status(&application, "/ready").await,
        StatusCode::OK
    );

    let models_response = get_response(&application, "/v1/models").await;
    let models_body = to_bytes(models_response.into_body(), 8 * 1024)
        .await
        .expect("the model-list body should be readable");
    let models_text = String::from_utf8_lossy(&models_body);
    assert!(models_text.contains(MODEL_ID));
    assert!(models_text.contains(r#""context_window":262144"#));
    assert!(models_text.contains(r#""max_input_tokens":241664"#));
    assert!(models_text.contains(r#""max_output_tokens":20480"#));
}

#[tokio::test]
async fn should_stream_openai_chat_outputs_and_done() {
    let application = build_application(ScriptedExecutor::ready(vec![
        ChatGenerationStreamEvent::ReasoningFragment("inspect first".to_owned()),
        ChatGenerationStreamEvent::TextFragment("done".to_owned()),
        ChatGenerationStreamEvent::Completed {
            prompt_token_count: 3,
            generated_token_count: 2,
            reasoning_token_count: 1,
            astro_ssd_prompt_cache_restored_token_count: 0,
            reason: ChatGenerationCompletionReason::EndOfSequence,
        },
    ]));
    let response_body = support::post_chat(application).await;

    assert!(response_body.contains(r#""reasoning_content":"inspect first""#));
    assert!(response_body.contains(r#""content":"done""#));
    assert!(response_body.contains(r#""finish_reason":"stop""#));
    assert!(response_body.ends_with("data: [DONE]\n\n"));
}

#[tokio::test]
async fn should_keep_the_openai_stream_open_after_internal_prefill_progress() {
    let application = build_application(ScriptedExecutor::ready(vec![
        ChatGenerationStreamEvent::PrefillProgress {
            processed_tokens: 2_048,
            total_tokens: 19_485,
            elapsed_millis: 1_300,
            forward_prefill_chunk_elapsed_millis: Some(1_200),
            completed_prefill_chunk_tokens: Some(2_048),
            mlx_active_memory_bytes: Some(22_164_699_392),
            mlx_buffer_cache_bytes: Some(0),
            mlx_peak_memory_bytes: Some(24_754_436_684),
        },
        ChatGenerationStreamEvent::TextFragment("still connected".to_owned()),
        ChatGenerationStreamEvent::Completed {
            prompt_token_count: 19_485,
            generated_token_count: 2,
            reasoning_token_count: 0,
            astro_ssd_prompt_cache_restored_token_count: 8_192,
            reason: ChatGenerationCompletionReason::EndOfSequence,
        },
    ]));

    let response_body = support::post_chat(application).await;

    assert!(response_body.contains(r#""content":"still connected""#));
    assert!(response_body.contains(r#""finish_reason":"stop""#));
    assert!(response_body.ends_with("data: [DONE]\n\n"));
}

#[tokio::test]
async fn should_accept_a_streaming_chat_request_with_one_large_user_message() {
    let application = build_application(ScriptedExecutor::ready(vec![
        ChatGenerationStreamEvent::Completed {
            prompt_token_count: 1,
            generated_token_count: 0,
            reasoning_token_count: 0,
            astro_ssd_prompt_cache_restored_token_count: 0,
            reason: ChatGenerationCompletionReason::EndOfSequence,
        },
    ]));
    let large_user_message = "x".repeat(128 * 1024);

    let response_body = support::post_chat_with_message(application, &large_user_message).await;

    assert!(response_body.contains(r#""finish_reason":"stop""#));
    assert!(response_body.ends_with("data: [DONE]\n\n"));
}

#[tokio::test]
async fn should_timestamp_openai_chat_chunks_with_current_unix_time() {
    let application = build_application(ScriptedExecutor::ready(vec![
        ChatGenerationStreamEvent::Completed {
            prompt_token_count: 1,
            generated_token_count: 0,
            reasoning_token_count: 0,
            astro_ssd_prompt_cache_restored_token_count: 0,
            reason: ChatGenerationCompletionReason::EndOfSequence,
        },
    ]));

    let response_body = support::post_chat(application).await;

    assert!(!response_body.contains(r#""created":0"#));
}

#[tokio::test]
async fn should_emit_meaningful_openai_errors_for_each_stream_failure() {
    let failure_cases = [
        (
            ChatGenerationStreamEvent::Failed {
                reason: ChatGenerationFailureReason::ContextLengthExceeded {
                    actual_total_context_tokens: 262_145,
                    maximum_context_tokens: 262_144,
                },
            },
            "invalid_request_error",
            "context_length_exceeded",
            "requested context uses 262145 tokens, exceeding the 262144-token model context window",
        ),
        (
            ChatGenerationStreamEvent::Failed {
                reason: ChatGenerationFailureReason::InvalidRequest {
                    reason: "rendered prompt exceeds the 262144-byte worker limit".to_owned(),
                },
            },
            "invalid_request_error",
            "chat_invalid_request",
            "the local worker rejected the chat request: rendered prompt exceeds the 262144-byte worker limit",
        ),
        (
            ChatGenerationStreamEvent::Failed {
                reason: ChatGenerationFailureReason::EngineBusy,
            },
            "server_error",
            "chat_engine_busy",
            "the local inference engine is already processing another request",
        ),
        (
            ChatGenerationStreamEvent::Failed {
                reason: ChatGenerationFailureReason::MalformedModelOutput,
            },
            "server_error",
            "chat_malformed_model_output",
            "the model produced malformed structured output",
        ),
        (
            ChatGenerationStreamEvent::Failed {
                reason: ChatGenerationFailureReason::FatalExecution {
                    reason: "GPU allocation exceeded the platform buffer limit while evaluating the model; reduce the prompt size or configured prefill chunk size".to_owned(),
                },
            },
            "server_error",
            "chat_worker_unavailable",
            "the local worker stopped after a fatal model execution error: GPU allocation exceeded the platform buffer limit while evaluating the model; reduce the prompt size or configured prefill chunk size",
        ),
        (
            ChatGenerationStreamEvent::Failed {
                reason: ChatGenerationFailureReason::OutOfGraphicsMemory,
            },
            "server_error",
            "chat_out_of_memory",
            "this Mac ran out of graphics memory while running the model; close other apps that use a lot of memory, or use a smaller model",
        ),
        (
            ChatGenerationStreamEvent::Error(
                astronomical_daemon::ChatGenerationStreamErrorCode::WorkerUnavailable,
            ),
            "server_error",
            "chat_worker_unavailable",
            "the local worker became unavailable while processing the chat request",
        ),
    ];

    for (stream_failure, expected_type, expected_code, expected_message) in failure_cases {
        let application = build_application(ScriptedExecutor::ready(vec![stream_failure]));
        let response_body = support::post_chat(application).await;

        assert!(response_body.contains(&format!(r#""type":"{expected_type}""#)));
        assert!(response_body.contains(&format!(r#""code":"{expected_code}""#)));
        assert!(response_body.contains(&format!(r#""message":"{expected_message}""#)));
        assert!(!response_body.contains("[DONE]"));
    }
}

#[tokio::test]
async fn should_not_reuse_tool_call_ids_across_application_restarts() {
    let tool_call_stream = || {
        vec![ChatGenerationStreamEvent::ToolCall {
            tool_call_index: 0,
            function_name: "read".to_owned(),
            arguments_json: r#"{"filePath":"README.md"}"#.to_owned(),
        }]
    };

    let first_response = support::post_chat(build_application(ScriptedExecutor::ready(
        tool_call_stream(),
    )))
    .await;
    let second_response = support::post_chat(build_application(ScriptedExecutor::ready(
        tool_call_stream(),
    )))
    .await;

    let first_tool_call_id = support::extract_tool_call_id(&first_response);
    let second_tool_call_id = support::extract_tool_call_id(&second_response);
    assert_ne!(first_tool_call_id, second_tool_call_id);
}

#[tokio::test]
async fn should_send_tool_call_arguments_with_secret_bearing_lines_unredacted_on_the_wire() {
    let arguments_with_secret_line =
        r#"{"command":"export api_key=sk-secret-123\nls -la"}"#.to_owned();
    let application = build_application(ScriptedExecutor::ready(vec![
        ChatGenerationStreamEvent::ToolCall {
            tool_call_index: 0,
            function_name: "bash".to_owned(),
            arguments_json: arguments_with_secret_line.clone(),
        },
        ChatGenerationStreamEvent::Completed {
            prompt_token_count: 1,
            generated_token_count: 1,
            reasoning_token_count: 0,
            astro_ssd_prompt_cache_restored_token_count: 0,
            reason: ChatGenerationCompletionReason::ToolCalls,
        },
    ]));
    let response_body = support::post_chat(application).await;

    assert!(
        response_body.contains("api_key=sk-secret-123"),
        "the actual secret-bearing command line must reach the client unredacted, got: {response_body}"
    );
    assert!(
        !response_body.contains("[REDACTED"),
        "no redaction marker must leak onto the wire, got: {response_body}"
    );
}

#[tokio::test]
async fn should_not_expose_the_removed_legacy_text_route() {
    let application = build_application(ScriptedExecutor::ready(Vec::new()));
    let legacy_response = application
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/text/generations")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"prompt":"hello"}"#))
                .expect("the legacy-route probe should be valid"),
        )
        .await
        .expect("the application should return a response");
    assert_eq!(legacy_response.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn should_report_ready_status_idle_activity_and_model_id_for_a_ready_worker() {
    let mut scripted_executor = ScriptedExecutor::ready(Vec::new());
    scripted_executor.health_snapshot.mlx_memory_ceiling_bytes = 40_000_000_000;
    let application = build_application_with_discovered_models(
        scripted_executor,
        vec![ready_discovered_chat_model()],
    );
    let response = get_response(&application, "/v1/status").await;
    assert_eq!(response.status(), StatusCode::OK);
    let status_body = to_bytes(response.into_body(), 8 * 1024)
        .await
        .expect("the status body should be readable");
    let status_document: serde_json::Value =
        serde_json::from_slice(&status_body).expect("the status body should contain JSON");
    assert_eq!(status_document["status"], "ready");
    assert_eq!(status_document["activity"], "idle");
    assert_eq!(status_document["ready_model_id"], MODEL_ID);
    assert!(status_document.get("expert_storage_format").is_none());
    assert_eq!(
        status_document["ready_model_size_bytes"],
        18_420_000_000_u64
    );
    assert_eq!(
        status_document["mlx_memory_snapshot"],
        serde_json::Value::Null
    );
    assert!(
        status_document
            .get("last_request_mlx_active_memory_bytes")
            .is_none()
    );
    assert_eq!(
        status_document["mlx_memory_ceiling_bytes"],
        40_000_000_000_u64
    );
    assert_serving_session_reports_nothing_served_yet(&status_document);
    assert_eq!(status_document["astro_ssd_prompt_cache"]["hits"], 0);
    assert_eq!(status_document["astro_ssd_prompt_cache"]["misses"], 0);
    assert_eq!(status_document["astro_ssd_prompt_cache"]["tokens_saved"], 0);
    assert_eq!(status_document["astro_ssd_prompt_cache"]["hit_rate"], 0.0);
}

#[tokio::test]
async fn should_report_generating_activity_for_an_active_worker() {
    let mut executor = ScriptedExecutor::ready(Vec::new());
    executor.health_snapshot.activity = WorkerActivity::Generating;
    let application = build_application(executor);
    let response = get_response(&application, "/v1/status").await;
    let status_body = to_bytes(response.into_body(), 8 * 1024)
        .await
        .expect("the status body should be readable");
    let status_document: serde_json::Value =
        serde_json::from_slice(&status_body).expect("the status body should contain JSON");

    assert_eq!(status_document["status"], "ready");
    assert_eq!(status_document["activity"], "generating");
}

#[tokio::test]
async fn should_report_completed_prefill_chunk_tokens_for_prompt_processing_progress() {
    let mut executor = ScriptedExecutor::ready(Vec::new());
    executor.health_snapshot.activity = WorkerActivity::PromptProcessing;
    executor.health_snapshot.active_request_progress = Some(ActiveRequestProgress::Prefill {
        prompt_processing_phase: ipc_protocol::WorkerPromptProcessingPhase::Target,
        processed_tokens: 0,
        total_tokens: 2_200,
        elapsed_millis: 0,
        request_started_at: tokio::time::Instant::now(),
        completed_prefill_chunk_tokens: Some(2_048),
        prompt_layer_progress: None,
    });
    let application = build_application(executor);
    let response = get_response(&application, "/v1/status").await;
    let status_body = to_bytes(response.into_body(), 8 * 1024)
        .await
        .expect("the status body should be readable");
    let status_document: serde_json::Value =
        serde_json::from_slice(&status_body).expect("the status body should contain JSON");

    assert_eq!(status_document["status"], "ready");
    assert_eq!(status_document["activity"], "prompt_processing");
    assert_eq!(status_document["progress"]["phase"], "target");
    assert_eq!(
        status_document["progress"]["completed_prefill_chunk_tokens"],
        2_048
    );
}

#[tokio::test]
async fn should_report_layers_done_while_a_prompt_is_read_one_layer_at_a_time() {
    let mut executor = ScriptedExecutor::ready(Vec::new());
    executor.health_snapshot.activity = WorkerActivity::PromptProcessing;
    executor.health_snapshot.active_request_progress = Some(ActiveRequestProgress::Prefill {
        prompt_processing_phase: ipc_protocol::WorkerPromptProcessingPhase::Target,
        processed_tokens: 0,
        total_tokens: 10_240,
        elapsed_millis: 0,
        request_started_at: tokio::time::Instant::now(),
        completed_prefill_chunk_tokens: None,
        prompt_layer_progress: Some(ipc_protocol::WorkerPromptLayerProgress {
            completed_layer_count: 22,
            layer_count: 40,
            group_token_count: 10_240,
        }),
    });
    let application = build_application(executor);
    let response = get_response(&application, "/v1/status").await;
    let status_body = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the status body should be readable");
    let status_document: serde_json::Value =
        serde_json::from_slice(&status_body).expect("the status body should contain JSON");

    assert_eq!(status_document["progress"]["processed_tokens"], 0);
    assert_eq!(status_document["progress"]["total_tokens"], 10_240);
    assert_eq!(status_document["progress"]["completed_layers"], 22);
    assert_eq!(status_document["progress"]["total_layers"], 40);
}

#[tokio::test]
async fn should_publish_monotonic_interpolated_tokens_instead_of_cycling_layers_for_multi_group_prefill()
 {
    let mut executor = ScriptedExecutor::ready(Vec::new());
    executor.health_snapshot.activity = WorkerActivity::PromptProcessing;
    executor.health_snapshot.active_request_progress = Some(ActiveRequestProgress::Prefill {
        prompt_processing_phase: ipc_protocol::WorkerPromptProcessingPhase::Target,
        processed_tokens: 40_960,
        total_tokens: 142_671,
        elapsed_millis: 20_000,
        request_started_at: tokio::time::Instant::now(),
        completed_prefill_chunk_tokens: None,
        prompt_layer_progress: Some(ipc_protocol::WorkerPromptLayerProgress {
            completed_layer_count: 20,
            layer_count: 40,
            group_token_count: 4_096,
        }),
    });
    let application = build_application(executor);
    let response = get_response(&application, "/v1/status").await;
    let status_body = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the status body should be readable");
    let status_document: serde_json::Value =
        serde_json::from_slice(&status_body).expect("the status body should contain JSON");

    assert_eq!(status_document["progress"]["processed_tokens"], 43_008);
    assert_eq!(status_document["progress"]["total_tokens"], 142_671);
    assert!(status_document["progress"]["completed_layers"].is_null());
    assert!(status_document["progress"]["total_layers"].is_null());
}

#[tokio::test]
async fn should_omit_completed_prefill_chunk_tokens_before_the_first_measurement() {
    let mut executor = ScriptedExecutor::ready(Vec::new());
    executor.health_snapshot.activity = WorkerActivity::PromptProcessing;
    executor.health_snapshot.active_request_progress = Some(ActiveRequestProgress::Prefill {
        prompt_processing_phase: ipc_protocol::WorkerPromptProcessingPhase::Target,
        processed_tokens: 0,
        total_tokens: 2_200,
        elapsed_millis: 0,
        request_started_at: tokio::time::Instant::now(),
        completed_prefill_chunk_tokens: None,
        prompt_layer_progress: None,
    });
    let application = build_application(executor);
    let response = get_response(&application, "/v1/status").await;
    let status_body = to_bytes(response.into_body(), 8 * 1024)
        .await
        .expect("the status body should be readable");
    let status_document: serde_json::Value =
        serde_json::from_slice(&status_body).expect("the status body should contain JSON");

    assert_eq!(status_document["progress"]["phase"], "target");
    assert!(
        status_document["progress"]
            .get("completed_prefill_chunk_tokens")
            .is_none(),
        "initial progress must not claim a chunk size before the engine measures one"
    );
    assert!(
        status_document["progress"]
            .get("completed_layers")
            .is_none()
    );
    assert!(status_document["progress"].get("total_layers").is_none());
}

/// The one chat model the ready-worker status journey discovers on disk.
fn ready_discovered_chat_model() -> DiscoveredModel {
    DiscoveredModel {
        model_id: MODEL_ID.to_owned(),
        provider_model_id: None,
        model_family: config::QWEN3_5_MODEL_FAMILY,
        revision: "test".to_owned(),
        model_directory: "/models/test".into(),
        capabilities: config::ModelCapabilities::Chat(config::ChatModelCapabilities {
            context_window: 262_144,
            max_input_tokens: 241_664,
            max_output_tokens: 20_480,
            supports_vision: true,
            supports_reasoning: true,
            supports_tool_calls: true,
            reasoning_efforts: Vec::new(),
            default_reasoning_effort: None,
        }),
        license: None,
        model_size_bytes: 18_420_000_000,
    }
}

fn assert_serving_session_reports_nothing_served_yet(status_document: &serde_json::Value) {
    assert_eq!(
        status_document["serving_session"]["completed_request_count"],
        0
    );
    assert_eq!(
        status_document["serving_session"]["total_prompt_token_count"],
        0
    );
    assert_eq!(
        status_document["serving_session"]["total_reused_prompt_token_count"],
        0
    );
    assert_eq!(
        status_document["serving_session"]["average_prefill_tok_per_second"],
        0.0
    );
    assert_eq!(
        status_document["serving_session"]["neural_engine"],
        serde_json::json!({
            "prompt_token_count": 0,
            "neural_engine_token_count": 0,
            "estimated_saved_ms": 0,
            "last_chunk_placement": null,
        })
    );
    assert_eq!(
        status_document["serving_session"]["average_generation_tok_per_second"],
        0.0
    );
    assert_eq!(
        status_document["last_reply_generation_tok_per_second"],
        serde_json::Value::Null
    );
}
