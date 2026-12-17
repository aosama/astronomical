use crate::rest_api::http_exchange_fixtures::{get_response, read_json_body};
use std::{fs, path::PathBuf};

use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use config::{
    ChatModelCapabilities as DiscoveredChatModelCapabilities, DiscoveredModel,
    ImageGenerationCapabilities, ModelCapabilities,
};
use ipc_protocol::{ChatModelCapabilities, WorkerModelCapabilities};
use tower::ServiceExt;

use crate::support::{MODEL_ID, ScriptedExecutor};

const DISCOVERED_VISION_MODEL_ID: &str = "fake-mixture-of-experts";

#[tokio::test]
async fn should_list_the_independent_token_limits_produced_by_model_discovery() {
    let model_root = tempfile::tempdir().expect("a temporary model root should be created");
    let model_directory = model_root.path().join("Discovered-Qwen-Model");
    fs::create_dir(&model_directory).expect("the model directory should be created");
    fs::write(
        model_directory.join("config.json"),
        r#"{"model_type":"qwen3_5_moe","text_config":{"max_position_embeddings":262144}}"#,
    )
    .expect("the model configuration should be written");
    fs::write(model_directory.join("tokenizer.json"), r#"{"version":1}"#)
        .expect("the tokenizer metadata should be written");
    fs::write(
        model_directory.join("model.safetensors.index.json"),
        r#"{"metadata":{"total_size":0},"weight_map":{}}"#,
    )
    .expect("the model index should be written");
    let discovered_models = config::discover_models(&[model_root.path().to_path_buf()])
        .expect("production model discovery should complete")
        .into_iter()
        .flat_map(|directory_scan| directory_scan.discovered_models)
        .collect();
    let application = astronomical_daemon::build_application_with_discovered_models(
        ScriptedExecutor::ready(Vec::new()),
        discovered_models,
    );

    let models_response = get_response(&application, "/v1/models").await;

    assert_eq!(models_response.status(), StatusCode::OK);
    let models_body = to_bytes(models_response.into_body(), 8 * 1024)
        .await
        .expect("the model-list body should be readable");
    let model_list_document: serde_json::Value =
        serde_json::from_slice(&models_body).expect("the model-list body should contain JSON");
    let advertised_model = &model_list_document["data"][0];
    assert_eq!(advertised_model["id"], "Discovered-Qwen-Model");
    assert_eq!(advertised_model["context_window"], 262_144);
    assert_eq!(advertised_model["max_input_tokens"], 262_143);
    assert_eq!(advertised_model["max_output_tokens"], u16::MAX);
}

#[tokio::test]
async fn should_list_complete_capabilities_for_a_ready_worker_model() {
    let mut scripted_executor = ScriptedExecutor::ready(Vec::new());
    scripted_executor.health_snapshot.ready_model_capabilities =
        Some(WorkerModelCapabilities::from(ChatModelCapabilities {
            supports_reasoning: true,
            supports_tool_calls: true,
            has_vision: true,
            max_input_tokens: 262_143,
            max_output_tokens: 20_480,
            context_window: 262_144,
            reasoning_efforts: Vec::new(),
            default_reasoning_effort: None,
        }));
    let application = astronomical_daemon::build_application(scripted_executor);
    let models_response = get_response(&application, "/v1/models").await;

    assert_eq!(models_response.status(), StatusCode::OK);
    let models_body = to_bytes(models_response.into_body(), 8 * 1024)
        .await
        .expect("the model-list body should be readable");
    let model_list_document: serde_json::Value =
        serde_json::from_slice(&models_body).expect("the model-list body should contain JSON");
    let advertised_model = &model_list_document["data"][0];

    assert_eq!(advertised_model["id"], MODEL_ID);
    assert_eq!(advertised_model["context_window"], 262_144);
    assert_eq!(advertised_model["max_input_tokens"], 262_143);
    assert_eq!(advertised_model["max_output_tokens"], 20_480);
    assert_eq!(
        advertised_model["input_modalities"],
        serde_json::json!(["text", "image"])
    );
    assert_eq!(
        advertised_model["output_modalities"],
        serde_json::json!(["text"])
    );
    assert_eq!(advertised_model["supports_streaming"], true);
    assert_eq!(advertised_model["supports_reasoning"], true);
    assert_eq!(
        advertised_model["reasoning_format"],
        "openai_chat_reasoning_content_and_responses_reasoning_summary_text"
    );
    assert_eq!(advertised_model["supports_tool_calls"], true);
    assert_eq!(advertised_model["tool_call_format"], "openai_function_call");
    assert_eq!(
        advertised_model["supported_endpoints"],
        serde_json::json!(["/v1/chat/completions", "/v1/responses", "/v1/messages"])
    );
    assert_eq!(advertised_model["supports_structured_outputs"], true);
    assert_eq!(
        advertised_model["structured_output_enforcement"],
        "logits_mask"
    );
}

#[tokio::test]
async fn should_get_a_discovered_model_by_provider_prefixed_id() {
    let application = astronomical_daemon::build_application_with_discovered_models(
        ScriptedExecutor::ready(Vec::new()),
        vec![discovered_model_with_vision_support(true)],
    );
    let model_response = application
        .oneshot(
            Request::builder()
                .uri(format!(
                    "/v1/models/mlx-community/{DISCOVERED_VISION_MODEL_ID}"
                ))
                .body(Body::empty())
                .expect("the model-detail request should be valid"),
        )
        .await
        .expect("the application should return a model-detail response");

    assert_eq!(model_response.status(), StatusCode::OK);
    let advertised_model = read_json_body(model_response, 8 * 1024).await;

    assert_eq!(advertised_model["id"], DISCOVERED_VISION_MODEL_ID);
    assert_eq!(
        advertised_model["input_modalities"],
        serde_json::json!(["text", "image"])
    );
    assert_eq!(
        advertised_model["output_modalities"],
        serde_json::json!(["text"])
    );
    assert_eq!(
        advertised_model["supported_endpoints"],
        serde_json::json!(["/v1/chat/completions", "/v1/responses", "/v1/messages"])
    );
}

#[tokio::test]
async fn should_list_text_only_input_modality_for_a_discovered_model_without_vision_support() {
    let application = astronomical_daemon::build_application_with_discovered_models(
        ScriptedExecutor::ready(Vec::new()),
        vec![discovered_model_with_vision_support(false)],
    );
    let models_response = get_response(&application, "/v1/models").await;

    assert_eq!(models_response.status(), StatusCode::OK);
    let models_body = to_bytes(models_response.into_body(), 8 * 1024)
        .await
        .expect("the model-list body should be readable");
    let model_list_document: serde_json::Value =
        serde_json::from_slice(&models_body).expect("the model-list body should contain JSON");

    assert_eq!(
        model_list_document["data"][0]["input_modalities"],
        serde_json::json!(["text"])
    );
    assert_eq!(
        model_list_document["data"][0]["output_modalities"],
        serde_json::json!(["text"])
    );
    assert_eq!(model_list_document["data"][0]["context_window"], 262_144);
    assert_eq!(model_list_document["data"][0]["max_input_tokens"], 262_143);
    assert_eq!(
        model_list_document["data"][0]["max_output_tokens"],
        u16::MAX
    );
}

#[tokio::test]
async fn should_list_image_model_metadata_without_autoregressive_token_limits() {
    let application = astronomical_daemon::build_application_with_discovered_models(
        ScriptedExecutor::ready(Vec::new()),
        vec![discovered_image_model()],
    );

    let models_response = get_response(&application, "/v1/models").await;
    let models_body = to_bytes(models_response.into_body(), 8 * 1024)
        .await
        .expect("the model-list body should be readable");
    let model_list_document: serde_json::Value =
        serde_json::from_slice(&models_body).expect("the model-list body should contain JSON");
    let advertised_model = &model_list_document["data"][0];

    assert_eq!(advertised_model["id"], "FLUX.2-klein-4B");
    assert_eq!(
        advertised_model["input_modalities"],
        serde_json::json!(["text"])
    );
    assert_eq!(
        advertised_model["output_modalities"],
        serde_json::json!(["image"])
    );
    assert_eq!(
        advertised_model["supported_endpoints"],
        serde_json::json!(["/v1/images/generations"])
    );
    assert_eq!(advertised_model["supports_structured_outputs"], false);
    assert!(
        advertised_model
            .get("structured_output_enforcement")
            .is_none()
    );
    assert!(advertised_model.get("context_window").is_none());
    assert!(advertised_model.get("max_input_tokens").is_none());
    assert!(advertised_model.get("max_output_tokens").is_none());
}

#[tokio::test]
async fn should_list_decision_model_metadata_with_its_per_question_token_limit() {
    let application = astronomical_daemon::build_application_with_discovered_models(
        ScriptedExecutor::ready(Vec::new()),
        vec![discovered_decision_model()],
    );

    let model_list_document = get_json_document(application, "/v1/models").await;
    let advertised_model = &model_list_document["data"][0];

    assert_eq!(advertised_model["id"], "laya-MLX-8bit");
    assert_eq!(
        advertised_model["output_modalities"],
        serde_json::json!(["decision"])
    );
    assert_eq!(
        advertised_model["supported_endpoints"],
        serde_json::json!(["/v1/systemone"])
    );
    assert_eq!(advertised_model["max_input_tokens"], 512);
    assert!(advertised_model.get("context_window").is_none());
    assert!(advertised_model.get("max_output_tokens").is_none());
}

// Positive: a discovered speech model is listed with its voices, pace
// support, sample rate and formats, and only the speech endpoint.
#[tokio::test]
async fn should_list_speech_model_metadata_with_its_voices() {
    let application = astronomical_daemon::build_application_with_discovered_models(
        ScriptedExecutor::ready(Vec::new()),
        vec![discovered_speech_model()],
    );

    let model_list_document = get_json_document(application, "/v1/models").await;
    let advertised_model = &model_list_document["data"][0];

    assert_eq!(advertised_model["id"], "Kokoro-82M-bf16");
    assert_eq!(
        advertised_model["output_modalities"],
        serde_json::json!(["audio"])
    );
    assert_eq!(
        advertised_model["supported_endpoints"],
        serde_json::json!(["/v1/audio/speech"])
    );
    assert_eq!(
        advertised_model["voices"],
        serde_json::json!(["af_heart", "am_michael"])
    );
    assert_eq!(advertised_model["default_voice"], "af_heart");
    assert_eq!(advertised_model["supports_speed"], true);
    assert_eq!(
        advertised_model["response_formats"],
        serde_json::json!(["wav", "pcm"])
    );
    assert!(advertised_model.get("max_input_tokens").is_none());
}

#[tokio::test]
async fn should_project_family_derived_reasoning_and_tool_capabilities() {
    let mut discovered_model = discovered_model_with_vision_support(false);
    let ModelCapabilities::Chat(capabilities) = &mut discovered_model.capabilities else {
        panic!("the fixture should be a chat model");
    };
    capabilities.supports_reasoning = false;
    capabilities.supports_tool_calls = false;
    let application = astronomical_daemon::build_application_with_discovered_models(
        ScriptedExecutor::ready(Vec::new()),
        vec![discovered_model],
    );

    let models_response = get_response(&application, "/v1/models").await;
    let models_body = to_bytes(models_response.into_body(), 8 * 1024)
        .await
        .expect("the model-list body should be readable");
    let model_list_document: serde_json::Value =
        serde_json::from_slice(&models_body).expect("the model-list body should contain JSON");
    let advertised_model = &model_list_document["data"][0];

    assert_eq!(advertised_model["supports_reasoning"], false);
    assert!(advertised_model["reasoning_format"].is_null());
    assert_eq!(advertised_model["supports_tool_calls"], false);
    assert!(advertised_model["tool_call_format"].is_null());
}

#[tokio::test]
async fn should_return_an_openai_model_not_found_error_for_an_unknown_model() {
    let application = astronomical_daemon::build_application(ScriptedExecutor::ready(Vec::new()));
    let model_response = get_response(&application, "/v1/models/unknown-local-model").await;

    assert_eq!(model_response.status(), StatusCode::NOT_FOUND);
    let model_response_body = to_bytes(model_response.into_body(), 8 * 1024)
        .await
        .expect("the model-detail body should be readable");
    assert_eq!(
        model_response_body.as_ref(),
        br#"{"error":{"message":"model is not loaded by the local worker","type":"invalid_request_error","param":"model","code":"model_not_found"}}"#
    );
}

#[tokio::test]
async fn should_not_advertise_stale_model_metadata_when_the_worker_is_unavailable() {
    let application = astronomical_daemon::build_application(ScriptedExecutor::unavailable());
    let models_response = get_response(&application, "/v1/models").await;

    assert_eq!(models_response.status(), StatusCode::OK);
    let models_body = to_bytes(models_response.into_body(), 8 * 1024)
        .await
        .expect("the model-list body should be readable");
    assert_eq!(
        models_body.as_ref(),
        br#"{"object":"list","data":[],"has_more":false,"first_id":null,"last_id":null}"#
    );
}

#[tokio::test]
async fn should_fail_closed_when_discovered_model_capabilities_are_invalid() {
    let mut invalid_discovered_model = discovered_model_with_vision_support(true);
    let ModelCapabilities::Chat(capabilities) = &mut invalid_discovered_model.capabilities else {
        panic!("the fixture should be a chat model");
    };
    capabilities.max_input_tokens = capabilities.context_window;
    capabilities.max_output_tokens = 1;
    let application = astronomical_daemon::build_application_with_discovered_models(
        ScriptedExecutor::ready(Vec::new()),
        vec![invalid_discovered_model],
    );
    let models_response = get_response(&application, "/v1/models").await;

    assert_eq!(models_response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let models_body = to_bytes(models_response.into_body(), 8 * 1024)
        .await
        .expect("the model-list body should be readable");
    assert_eq!(
        models_body.as_ref(),
        br#"{"error":{"message":"model capability metadata is unavailable","type":"server_error","code":"model_metadata_unavailable"}}"#
    );
}

async fn get_json_document(application: axum::Router, request_path: &str) -> serde_json::Value {
    let http_response = application
        .oneshot(
            Request::builder()
                .uri(request_path)
                .body(Body::empty())
                .expect("the model request should be valid"),
        )
        .await
        .expect("the application should answer the model request");
    assert_eq!(http_response.status(), StatusCode::OK);
    let response_body = to_bytes(http_response.into_body(), 16 * 1024)
        .await
        .expect("the model response body should be readable");
    serde_json::from_slice(&response_body).expect("the model response should be JSON")
}

#[tokio::test]
async fn should_list_models_with_anthropic_pagination_beside_the_openai_fields() {
    let application = astronomical_daemon::build_application_with_discovered_models(
        ScriptedExecutor::ready(Vec::new()),
        vec![
            discovered_model_with_vision_support(true),
            discovered_image_model(),
        ],
    );

    let model_list = get_json_document(application, "/v1/models").await;

    assert_eq!(model_list["object"], "list");
    assert_eq!(model_list["has_more"], false);
    let listed_models = model_list["data"]
        .as_array()
        .expect("the listing should carry a data array");
    assert_eq!(model_list["first_id"], listed_models[0]["id"]);
    assert_eq!(
        model_list["last_id"],
        listed_models[listed_models.len() - 1]["id"]
    );
}

#[tokio::test]
async fn should_describe_one_model_in_both_the_openai_and_anthropic_shapes() {
    let application = astronomical_daemon::build_application_with_discovered_models(
        ScriptedExecutor::ready(Vec::new()),
        vec![discovered_model_with_vision_support(true)],
    );

    let advertised_model = get_json_document(
        application,
        &format!("/v1/models/{DISCOVERED_VISION_MODEL_ID}"),
    )
    .await;

    assert_eq!(advertised_model["object"], "model");
    assert!(advertised_model["created"].is_u64());
    assert_eq!(advertised_model["type"], "model");
    assert_eq!(advertised_model["display_name"], DISCOVERED_VISION_MODEL_ID);
    let created_at = advertised_model["created_at"]
        .as_str()
        .expect("created_at should be an RFC 3339 string");
    assert_eq!(created_at.len(), "2026-01-01T00:00:00Z".len());
    assert!(created_at.ends_with('Z'));
}

#[tokio::test]
async fn should_broadcast_native_reasoning_efforts_for_qwen4_moe_and_omit_them_for_binary_models() {
    let mut qwen4_model = discovered_model_with_vision_support(true);
    qwen4_model.model_id = "Qwen4-35B-A3B".to_owned();
    if let ModelCapabilities::Chat(capabilities) = &mut qwen4_model.capabilities {
        capabilities.reasoning_efforts = vec![
            config::ReasoningEffort::Off,
            config::ReasoningEffort::Low,
            config::ReasoningEffort::High,
            config::ReasoningEffort::Xhigh,
        ];
        capabilities.default_reasoning_effort = Some(config::ReasoningEffort::High);
    }
    let binary_reasoning_model = discovered_model_with_vision_support(false);

    let application = astronomical_daemon::build_application_with_discovered_models(
        ScriptedExecutor::ready(Vec::new()),
        vec![qwen4_model, binary_reasoning_model],
    );

    let model_list = get_json_document(application.clone(), "/v1/models").await;
    let listed_models = model_list["data"]
        .as_array()
        .expect("data should be an array");
    assert_eq!(listed_models.len(), 2);
    assert_eq!(
        listed_models[0]["reasoning_efforts"],
        serde_json::json!(["off", "low", "high", "xhigh"])
    );
    assert_eq!(listed_models[0]["default_reasoning_effort"], "high");
    assert!(listed_models[1].get("reasoning_efforts").is_none());
    assert!(listed_models[1].get("default_reasoning_effort").is_none());

    let single_qwen4 = get_json_document(application, "/v1/models/Qwen4-35B-A3B").await;
    assert_eq!(
        single_qwen4["reasoning_efforts"],
        serde_json::json!(["off", "low", "high", "xhigh"])
    );
    assert_eq!(single_qwen4["default_reasoning_effort"], "high");
}

#[tokio::test]
async fn should_broadcast_ready_worker_native_reasoning_efforts_when_no_discovered_models_exist() {
    let mut scripted_executor = ScriptedExecutor::ready(Vec::new());
    scripted_executor.health_snapshot.ready_model_capabilities =
        Some(WorkerModelCapabilities::from(ChatModelCapabilities {
            supports_reasoning: true,
            supports_tool_calls: true,
            has_vision: true,
            max_input_tokens: 262_143,
            max_output_tokens: 20_480,
            context_window: 262_144,
            reasoning_efforts: vec![
                ipc_protocol::ReasoningEffort::Off,
                ipc_protocol::ReasoningEffort::Low,
                ipc_protocol::ReasoningEffort::High,
                ipc_protocol::ReasoningEffort::Xhigh,
            ],
            default_reasoning_effort: Some(ipc_protocol::ReasoningEffort::High),
        }));
    let application = astronomical_daemon::build_application(scripted_executor);

    let model_list = get_json_document(application, "/v1/models").await;
    let advertised_model = &model_list["data"][0];
    assert_eq!(
        advertised_model["reasoning_efforts"],
        serde_json::json!(["off", "low", "high", "xhigh"])
    );
    assert_eq!(advertised_model["default_reasoning_effort"], "high");
}

#[tokio::test]
async fn should_fail_closed_when_discovered_model_has_invalid_reasoning_efforts() {
    let mut invalid_model = discovered_model_with_vision_support(true);
    let ModelCapabilities::Chat(capabilities) = &mut invalid_model.capabilities else {
        panic!("the fixture should be a chat model");
    };
    capabilities.reasoning_efforts =
        vec![config::ReasoningEffort::Off, config::ReasoningEffort::Low];
    capabilities.default_reasoning_effort = Some(config::ReasoningEffort::High);
    let application = astronomical_daemon::build_application_with_discovered_models(
        ScriptedExecutor::ready(Vec::new()),
        vec![invalid_model],
    );

    let models_response = get_response(&application, "/v1/models").await;

    assert_eq!(models_response.status(), StatusCode::SERVICE_UNAVAILABLE);
}

fn discovered_model_with_vision_support(has_vision: bool) -> DiscoveredModel {
    const CONTEXT_WINDOW: u32 = 262_144;
    DiscoveredModel {
        model_id: DISCOVERED_VISION_MODEL_ID.to_owned(),
        provider_model_id: None,
        model_family: config::QWEN3_5_MODEL_FAMILY,
        revision: "test-revision".to_owned(),
        model_directory: PathBuf::from("/tmp/astronomical-discovered-vision-model"),
        capabilities: ModelCapabilities::Chat(DiscoveredChatModelCapabilities {
            context_window: CONTEXT_WINDOW,
            max_input_tokens: CONTEXT_WINDOW - 1,
            max_output_tokens: u32::from(u16::MAX),
            supports_vision: has_vision,
            supports_reasoning: true,
            supports_tool_calls: true,
            reasoning_efforts: Vec::new(),
            default_reasoning_effort: None,
        }),
        license: None,
        model_size_bytes: 0,
    }
}

fn discovered_decision_model() -> DiscoveredModel {
    DiscoveredModel {
        model_id: "laya-MLX-8bit".to_owned(),
        provider_model_id: Some("cavi-ai/laya-MLX-8bit".to_owned()),
        model_family: config::LAYA_MODEL_FAMILY,
        revision: "reviewed-revision".to_owned(),
        model_directory: PathBuf::from("/tmp/fictional-laya-model"),
        capabilities: ModelCapabilities::Decisions(config::DecisionModelCapabilities {
            maximum_tokens_per_question: 512,
        }),
        license: Some(config::ModelLicense::Apache20),
        model_size_bytes: 0,
    }
}

fn discovered_speech_model() -> DiscoveredModel {
    DiscoveredModel {
        model_id: "Kokoro-82M-bf16".to_owned(),
        provider_model_id: Some("mlx-community/Kokoro-82M-bf16".to_owned()),
        model_family: config::KOKORO_MODEL_FAMILY,
        revision: "fixture-revision".to_owned(),
        model_directory: PathBuf::from("fixtures/models/kokoro"),
        capabilities: ModelCapabilities::Speech(config::SpeechModelCapabilities {
            model_family: config::KOKORO_MODEL_FAMILY,
            sample_rate_hertz: 24_000,
            voice_names: vec!["af_heart".to_owned(), "am_michael".to_owned()],
            default_voice_name: "af_heart".to_owned(),
            supports_speed: true,
        }),
        license: None,
        model_size_bytes: 1,
    }
}

fn discovered_image_model() -> DiscoveredModel {
    DiscoveredModel {
        model_id: "FLUX.2-klein-4B".to_owned(),
        provider_model_id: Some("black-forest-labs/FLUX.2-klein-4B".to_owned()),
        model_family: config::FLUX2_KLEIN_MODEL_FAMILY,
        revision: "reviewed-revision".to_owned(),
        model_directory: PathBuf::from("/tmp/fictional-flux-model"),
        capabilities: ModelCapabilities::ImageGeneration(ImageGenerationCapabilities {
            supports_text_to_image: true,
            supports_image_editing: false,
            supports_multiple_reference_images: false,
            default_steps: 4,
            minimum_dimension_pixels: 64,
            maximum_dimension_pixels: 1_024,
            dimension_multiple_pixels: 16,
        }),
        license: Some(config::ModelLicense::Apache20),
        model_size_bytes: 0,
    }
}
