//! Unit and component tests for `/v1/ngram/*` read-only and loopback-guarded control endpoints,
//! verifying explicit user-named custom N-gram model creation and read-only base protection.

use std::fs;
use std::path::Path;
use std::sync::Arc;

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use config::{ChatModelCapabilities, DiscoveredModel, ModelCapabilities, QWEN3_5_MODEL_FAMILY};
use qwen4_ngram_store::catalog::{NgramCatalogStore, sha256_of_row_bytes};
use qwen4_ngram_store::config::Qwen4CheckpointConfig;
use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;
use qwen4_ngram_store::safetensors_index::SafetensorsShardMap;
use qwen4_ngram_store::test_support::{build_sample_locked_fact, write_synthetic_qwen4_checkpoint};
use qwen4_ngram_store::writable_clone::WritableCloneSlot;
use serde_json::Value;
use tempfile::tempdir;
use tower::ServiceExt as _;

use daemon_http::WorkerHandle;
use daemon_http::application::{ApplicationState, application_router};

fn synthetic_discovered_qwen4(model_id: &str, model_dir: &Path) -> DiscoveredModel {
    DiscoveredModel {
        model_id: model_id.to_owned(),
        provider_model_id: Some(format!("local/{model_id}")),
        model_family: QWEN3_5_MODEL_FAMILY,
        revision: "rev-1".to_owned(),
        model_directory: model_dir.to_path_buf(),
        capabilities: ModelCapabilities::Chat(ChatModelCapabilities {
            supports_reasoning: true,
            supports_tool_calls: true,
            supports_vision: true,
            max_input_tokens: 131_072,
            max_output_tokens: 8_192,
            context_window: 131_072,
            reasoning_efforts: Vec::new(),
            default_reasoning_effort: None,
        }),
        license: None,
        model_size_bytes: 1_024,
    }
}

fn build_test_ngram_router(discovered: Vec<DiscoveredModel>, models_dir: &Path) -> axum::Router {
    let worker_handle = WorkerHandle::unavailable();
    let app_state = ApplicationState {
        discovered_models: discovered,
        ngram_models_directory_override: Some(models_dir.to_path_buf()),
        ..ApplicationState::base(Arc::new(worker_handle))
    };
    application_router(app_state)
}

async fn send_loopback_request(
    router: &axum::Router,
    method: &str,
    uri: &str,
    origin: Option<&str>,
    json_body: Option<&str>,
) -> ResponseParts {
    let mut builder = Request::builder()
        .method(method)
        .uri(uri)
        .header("host", "127.0.0.1:6732");
    if let Some(origin_header) = origin {
        builder = builder.header("origin", origin_header);
    }
    let body = if let Some(payload) = json_body {
        builder = builder.header("content-type", "application/json");
        Body::from(payload.to_owned())
    } else {
        Body::empty()
    };
    let response = router
        .clone()
        .oneshot(builder.body(body).unwrap())
        .await
        .unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 65_536).await.unwrap();
    let json = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    ResponseParts { status, json }
}

struct ResponseParts {
    status: StatusCode,
    json: Value,
}

#[tokio::test]
async fn should_return_404_when_no_qwen4_ngram_model_is_installed() {
    let temp = tempdir().expect("tempdir");
    let router = build_test_ngram_router(Vec::new(), temp.path());
    let resp = send_loopback_request(&router, "GET", "/v1/ngram/overview", None, None).await;
    assert_eq!(resp.status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn should_refuse_mutations_on_readonly_base_and_create_explicit_custom_model() {
    let temp = tempdir().expect("tempdir");
    let models_dir = temp.path().join("models");
    let base_dir = models_dir.join("org").join("Qwen4-35B-Test");
    fs::create_dir_all(&base_dir).unwrap();
    let _ = write_synthetic_qwen4_checkpoint(&base_dir);
    let router = build_test_ngram_router(
        vec![synthetic_discovered_qwen4("Qwen4-35B-Test", &base_dir)],
        &models_dir,
    );

    let overview = send_loopback_request(&router, "GET", "/v1/ngram/overview", None, None).await;
    assert_eq!(overview.status, StatusCode::OK);
    assert_eq!(overview.json["model_id"], "Qwen4-35B-Test");
    assert_eq!(overview.json["is_custom_ngram_model"], false);

    // Attempting to INSERT directly into the read-only base checkpoint must return 400 Bad Request.
    let base_insert = send_loopback_request(
        &router,
        "POST",
        "/v1/ngram/sql",
        None,
        Some(r#"{"sql":"INSERT INTO facts (entity, relation, value) VALUES ('Valdoria', 'capital', 'Aurelia');"}"#),
    )
    .await;
    assert_eq!(base_insert.status, StatusCode::BAD_REQUEST);

    // Out-of-bounds row ID -> 400 Bad Request; valid row -> 200 OK; cross-origin POST -> 403.
    let bad_row =
        send_loopback_request(&router, "GET", "/v1/ngram/rows/999999999", None, None).await;
    assert_eq!(bad_row.status, StatusCode::BAD_REQUEST);
    let ok_row = send_loopback_request(&router, "GET", "/v1/ngram/rows/0", None, None).await;
    assert_eq!(ok_row.status, StatusCode::OK);
    let cross_origin = send_loopback_request(
        &router,
        "POST",
        "/v1/ngram/sql",
        Some("https://evil.example"),
        Some(r#"{"sql":"SELECT * FROM ngram"}"#),
    )
    .await;
    assert_eq!(cross_origin.status, StatusCode::FORBIDDEN);

    // Creating a distinct user-named custom N-gram model succeeds via POST /v1/ngram/models.
    let create_resp = send_loopback_request(
        &router,
        "POST",
        "/v1/ngram/models",
        None,
        Some(r#"{"base_model":"Qwen4-35B-Test","custom_model_id":"Qwen4-35B-Custom"}"#),
    )
    .await;
    assert_eq!(create_resp.status, StatusCode::OK);
    assert_eq!(create_resp.json["model_id"], "Qwen4-35B-Custom");
    assert_eq!(create_resp.json["is_custom_ngram_model"], true);
    assert_eq!(create_resp.json["base_model_id"], "Qwen4-35B-Test");
}

#[tokio::test]
async fn should_verify_and_delete_stored_facts_on_explicit_custom_model_leaving_base_pristine() {
    let temp = tempdir().expect("tempdir");
    let models_dir = temp.path().join("models");
    let base_dir = models_dir.join("org").join("Qwen4-35B-Test");
    fs::create_dir_all(&base_dir).unwrap();
    let _ = write_synthetic_qwen4_checkpoint(&base_dir);
    let base_bytes_before = fs::read(base_dir.join("model.safetensors")).unwrap();

    let custom_slot = qwen4_ngram_store::writable_clone::create_custom_ngram_model(
        &models_dir,
        "Qwen4-35B-Test",
        &base_dir,
        "Qwen4-35B-Custom",
    )
    .unwrap();
    let mut cfg =
        Qwen4CheckpointConfig::from_model_directory(&custom_slot.checkpoint_directory).unwrap();
    let shard_map = SafetensorsShardMap::open(&custom_slot.checkpoint_directory).unwrap();
    cfg.reconcile_unquantized_modules(&shard_map.tensor_names());
    let store = NgramShardFileStore::open(&cfg, &shard_map, true).unwrap();

    let orig_bytes = store.read_raw_head_row(5).unwrap();
    let mut catalog = NgramCatalogStore::load_or_empty(&custom_slot.catalog_path).unwrap();
    let pre_sha = catalog.ensure_original_backup(5, orig_bytes);
    let edited_bytes = store
        .quantize_and_write_head_row(5, &vec![0.5_f32; 128])
        .unwrap();
    store.sync_all().unwrap();
    let fact_id = catalog.allocate_id();
    catalog.facts.push(build_sample_locked_fact(
        fact_id,
        5,
        pre_sha.clone(),
        sha256_of_row_bytes(&edited_bytes),
    ));
    catalog.save_atomic(&custom_slot.catalog_path).unwrap();

    let inspected_slot =
        WritableCloneSlot::inspect_model("Qwen4-35B-Custom", &custom_slot.checkpoint_directory);
    assert!(inspected_slot.is_custom_ngram_model);
    let router = build_test_ngram_router(
        vec![
            synthetic_discovered_qwen4("Qwen4-35B-Test", &base_dir),
            synthetic_discovered_qwen4("Qwen4-35B-Custom", &custom_slot.checkpoint_directory),
        ],
        &models_dir,
    );
    let select_resp = send_loopback_request(
        &router,
        "POST",
        "/v1/ngram/sql",
        None,
        Some(r#"{"model":"Qwen4-35B-Custom","sql":"SELECT * FROM ngram"}"#),
    )
    .await;
    assert_eq!(select_resp.status, StatusCode::OK);
    assert_eq!(select_resp.json["facts"][0]["all_disk_rows_intact"], true);

    let delete_resp = send_loopback_request(
        &router,
        "POST",
        "/v1/ngram/sql",
        None,
        Some(r#"{"model":"Qwen4-35B-Custom","sql":"DELETE FROM ngram WHERE id = 1"}"#),
    )
    .await;
    assert_eq!(delete_resp.status, StatusCode::OK);
    assert_eq!(delete_resp.json["restored_row_count"], 1);
    assert_eq!(
        sha256_of_row_bytes(&store.read_raw_head_row(5).unwrap()),
        pre_sha
    );
    assert_eq!(
        fs::read(base_dir.join("model.safetensors")).unwrap(),
        base_bytes_before
    );
}

#[tokio::test]
async fn should_stream_ndjson_progress_results_and_errors_when_stream_is_requested() {
    let temp = tempdir().expect("tempdir");
    let models_dir = temp.path().join("models");
    let base_dir = models_dir.join("org").join("Qwen4-35B-Test");
    fs::create_dir_all(&base_dir).unwrap();
    let _ = write_synthetic_qwen4_checkpoint(&base_dir);
    let router = build_test_ngram_router(
        vec![synthetic_discovered_qwen4("Qwen4-35B-Test", &base_dir)],
        &models_dir,
    );

    // Positive: streaming SELECT emits a progress frame followed by the structured result frame.
    let ok_response = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/ngram/sql")
                .header("host", "127.0.0.1:6732")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"sql":"SELECT * FROM facts;","stream":true}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ok_response.status(), StatusCode::OK);
    assert_eq!(
        ok_response.headers().get("content-type").unwrap(),
        "application/x-ndjson; charset=utf-8"
    );
    let ok_text = String::from_utf8(
        to_bytes(ok_response.into_body(), 65_536)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    let ok_frames: Vec<Value> = ok_text
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert!(ok_frames.len() >= 2);
    assert_eq!(ok_frames[0]["type"], "progress");
    assert_eq!(ok_frames.last().unwrap()["type"], "result");

    // Negative: streaming INSERT on a read-only base emits an explicit error frame with status 400.
    let err_response = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/ngram/sql")
                .header("host", "127.0.0.1:6732")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"sql":"INSERT INTO facts (phrase, fact_text) VALUES ('A', 'B');","stream":true}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let err_text = String::from_utf8(
        to_bytes(err_response.into_body(), 65_536)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    let err_frames: Vec<Value> = err_text
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(err_frames.last().unwrap()["type"], "error");
    assert_eq!(err_frames.last().unwrap()["status"], 400);
    assert!(
        err_frames.last().unwrap()["error"]
            .as_str()
            .unwrap_or("")
            .contains("read-only")
    );
}
