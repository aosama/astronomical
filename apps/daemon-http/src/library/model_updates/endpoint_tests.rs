use std::collections::VecDeque;
use std::path::Path;
use std::sync::{Arc, Mutex};

use axum::body::{Body, to_bytes};
use axum::http::{Method, Request, StatusCode, header};
use serde_json::{Value, json};
use tempfile::TempDir;
use tower::ServiceExt;

use crate::application::{ApplicationState, application_router};
use crate::library::discovered_model_test_support::discovered_chat_model;
use crate::library::model_updates::ModelUpdateStore;
use crate::library::{
    DiskCapacityQuery, DownloadCatalog, DownloadPublicationRefresh, HubHttpRequest,
    HubHttpResponse, HubPayloadFuture, HubPayloadRequest, HubPayloadTransport, HubTransport,
    HubTransportError, HubTransportFuture, HuggingFaceHub, LibraryDownloadCoordinator,
};
use crate::serving::chat_generation_executor::ChatGenerationStartFuture;
use crate::worker::health::WorkerHealthSnapshot;
use crate::{DaemonPerformanceAttributionLog, WorkerHandle, WorkerRequestExecutor};
use ipc_protocol::ChatGenerationCommand;

const REPO_ID: &str = "astronomical-test/example-bonsai";
const OLD_REV: &str = "0000000000000000000000000000000000000000";
const CATALOG_REV: &str = "1111111111111111111111111111111111111111";
const UNVERIFIED_REV: &str = "9999999999999999999999999999999999999999";

struct IdleTestExecutor;

impl crate::ChatGenerationExecutor for IdleTestExecutor {
    fn worker_health_snapshot(&self) -> WorkerHealthSnapshot {
        WorkerHealthSnapshot::ready_without_model(0)
    }

    fn start_chat_generation(
        &self,
        _generation_command: ChatGenerationCommand,
    ) -> ChatGenerationStartFuture<'_> {
        unreachable!("chat generation is unused in model update REST tests")
    }
}

impl WorkerRequestExecutor for IdleTestExecutor {}

struct PlentyDisk;

impl DiskCapacityQuery for PlentyDisk {
    fn available_space_bytes(&self, _path: &Path) -> std::io::Result<u64> {
        Ok(100 * 1_073_741_824)
    }
}

struct NoOpHub;

impl HubTransport for NoOpHub {
    fn execute(&self, _request: HubHttpRequest) -> HubTransportFuture<'_> {
        Box::pin(async { Err(HubTransportError::new("offline in test")) })
    }
}

impl HubPayloadTransport for NoOpHub {
    fn execute_payload(&self, _request: HubPayloadRequest) -> HubPayloadFuture<'_> {
        Box::pin(async { Err(HubTransportError::new("offline in test")) })
    }
}

struct NoOpRefresh;

impl DownloadPublicationRefresh for NoOpRefresh {
    fn refresh(&self, _dir: &Path) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        Ok(())
    }

    fn refresh_after_removal(&self) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        Ok(())
    }
}

fn sample_catalog() -> Arc<DownloadCatalog> {
    Arc::new(
        DownloadCatalog::parse_json(&format!(
            r#"{{"schema_version":7,"entries":[{{"huggingface_id":"{REPO_ID}","revision":"{CATALOG_REV}","family":"bonsai_ane","approximate_memory_bytes":4096,"role":"chat","approximate_size_bytes":2048,"public":true}}]}}"#
        ))
        .expect("sample catalog parses"),
    )
}

fn test_router(temp: &TempDir, installed_dir: &Path) -> axum::Router {
    let models_dir = temp.path().join("models");
    let state_dir = temp.path().join("state");
    let catalog = sample_catalog();
    let attribution = DaemonPerformanceAttributionLog::disabled();
    let update_store = ModelUpdateStore::in_state_directory(&state_dir);
    let hub_transport = Arc::new(NoOpHub);
    let coordinator = Arc::new(
        LibraryDownloadCoordinator::new(
            Arc::clone(&catalog),
            models_dir,
            Arc::new(PlentyDisk),
            hub_transport.clone(),
            hub_transport,
            Arc::new(NoOpRefresh),
            attribution,
        )
        .with_replacement_support(
            Arc::new(crate::library::model_folder_trash::MacTrashCommand::new()),
            None::<WorkerHandle>,
            Some(update_store.clone()),
        ),
    );
    let installed = discovered_chat_model(
        "example-bonsai",
        Some(REPO_ID),
        OLD_REV,
        &installed_dir.to_string_lossy(),
    );
    application_router(ApplicationState {
        download_catalog: catalog,
        library_download_coordinator: Some(coordinator),
        discovered_models: vec![installed],
        model_update_store: update_store,
        ..ApplicationState::base(Arc::new(IdleTestExecutor))
    })
}

async fn send_json(
    router: &axum::Router,
    method: Method,
    uri: &str,
    origin: Option<&str>,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let mut builder = Request::builder().method(method).uri(uri);
    if let Some(origin) = origin {
        builder = builder.header(header::ORIGIN, origin);
    }
    let request = match body {
        Some(value) => builder
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(value.to_string()))
            .expect("json request"),
        None => builder.body(Body::empty()).expect("empty request"),
    };
    let response = router.clone().oneshot(request).await.expect("response");
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("body bytes");
    let json = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, json)
}

#[tokio::test]
async fn should_list_project_defer_and_reject_unverified_or_foreign_model_update_requests() {
    let temp = TempDir::new().expect("temp dir");
    let installed_dir = temp.path().join("models").join(REPO_ID);
    let router = test_router(&temp, &installed_dir);

    let (status, updates_doc) =
        send_json(&router, Method::GET, "/v1/library/updates", None, None).await;
    assert_eq!(status, StatusCode::OK);
    let updates = updates_doc["updates"].as_array().expect("updates array");
    assert_eq!(updates.len(), 1);
    assert_eq!(updates[0]["huggingface_id"], REPO_ID);
    assert_eq!(updates[0]["available_revision"], CATALOG_REV);
    assert_eq!(updates[0]["replaces_existing_in_place"], true);
    assert!(updates[0]["reminder_deferred_until_unix_millis"].is_null());

    let (status, status_doc) = send_json(&router, Method::GET, "/v1/status", None, None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        status_doc["available_model_updates"]
            .as_array()
            .map(Vec::len),
        Some(1)
    );

    let (status, catalog_doc) =
        send_json(&router, Method::GET, "/v1/library/catalog", None, None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        catalog_doc["entries"][0]["available_update"]["available_revision"],
        CATALOG_REV
    );

    let (status, _) = send_json(
        &router,
        Method::POST,
        "/v1/library/updates/defer",
        Some("https://evil.example"),
        Some(json!({"huggingface_id": REPO_ID, "revision": CATALOG_REV})),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);

    let (status, err_doc) = send_json(
        &router,
        Method::POST,
        "/v1/library/updates/apply",
        None,
        Some(json!({"huggingface_id": REPO_ID, "revision": UNVERIFIED_REV})),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(err_doc["error"]["code"], "model_update_not_found");

    // Deferring ("Not now") records a temporary reminder timestamp while keeping
    // the update visible on /v1/status so the user can always trigger it manually.
    let (status, defer_doc) = send_json(
        &router,
        Method::POST,
        "/v1/library/updates/defer",
        None,
        Some(json!({"huggingface_id": REPO_ID, "revision": CATALOG_REV})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(defer_doc["deferred"], true);
    let remind_after = defer_doc["remind_after_unix_millis"]
        .as_u64()
        .expect("remind_after timestamp");

    let (_, status_after_defer) = send_json(&router, Method::GET, "/v1/status", None, None).await;
    let status_updates = status_after_defer["available_model_updates"]
        .as_array()
        .expect("status updates array");
    assert_eq!(status_updates.len(), 1);
    assert_eq!(
        status_updates[0]["reminder_deferred_until_unix_millis"],
        remind_after
    );
}

#[tokio::test]
async fn should_download_in_app_even_when_existing_copy_lives_in_a_shared_folder() {
    let temp = TempDir::new().expect("temp dir");
    let shared_dir = temp
        .path()
        .join("shared-models/astronomical-test/example-bonsai");
    let router = test_router(&temp, &shared_dir);

    let (status, apply_doc) = send_json(
        &router,
        Method::POST,
        "/v1/library/updates/apply",
        None,
        Some(json!({"huggingface_id": REPO_ID, "revision": CATALOG_REV})),
    )
    .await;
    assert_eq!(status, StatusCode::ACCEPTED);
    assert_eq!(apply_doc["status"], "starting");
}

struct CheckingHub(Mutex<VecDeque<(String, u16, Vec<u8>)>>);

impl HubTransport for CheckingHub {
    fn execute(&self, request: HubHttpRequest) -> HubTransportFuture<'_> {
        let next = self.0.lock().expect("lock").pop_front();
        Box::pin(async move {
            let (url, status, body) = next.expect("exchange");
            assert_eq!(request.url(), url);
            HubHttpResponse::try_new(status, Vec::new(), [body])
                .map_err(|error| HubTransportError::new(error.to_string()))
        })
    }
}

#[tokio::test]
async fn should_run_on_demand_check_endpoint_against_hub() {
    let temp = TempDir::new().expect("temp dir");
    let models_dir = temp.path().join("models");
    let installed_dir = models_dir.join(REPO_ID);
    let catalog = sample_catalog();
    let hub_transport = Arc::new(CheckingHub(Mutex::new(VecDeque::from([(
        format!("https://huggingface.co/api/models/{REPO_ID}"),
        200,
        serde_json::to_vec(&json!({
            "id": REPO_ID,
            "sha": CATALOG_REV,
            "private": false,
            "gated": false
        }))
        .unwrap(),
    )]))));
    let router = application_router(ApplicationState {
        download_catalog: catalog,
        discovered_models: vec![discovered_chat_model(
            "example-bonsai",
            Some(REPO_ID),
            CATALOG_REV,
            &installed_dir.to_string_lossy(),
        )],
        model_update_store: ModelUpdateStore::in_memory(),
        model_update_hub: Some(HuggingFaceHub::new(hub_transport)),
        ..ApplicationState::base(Arc::new(IdleTestExecutor))
    });

    let (status, check_doc) = send_json(
        &router,
        Method::POST,
        "/v1/library/updates/check",
        None,
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(check_doc["updates"].as_array().map(Vec::len), Some(0));
    assert!(check_doc["last_checked_at_unix_millis"].is_u64());
}

#[tokio::test]
async fn should_allow_retrying_apply_after_a_failed_download_of_the_same_revision() {
    let temp = TempDir::new().expect("temp dir");
    let models_dir = temp.path().join("models");
    let installed_dir = models_dir.join(REPO_ID);
    let router = test_router(&temp, &installed_dir);

    let (first_status, first_doc) = send_json(
        &router,
        Method::POST,
        "/v1/library/updates/apply",
        None,
        Some(json!({"huggingface_id": REPO_ID, "revision": CATALOG_REV})),
    )
    .await;
    assert_eq!(first_status, StatusCode::ACCEPTED);
    assert_eq!(first_doc["status"], "starting");

    for _ in 0..40 {
        let (_, download_doc) =
            send_json(&router, Method::GET, "/v1/library/download", None, None).await;
        if download_doc["state"] == "failed" {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }

    let (retry_status, retry_doc) = send_json(
        &router,
        Method::POST,
        "/v1/library/updates/apply",
        None,
        Some(json!({"huggingface_id": REPO_ID, "revision": CATALOG_REV})),
    )
    .await;
    assert_eq!(retry_status, StatusCode::ACCEPTED);
    assert_eq!(retry_doc["status"], "starting");
}
