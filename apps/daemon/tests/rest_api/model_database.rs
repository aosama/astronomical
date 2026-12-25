//! REST API integration tests for `/v1/model-database/*` (`#3519`).

use astronomical_daemon::build_application_with_discovered_models;
use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{Value, json};
use tower::ServiceExt;

use super::discovered_model_fixtures::chat_only_model;
use super::http_exchange_fixtures::{get_response, post_json_request, read_json_body};
use super::scripted_chat_executor::{SCRIPTED_CHAT_MODEL_ID, ScriptedChatExecutor};

const BODY_LIMIT: usize = 64 * 1024;

async fn post_database_json(app: &Router, path: &str, doc: Value) -> (StatusCode, Value) {
    let resp = app
        .clone()
        .oneshot(post_json_request(path, doc))
        .await
        .expect("POST response");
    (resp.status(), read_json_body(resp, BODY_LIMIT).await)
}

#[tokio::test]
async fn should_serve_schema_manage_knowledge_pack_entries_and_block_foreign_browser_origins() {
    let executor = ScriptedChatExecutor::single_text_reply("The king of Zotopia is Rakoon. 56", 16);
    let mut model = chat_only_model();
    model.model_id = SCRIPTED_CHAT_MODEL_ID.to_owned();
    let app = build_application_with_discovered_models(executor, vec![model]);

    let schema_resp = get_response(&app, "/v1/model-database/schema").await;
    assert_eq!(schema_resp.status(), StatusCode::OK);
    let schema_body = read_json_body(schema_resp, BODY_LIMIT).await;
    assert_eq!(schema_body["model_id"], SCRIPTED_CHAT_MODEL_ID);
    assert!(
        schema_body["schema"]["tables"]
            .as_array()
            .is_some_and(|t| !t.is_empty())
    );

    let entry_payload = json!({
        "entry_kind": "single_fact",
        "subject": "The king of Zotopia",
        "relation": "is",
        "value": "Rakoon"
    });
    let blocked_req = Request::builder()
        .method("POST")
        .uri("/v1/model-database/pack/entries")
        .header("content-type", "application/json")
        .header("origin", "https://evil.example.com")
        .body(Body::from(entry_payload.to_string()))
        .expect("foreign origin request");
    let blocked_resp = app.clone().oneshot(blocked_req).await.expect("blocked");
    assert_eq!(blocked_resp.status(), StatusCode::FORBIDDEN);

    let (insert_status, _) =
        post_database_json(&app, "/v1/model-database/pack/entries", entry_payload).await;
    assert_eq!(insert_status, StatusCode::OK);

    let (conflict_status, conflict_body) = post_database_json(
        &app,
        "/v1/model-database/pack/entries",
        json!({
            "entry_kind": "single_fact",
            "subject": "The king of Zotopia",
            "relation": "is",
            "value": "Other"
        }),
    )
    .await;
    assert_eq!(conflict_status, StatusCode::CONFLICT);
    assert_eq!(conflict_body["error"]["code"], "unique_conflict");

    let attach_req = Request::builder()
        .method("PUT")
        .uri("/v1/model-database/pack/attachment")
        .header("content-type", "application/json")
        .body(Body::from(json!({ "attached": true }).to_string()))
        .expect("attach request");
    let attach_resp = app.clone().oneshot(attach_req).await.expect("attach");
    assert_eq!(attach_resp.status(), StatusCode::OK);

    let (query_status, query_body) = post_database_json(
        &app,
        "/v1/model-database/query",
        json!({ "prompt": "Who is the king of Zotopia?" }),
    )
    .await;
    assert_eq!(query_status, StatusCode::OK);
    assert_eq!(query_body["knowledge_pack_applied"], true);
    assert_eq!(query_body["provenance"]["kind"], "knowledge_pack_active");
    assert_eq!(query_body["astro_ssd_prompt_cache_restored_tokens"], 16);

    let (verify_status, verify_body) =
        post_database_json(&app, "/v1/model-database/verify", json!({})).await;
    assert_eq!(verify_status, StatusCode::OK);
    assert_eq!(verify_body["all_passed"], true);
    assert_eq!(verify_body["passed_checks"], 4);
}
