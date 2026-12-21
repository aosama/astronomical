use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use serde_json::json;

use crate::library::{
    DownloadCatalog, HubHttpRequest, HubHttpResponse, HubTransport, HubTransportError,
    HubTransportFuture,
};

pub(super) struct ScriptedHubTransport {
    exchanges: Mutex<VecDeque<(String, u16, Vec<u8>)>>,
}

impl ScriptedHubTransport {
    pub(super) fn new(items: impl IntoIterator<Item = (String, u16, Vec<u8>)>) -> Arc<Self> {
        Arc::new(Self {
            exchanges: Mutex::new(items.into_iter().collect()),
        })
    }
}

impl HubTransport for ScriptedHubTransport {
    fn execute(&self, request: HubHttpRequest) -> HubTransportFuture<'_> {
        let next = self.exchanges.lock().expect("lock").pop_front();
        Box::pin(async move {
            let (expected_url, status, body) =
                next.expect("scripted exchange missing for Hub request");
            assert_eq!(request.url(), expected_url);
            HubHttpResponse::try_new(status, Vec::new(), [body])
                .map_err(|error| HubTransportError::new(error.to_string()))
        })
    }
}

pub(super) fn sample_catalog_for_family(
    repo_id: &str,
    catalog_revision: &str,
    family: &str,
) -> DownloadCatalog {
    DownloadCatalog::parse_json(&format!(
        r#"{{"schema_version":7,"entries":[{{"huggingface_id":"{repo_id}","revision":"{catalog_revision}","family":"{family}","approximate_memory_bytes":4096,"role":"chat","approximate_size_bytes":2048,"public":true}}]}}"#
    ))
    .expect("catalog should parse")
}

pub(super) fn latest_revision_exchange(repo_id: &str, revision: &str) -> (String, u16, Vec<u8>) {
    (
        format!("https://huggingface.co/api/models/{repo_id}"),
        200,
        serde_json::to_vec(&json!({
            "id": repo_id,
            "sha": revision,
            "private": false,
            "gated": false,
            "lastModified": "2026-12-20T12:00:00Z"
        }))
        .expect("latest json"),
    )
}

pub(super) fn revision_metadata_exchange(repo_id: &str, revision: &str) -> (String, u16, Vec<u8>) {
    (
        format!("https://huggingface.co/api/models/{repo_id}/revision/{revision}"),
        200,
        serde_json::to_vec(&json!({
            "id": repo_id,
            "sha": revision,
            "private": false,
            "gated": false
        }))
        .expect("revision metadata json"),
    )
}
