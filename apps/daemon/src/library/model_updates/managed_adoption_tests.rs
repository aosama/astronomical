use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use config::DiscoveredModel;
use serde_json::{Value, json};
use sha1::{Digest, Sha1};
use tempfile::TempDir;

use super::super::checker::check_installed_catalog_models_for_updates_with_adoption;
use super::super::store::{AvailableModelUpdate, ModelUpdateSource, ModelUpdateStore};
use super::super::test_support::{
    ScriptedHubTransport, latest_revision_exchange, revision_metadata_exchange,
    sample_catalog_for_family,
};
use crate::library::discovered_model_test_support::discovered_chat_model;
use crate::library::{DownloadCatalog, DownloadPublicationRefresh, HuggingFaceHub};

const REPO_ID: &str = "astronomical-test/example-bonsai";
const CATALOG_REV: &str = "1111111111111111111111111111111111111111";
const NEWER_REV: &str = "2222222222222222222222222222222222222222";

struct CountingRefresh(AtomicUsize);

impl DownloadPublicationRefresh for CountingRefresh {
    fn refresh(&self, _dir: &Path) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn refresh_after_removal(&self) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        Ok(())
    }
}

struct ManagedAdoptionFixture {
    _temp: TempDir,
    models_dir: PathBuf,
    state_dir: PathBuf,
    installed_dir: PathBuf,
    catalog: DownloadCatalog,
}

impl ManagedAdoptionFixture {
    fn new() -> Self {
        let temp = TempDir::new().expect("temp dir");
        let models_dir = temp.path().join("models");
        let state_dir = temp.path().join("state");
        let installed_dir = models_dir.join(REPO_ID);
        Self {
            _temp: temp,
            models_dir,
            state_dir,
            installed_dir,
            catalog: sample_catalog_for_family(REPO_ID, CATALOG_REV, "qwen3_5"),
        }
    }

    fn write_files(&self, files: &[(&str, &[u8])]) {
        fs::create_dir_all(&self.installed_dir).expect("model dir should create");
        for (relative_path, bytes) in files {
            let full_path = self.installed_dir.join(relative_path);
            if let Some(parent) = full_path.parent() {
                fs::create_dir_all(parent).expect("parent dir should create");
            }
            fs::write(full_path, bytes).expect("model file should write");
        }
    }

    fn unprovenanced_model(&self) -> DiscoveredModel {
        discovered_chat_model(
            "example-bonsai",
            None,
            "local-hash-without-provenance",
            &self.installed_dir.to_string_lossy(),
        )
    }

    fn provenanced_model(&self, revision: &str) -> DiscoveredModel {
        discovered_chat_model(
            "example-bonsai",
            Some(REPO_ID),
            revision,
            &self.installed_dir.to_string_lossy(),
        )
    }

    fn provenance_path(&self) -> PathBuf {
        self.installed_dir
            .join(".astronomical-library-provenance.json")
    }

    fn updates_for(
        &self,
        store: &ModelUpdateStore,
        model: &DiscoveredModel,
    ) -> Vec<AvailableModelUpdate> {
        store.available_updates_at(
            &self.catalog,
            std::slice::from_ref(model),
            &BTreeMap::new(),
            Some(&self.models_dir),
            None,
            10_000,
        )
    }
}

fn git_blob_sha1(bytes: &[u8]) -> String {
    let mut hasher = Sha1::new();
    hasher.update(format!("blob {}\0", bytes.len()).as_bytes());
    hasher.update(bytes);
    lowercase_hex::encode_lowercase_hex(hasher.finalize().as_ref())
}

fn tree_exchange(revision: &str, files: &[(&str, &[u8])]) -> (String, u16, Vec<u8>) {
    let entries: Vec<Value> = files
        .iter()
        .map(|(path, bytes)| {
            json!({"type": "file", "size": bytes.len(), "path": path, "oid": git_blob_sha1(bytes)})
        })
        .collect();
    (
        format!("https://huggingface.co/api/models/{REPO_ID}/tree/{revision}?recursive=true"),
        200,
        serde_json::to_vec(&Value::Array(entries)).expect("tree json"),
    )
}

fn catalog_hub(remote_files: &[(&str, &[u8])]) -> HuggingFaceHub {
    HuggingFaceHub::new(ScriptedHubTransport::new([
        latest_revision_exchange(REPO_ID, CATALOG_REV),
        revision_metadata_exchange(REPO_ID, CATALOG_REV),
        tree_exchange(CATALOG_REV, remote_files),
    ]))
}

#[tokio::test]
async fn should_silently_adopt_exact_matching_unprovenanced_managed_folder() {
    let fixture = ManagedAdoptionFixture::new();
    let manifest_files: &[(&str, &[u8])] = &[
        ("config.json", br#"{"model_type":"qwen3_5"}"#),
        ("model.safetensors", b"exact-weight-bytes"),
        ("README.md", b"# Model card"),
    ];
    fixture.write_files(manifest_files);
    let hub = catalog_hub(manifest_files);
    let store = ModelUpdateStore::in_memory();
    let refresh = Arc::new(CountingRefresh(AtomicUsize::new(0)));
    let refresh_dyn: Arc<dyn DownloadPublicationRefresh> = refresh.clone();
    let installed = fixture.unprovenanced_model();

    check_installed_catalog_models_for_updates_with_adoption(
        &fixture.catalog,
        std::slice::from_ref(&installed),
        Some(&fixture.models_dir),
        Some(&refresh_dyn),
        &hub,
        &store,
        5_000,
    )
    .await;

    assert_eq!(refresh.0.load(Ordering::SeqCst), 1);
    let provenance_doc: Value = serde_json::from_str(
        &fs::read_to_string(fixture.provenance_path()).expect("provenance written"),
    )
    .expect("valid json");
    assert_eq!(provenance_doc["provider_model_id"], REPO_ID);
    assert_eq!(provenance_doc["revision"], CATALOG_REV);
    assert!(fixture.updates_for(&store, &installed).is_empty());
}

#[tokio::test]
async fn should_keep_quiet_when_only_documentation_files_differ_in_unprovenanced_managed_folder() {
    let fixture = ManagedAdoptionFixture::new();
    fixture.write_files(&[
        ("config.json", br#"{"model_type":"qwen3_5"}"#),
        ("model.safetensors", b"exact-weight-bytes"),
        ("README.md", b"# Locally edited README"),
    ]);
    let hub = catalog_hub(&[
        ("config.json", br#"{"model_type":"qwen3_5"}"#),
        ("model.safetensors", b"exact-weight-bytes"),
        ("README.md", b"# Remote README"),
    ]);
    let store = ModelUpdateStore::in_memory();
    let installed = fixture.unprovenanced_model();

    check_installed_catalog_models_for_updates_with_adoption(
        &fixture.catalog,
        std::slice::from_ref(&installed),
        Some(&fixture.models_dir),
        None,
        &hub,
        &store,
        6_000,
    )
    .await;

    assert!(!fixture.provenance_path().exists());
    assert!(fixture.updates_for(&store, &installed).is_empty());
}

#[tokio::test]
async fn should_flag_update_once_manifest_verification_proves_unprovenanced_managed_folder_is_stale()
 {
    let fixture = ManagedAdoptionFixture::new();
    fixture.write_files(&[
        ("config.json", br#"{"model_type":"qwen3_5"}"#),
        ("model.safetensors", b"old-stale-weights"),
    ]);
    let store = ModelUpdateStore::in_memory();
    let installed = fixture.unprovenanced_model();
    assert!(fixture.updates_for(&store, &installed).is_empty());

    let hub = catalog_hub(&[
        ("config.json", br#"{"model_type":"qwen3_5"}"#),
        ("model.safetensors", b"new-upgraded-weights-longer"),
    ]);
    check_installed_catalog_models_for_updates_with_adoption(
        &fixture.catalog,
        std::slice::from_ref(&installed),
        Some(&fixture.models_dir),
        None,
        &hub,
        &store,
        7_000,
    )
    .await;

    let updates = fixture.updates_for(&store, &installed);
    assert_eq!(updates.len(), 1);
    assert_eq!(updates[0].available_revision, CATALOG_REV);
    assert_eq!(updates[0].source, ModelUpdateSource::Catalog);
    assert!(updates[0].replaces_existing_in_place);
}

#[tokio::test]
async fn should_not_prompt_downgrade_when_installed_provenance_matches_newer_hf_revision() {
    let fixture = ManagedAdoptionFixture::new();
    let installed = fixture.provenanced_model(NEWER_REV);
    let store = ModelUpdateStore::in_state_directory(&fixture.state_dir);
    let hub = HuggingFaceHub::new(ScriptedHubTransport::new([latest_revision_exchange(
        REPO_ID, NEWER_REV,
    )]));

    check_installed_catalog_models_for_updates_with_adoption(
        &fixture.catalog,
        std::slice::from_ref(&installed),
        Some(&fixture.models_dir),
        None,
        &hub,
        &store,
        8_000,
    )
    .await;
    assert!(fixture.updates_for(&store, &installed).is_empty());

    let restarted_store = ModelUpdateStore::in_state_directory(&fixture.state_dir);
    assert!(fixture.updates_for(&restarted_store, &installed).is_empty());
}

#[tokio::test]
async fn should_reject_symlinked_weight_file_and_never_adopt_unsafe_managed_folder() {
    let fixture = ManagedAdoptionFixture::new();
    let outside_weights = fixture._temp.path().join("outside-weights.safetensors");
    fs::write(&outside_weights, b"exact-weight-bytes").expect("outside weights");
    fixture.write_files(&[("config.json", br#"{"model_type":"qwen3_5"}"#)]);
    std::os::unix::fs::symlink(
        &outside_weights,
        fixture.installed_dir.join("model.safetensors"),
    )
    .expect("symlink weights");

    let hub = catalog_hub(&[
        ("config.json", br#"{"model_type":"qwen3_5"}"#),
        ("model.safetensors", b"exact-weight-bytes"),
    ]);
    let store = ModelUpdateStore::in_memory();
    let installed = fixture.unprovenanced_model();

    check_installed_catalog_models_for_updates_with_adoption(
        &fixture.catalog,
        std::slice::from_ref(&installed),
        Some(&fixture.models_dir),
        None,
        &hub,
        &store,
        10_000,
    )
    .await;

    assert!(!fixture.provenance_path().exists());
    assert_eq!(fixture.updates_for(&store, &installed).len(), 1);
}

#[tokio::test]
async fn should_adopt_unprovenanced_folder_matching_newer_hf_revision_and_prevent_downgrade() {
    let fixture = ManagedAdoptionFixture::new();
    let config_bytes = br#"{"model_type":"qwen3_5","max_position_embeddings":32768}"#;
    let index_bytes = br#"{"weight_map":{"embed.weight":"model.safetensors"}}"#;
    let catalog_files: &[(&str, &[u8])] = &[
        ("config.json", config_bytes),
        ("model.safetensors.index.json", index_bytes),
        ("tokenizer.json", b"{}"),
        ("model.safetensors", b"old-catalog-weights"),
    ];
    let newer_files: &[(&str, &[u8])] = &[
        ("config.json", config_bytes),
        ("model.safetensors.index.json", index_bytes),
        ("tokenizer.json", b"{}"),
        ("model.safetensors", b"newer-hf-weights"),
    ];
    fixture.write_files(newer_files);

    let hub = HuggingFaceHub::new(ScriptedHubTransport::new([
        latest_revision_exchange(REPO_ID, NEWER_REV),
        revision_metadata_exchange(REPO_ID, NEWER_REV),
        tree_exchange(NEWER_REV, newer_files),
        revision_metadata_exchange(REPO_ID, CATALOG_REV),
        tree_exchange(CATALOG_REV, catalog_files),
        (
            format!("https://huggingface.co/{REPO_ID}/raw/{NEWER_REV}/config.json"),
            200,
            config_bytes.to_vec(),
        ),
        (
            format!(
                "https://huggingface.co/{REPO_ID}/raw/{NEWER_REV}/model.safetensors.index.json"
            ),
            200,
            index_bytes.to_vec(),
        ),
    ]));
    let store = ModelUpdateStore::in_state_directory(&fixture.state_dir);
    let unprovenanced = fixture.unprovenanced_model();

    let summary = check_installed_catalog_models_for_updates_with_adoption(
        &fixture.catalog,
        std::slice::from_ref(&unprovenanced),
        Some(&fixture.models_dir),
        None,
        &hub,
        &store,
        11_000,
    )
    .await;
    assert_eq!(summary.verified_update_count, 0);

    let provenance_doc: Value = serde_json::from_str(
        &fs::read_to_string(fixture.provenance_path()).expect("provenance written"),
    )
    .expect("valid json");
    assert_eq!(provenance_doc["revision"], NEWER_REV);

    let adopted = fixture.provenanced_model(NEWER_REV);
    let restarted = ModelUpdateStore::in_state_directory(&fixture.state_dir);
    assert!(fixture.updates_for(&restarted, &adopted).is_empty());
}
