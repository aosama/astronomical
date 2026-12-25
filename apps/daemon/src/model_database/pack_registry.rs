//! Durable and in-memory per-model Knowledge Pack store (`#3519`).
//!
//! Persists each model's `.patch.json` sidecar and attachment/verification
//! metadata under `<state_directory>/knowledge_packs/` without linking MLX or
//! mutating frozen checkpoint files.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use model_sql_contract::patch::{
    ConflictResolution, KnowledgeEntryKind, ModelPatchStore, PatchFactRecord, PatchOperation,
    QWEN4_DEFAULT_FACT_LAYER, RelationCardinality, format_knowledge_pack_statement,
};
use model_sql_contract::verification::KnowledgeVerificationReport;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use super::serving_attachment::build_knowledge_pack_system_overlay;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct KnowledgePackMetadata {
    pub(crate) attached: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) last_verified_report: Option<KnowledgeVerificationReport>,
    pub(crate) updated_at_unix_millis: u64,
}

#[derive(Clone, Debug)]
struct StoredModelPack {
    store: ModelPatchStore,
    metadata: KnowledgePackMetadata,
}

#[derive(Clone, Debug)]
enum PackStorageBackend {
    InMemory(Arc<RwLock<HashMap<String, StoredModelPack>>>),
    DurableDirectory(PathBuf),
}

/// Shared registry of per-model Knowledge Packs used across REST and IPC chat.
#[derive(Clone, Debug)]
pub struct KnowledgePackRegistry {
    backend: PackStorageBackend,
}

/// Compact summary attached to `/v1/model-database/models` and `/schema`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct KnowledgePackSummary {
    pub(crate) entry_count: usize,
    pub(crate) attached: bool,
    pub(crate) verified_all_passed: Option<bool>,
    pub(crate) updated_at_unix_millis: u64,
}

/// Full Knowledge Pack payload returned to Observatory's Studio UI.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct ModelKnowledgePackView {
    pub(crate) model_id: String,
    pub(crate) attached: bool,
    pub(crate) store: ModelPatchStore,
    pub(crate) compiled_overlay_preview: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) last_verified_report: Option<KnowledgeVerificationReport>,
    pub(crate) updated_at_unix_millis: u64,
}

/// User-authored Knowledge Pack entry mutation from Observatory.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct UpsertKnowledgeEntryRequest {
    pub(crate) model: Option<String>,
    #[serde(default)]
    pub(crate) entry_kind: KnowledgeEntryKind,
    pub(crate) subject: String,
    pub(crate) relation: String,
    pub(crate) value: String,
    #[serde(default = "default_conflict_abort")]
    pub(crate) on_conflict: ConflictResolution,
}

const fn default_conflict_abort() -> ConflictResolution {
    ConflictResolution::Abort
}

#[derive(Debug, Error)]
pub(crate) enum KnowledgePackError {
    #[error("{0}")]
    InvalidEntry(String),
    #[error(" record #{record_id} Already records '{subject} {relation}' as '{existing_value}'")]
    UniqueConflict {
        record_id: u64,
        subject: String,
        relation: String,
        existing_value: String,
    },
    #[error("entry #{0} was not found in this Knowledge Pack")]
    EntryNotFound(u64),
    #[error("failed to read or write Knowledge Pack storage: {0}")]
    Storage(String),
}

impl KnowledgePackRegistry {
    /// Ephemeral registry used in unit tests without a state directory.
    #[must_use]
    pub fn in_memory() -> Self {
        Self {
            backend: PackStorageBackend::InMemory(Arc::new(RwLock::new(HashMap::new()))),
        }
    }

    /// Durable registry persisting sidecars under `<state_directory>/knowledge_packs`.
    #[must_use]
    pub fn for_state_directory(state_directory: &Path) -> Self {
        Self {
            backend: PackStorageBackend::DurableDirectory(state_directory.join("knowledge_packs")),
        }
    }

    /// Fast hot-path lookup returning the compiled system instruction overlay
    /// only when `model_id` has a non-empty Knowledge Pack attached.
    #[must_use]
    pub(crate) fn attached_overlay_text(&self, model_id: &str) -> Option<String> {
        let stored = self.read_stored_pack_if_present(model_id)?;
        if !stored.metadata.attached || stored.store.records.is_empty() {
            return None;
        }
        build_knowledge_pack_system_overlay(&stored.store)
    }

    pub(crate) fn summary_for_model(&self, model_id: &str) -> KnowledgePackSummary {
        let Some(stored) = self.read_stored_pack_if_present(model_id) else {
            return KnowledgePackSummary {
                entry_count: 0,
                attached: false,
                verified_all_passed: None,
                updated_at_unix_millis: 0,
            };
        };
        KnowledgePackSummary {
            entry_count: stored.store.records.len(),
            attached: stored.metadata.attached && !stored.store.records.is_empty(),
            verified_all_passed: stored
                .metadata
                .last_verified_report
                .as_ref()
                .map(|report| report.all_passed),
            updated_at_unix_millis: stored.metadata.updated_at_unix_millis,
        }
    }

    pub(crate) fn load_pack_view(
        &self,
        model_id: &str,
        model_family: &str,
    ) -> Result<ModelKnowledgePackView, KnowledgePackError> {
        let stored = self.read_or_default_pack(model_id, model_family)?;
        Ok(to_pack_view(model_id, stored))
    }

    pub(crate) fn upsert_entry(
        &self,
        model_id: &str,
        model_family: &str,
        request: &UpsertKnowledgeEntryRequest,
    ) -> Result<ModelKnowledgePackView, KnowledgePackError> {
        validate_entry_fields(request)?;
        let mut stored = self.read_or_default_pack(model_id, model_family)?;
        let new_record = build_record_for_upsert(&stored.store, request)?;
        stored.store.commit_record(new_record);
        stored.metadata.last_verified_report = None;
        stored.metadata.updated_at_unix_millis = current_unix_millis();
        self.write_stored_pack(model_id, &stored)?;
        Ok(to_pack_view(model_id, stored))
    }

    pub(crate) fn remove_entry(
        &self,
        model_id: &str,
        model_family: &str,
        record_id: u64,
    ) -> Result<ModelKnowledgePackView, KnowledgePackError> {
        let mut stored = self.read_or_default_pack(model_id, model_family)?;
        let initial_len = stored.store.records.len();
        stored
            .store
            .records
            .retain(|record| record.record_id != record_id);
        if stored.store.records.len() == initial_len {
            return Err(KnowledgePackError::EntryNotFound(record_id));
        }
        if stored.store.records.is_empty() {
            stored.metadata.attached = false;
        }
        stored.metadata.last_verified_report = None;
        stored.metadata.updated_at_unix_millis = current_unix_millis();
        self.write_stored_pack(model_id, &stored)?;
        Ok(to_pack_view(model_id, stored))
    }

    pub(crate) fn set_attachment(
        &self,
        model_id: &str,
        model_family: &str,
        attached: bool,
    ) -> Result<ModelKnowledgePackView, KnowledgePackError> {
        let mut stored = self.read_or_default_pack(model_id, model_family)?;
        if attached && stored.store.records.is_empty() {
            return Err(KnowledgePackError::InvalidEntry(
                "Add at least one Knowledge Pack entry before attaching it to chat.".to_owned(),
            ));
        }
        stored.metadata.attached = attached;
        stored.metadata.updated_at_unix_millis = current_unix_millis();
        self.write_stored_pack(model_id, &stored)?;
        Ok(to_pack_view(model_id, stored))
    }

    pub(crate) fn save_verification_report(
        &self,
        model_id: &str,
        model_family: &str,
        report: KnowledgeVerificationReport,
    ) -> Result<ModelKnowledgePackView, KnowledgePackError> {
        let mut stored = self.read_or_default_pack(model_id, model_family)?;
        stored.metadata.last_verified_report = Some(report);
        stored.metadata.updated_at_unix_millis = current_unix_millis();
        self.write_stored_pack(model_id, &stored)?;
        Ok(to_pack_view(model_id, stored))
    }

    fn read_stored_pack_if_present(&self, model_id: &str) -> Option<StoredModelPack> {
        match &self.backend {
            PackStorageBackend::InMemory(map) => map.read().ok()?.get(model_id).cloned(),
            PackStorageBackend::DurableDirectory(dir) => {
                let (patch_path, meta_path) = durable_pack_paths(dir, model_id);
                if !patch_path.exists() {
                    return None;
                }
                let store = ModelPatchStore::load(&patch_path).ok()?;
                let metadata = fs::read_to_string(&meta_path)
                    .ok()
                    .and_then(|raw| serde_json::from_str(&raw).ok())
                    .unwrap_or_default();
                Some(StoredModelPack { store, metadata })
            }
        }
    }

    fn read_or_default_pack(
        &self,
        model_id: &str,
        model_family: &str,
    ) -> Result<StoredModelPack, KnowledgePackError> {
        if let Some(existing) = self.read_stored_pack_if_present(model_id) {
            return Ok(existing);
        }
        Ok(StoredModelPack {
            store: ModelPatchStore::empty(model_family),
            metadata: KnowledgePackMetadata::default(),
        })
    }

    fn write_stored_pack(
        &self,
        model_id: &str,
        stored: &StoredModelPack,
    ) -> Result<(), KnowledgePackError> {
        match &self.backend {
            PackStorageBackend::InMemory(map) => {
                let mut guard = map
                    .write()
                    .map_err(|_| KnowledgePackError::Storage("poisoned pack lock".to_owned()))?;
                guard.insert(model_id.to_owned(), stored.clone());
                Ok(())
            }
            PackStorageBackend::DurableDirectory(dir) => {
                fs::create_dir_all(dir)
                    .map_err(|err| KnowledgePackError::Storage(err.to_string()))?;
                let (patch_path, meta_path) = durable_pack_paths(dir, model_id);
                stored
                    .store
                    .save(&patch_path)
                    .map_err(|err| KnowledgePackError::Storage(err.to_string()))?;
                let meta_json = serde_json::to_string_pretty(&stored.metadata)
                    .map_err(|err| KnowledgePackError::Storage(err.to_string()))?;
                fs::write(&meta_path, meta_json)
                    .map_err(|err| KnowledgePackError::Storage(err.to_string()))
            }
        }
    }
}

fn validate_entry_fields(request: &UpsertKnowledgeEntryRequest) -> Result<(), KnowledgePackError> {
    if request.subject.trim().is_empty()
        || request.relation.trim().is_empty()
        || request.value.trim().is_empty()
    {
        return Err(KnowledgePackError::InvalidEntry(
            "Subject, relation, and value must all be non-empty.".to_owned(),
        ));
    }
    let _ = QWEN4_DEFAULT_FACT_LAYER;
    Ok(())
}

fn build_record_for_upsert(
    store: &ModelPatchStore,
    request: &UpsertKnowledgeEntryRequest,
) -> Result<PatchFactRecord, KnowledgePackError> {
    let subject = request.subject.trim();
    let relation = request.relation.trim();
    let value = request.value.trim();
    let cardinality = match request.entry_kind {
        KnowledgeEntryKind::SingleFact | KnowledgeEntryKind::Retraction => {
            RelationCardinality::UniqueOneToOne
        }
        KnowledgeEntryKind::FactCollection | KnowledgeEntryKind::Rule => {
            RelationCardinality::MultisetOneToMany
        }
    };
    let existing = store.records.iter().find(|rec| {
        rec.subject.trim().eq_ignore_ascii_case(subject)
            && rec.relation.trim().eq_ignore_ascii_case(relation)
            && !matches!(rec.operation, PatchOperation::Delete { .. })
    });
    let operation = match request.entry_kind {
        KnowledgeEntryKind::Retraction => PatchOperation::Delete {
            suppressed_object: value.to_owned(),
        },
        KnowledgeEntryKind::SingleFact => match existing {
            Some(conflict)
                if !conflict.object_text.trim().eq_ignore_ascii_case(value)
                    && request.on_conflict == ConflictResolution::Abort =>
            {
                return Err(KnowledgePackError::UniqueConflict {
                    record_id: conflict.record_id,
                    subject: conflict.subject.clone(),
                    relation: conflict.relation.clone(),
                    existing_value: conflict.object_text.clone(),
                });
            }
            Some(conflict) => PatchOperation::Update {
                previous_object: conflict.object_text.clone(),
            },
            None => PatchOperation::Insert,
        },
        KnowledgeEntryKind::FactCollection | KnowledgeEntryKind::Rule => PatchOperation::Insert,
    };
    let statement = format_knowledge_pack_statement(
        request.entry_kind,
        subject,
        relation,
        value,
        cardinality,
        &operation,
    );
    Ok(PatchFactRecord {
        record_id: 0,
        entry_kind: Some(request.entry_kind),
        subject: subject.to_owned(),
        relation: relation.to_owned(),
        object_text: value.to_owned(),
        cardinality,
        operation,
        way1_virtual_expert: None,
        way2_cartridge_statement: statement,
    })
}

fn to_pack_view(model_id: &str, stored: StoredModelPack) -> ModelKnowledgePackView {
    let preview = build_knowledge_pack_system_overlay(&stored.store).unwrap_or_default();
    let attached = stored.metadata.attached && !stored.store.records.is_empty();
    ModelKnowledgePackView {
        model_id: model_id.to_owned(),
        attached,
        store: stored.store,
        compiled_overlay_preview: preview,
        last_verified_report: stored.metadata.last_verified_report,
        updated_at_unix_millis: stored.metadata.updated_at_unix_millis,
    }
}

fn durable_pack_paths(directory: &Path, model_id: &str) -> (PathBuf, PathBuf) {
    let stem: String = model_id
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' || ch == '.' {
                ch
            } else {
                '_'
            }
        })
        .collect();
    let safe_stem = if stem.is_empty() { "default" } else { &stem };
    (
        directory.join(format!("{safe_stem}.patch.json")),
        directory.join(format!("{safe_stem}.meta.json")),
    )
}

fn current_unix_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_millis() as u64)
}
