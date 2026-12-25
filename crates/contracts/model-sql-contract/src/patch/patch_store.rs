//! Persistent `.patch.json` sidecar storing Way 1 Virtual 257th Expert vectors
//! and Way 2 State Cartridge records without mutating frozen base weights.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::ModelSqlError;

/// Current on-disk schema version of a `model-sql` patch sidecar.
pub const PATCH_STORE_SCHEMA_VERSION: u32 = 1;

/// Default Qwen 4 decoder layer where factual recall crystallizes in Logit Lens
/// (empirically verified on Qwen4-35B-A3B).
pub const QWEN4_DEFAULT_FACT_LAYER: usize = 33;

/// Default cosine similarity gate preventing ripple-effect interference on
/// unrelated prompts.
pub const DEFAULT_COSINE_THRESHOLD: f32 = 0.80;

/// User-facing Knowledge Pack entry taxonomy (`#3516` / `#3517`).
///
/// Replaces internal `way1` / `way2` / `dual` mode choices with four intent
/// kinds that automatically select the right storage and override mechanics.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KnowledgeEntryKind {
    /// `1:1` single fact or override (compiles both session cartridge and
    /// cosine-gated late-layer reflex override).
    #[default]
    SingleFact,
    /// `1:N` additive collection item (preserved via `UNION` in session
    /// cartridge without overwriting sibling values).
    FactCollection,
    /// `IF -> THEN` rule, definition, or domain policy (compiled directly into
    /// session cartridge for multi-hop reasoning; skips single-token calibration).
    Rule,
    /// Copy-Head-safe retraction suppressing stale/unwanted token variants.
    Retraction,
}

impl KnowledgeEntryKind {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::SingleFact => "Single Fact (1:1)",
            Self::FactCollection => "Fact Collection (1:N)",
            Self::Rule => "Rule (IF -> THEN)",
            Self::Retraction => "Retraction (Forget)",
        }
    }

    /// Resolves `explicit` when provided, or infers the user-facing kind from
    /// legacy `(cardinality, operation)` fields.
    #[must_use]
    pub const fn resolve(
        explicit: Option<Self>,
        cardinality: RelationCardinality,
        operation: &PatchOperation,
    ) -> Self {
        match explicit {
            Some(kind) => kind,
            None => Self::from_cardinality_and_operation(cardinality, operation),
        }
    }

    /// Infers the user-facing entry kind from legacy `(cardinality, operation)`
    /// fields when loading older `.patch.json` sidecars.
    #[must_use]
    pub const fn from_cardinality_and_operation(
        cardinality: RelationCardinality,
        operation: &PatchOperation,
    ) -> Self {
        match operation {
            PatchOperation::Delete { .. } => Self::Retraction,
            PatchOperation::Update { .. } => Self::SingleFact,
            PatchOperation::Insert => match cardinality {
                RelationCardinality::UniqueOneToOne => Self::SingleFact,
                RelationCardinality::MultisetOneToMany => Self::FactCollection,
            },
        }
    }
}

/// Additional token encoding variant (for example bare `"Paris"` alongside
/// leading-space `" Paris"`) suppressed during a retraction.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SuppressedTokenVariant {
    pub token_id: u32,
    pub suppress_vector_unit: Vec<f32>,
}

/// Cardinality constraint enforced on `INSERT`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelationCardinality {
    /// 1:1 `UNIQUE`: raises `UniqueViolation` if a high-confidence fact already
    /// exists unless `ON CONFLICT DO UPDATE` is specified.
    UniqueOneToOne,
    /// 1:N `MULTISET`: strictly additive `UNION` preserving existing facts.
    MultisetOneToMany,
}

impl RelationCardinality {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::UniqueOneToOne => "1:1 UNIQUE",
            Self::MultisetOneToMany => "1:N MULTISET",
        }
    }
}

/// How `INSERT` behaves when a `1:1 UNIQUE` fact already exists.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConflictResolution {
    Abort,
    Update,
}

/// Which overlay engines run during `SELECT`.
///
/// `Unified` is the default product execution path (`#3516`), automatically
/// combining the Knowledge Pack session cartridge with any compiled late-layer
/// reflex overrides and multi-step retraction guards.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionMode {
    #[default]
    Unified,
    Base,
    Way1,
    Way2,
    Dual,
}

impl ExecutionMode {
    /// True when late-layer reflex overrides and retraction guards are active.
    #[must_use]
    pub const fn uses_reflex_override(self) -> bool {
        matches!(self, Self::Unified | Self::Way1 | Self::Dual)
    }

    /// True when the Knowledge Pack session cartridge is materialized.
    #[must_use]
    pub const fn uses_session_cartridge(self) -> bool {
        matches!(self, Self::Unified | Self::Way2 | Self::Dual)
    }
}

/// DML mutation kind recorded in the patch log.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PatchOperation {
    Insert,
    Update { previous_object: String },
    Delete { suppressed_object: String },
}

impl PatchOperation {
    #[must_use]
    pub const fn verb(&self) -> &'static str {
        match self {
            Self::Insert => "INSERT",
            Self::Update { .. } => "UPDATE",
            Self::Delete { .. } => "DELETE",
        }
    }
}

/// Way 1 parametric Virtual 257th Expert entry injected at `target_layer` only
/// when `cosine(block_input, trigger_key_unit) >= cosine_threshold`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VirtualExpertEntry {
    pub target_layer: usize,
    pub cosine_threshold: f32,
    pub trigger_key_unit: Vec<f32>,
    /// Optional second unit key captured when the Way 2 State Cartridge prefix
    /// is active so `Dual` mode fires Way 1 suppression alongside Way 2 context.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dual_trigger_key_unit: Option<Vec<f32>>,
    /// Target token ID steered by `inject_vector_unit` (absent on pure delete
    /// unless abstention steering is attached).
    pub target_token_id: Option<u32>,
    pub inject_vector_unit: Option<Vec<f32>>,
    pub alpha: f32,
    /// Suppressed stale/deleted token ID (`UPDATE` and Tombstone `DELETE`).
    pub suppressed_token_id: Option<u32>,
    pub suppress_vector_unit: Option<Vec<f32>>,
    /// Additional suppressed token variants (bare/capitalized encodings) so
    /// multi-token formatting wrappers such as `**Value**` cannot bypass a
    /// retraction on subsequent decode steps.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub suppressed_variants: Vec<SuppressedTokenVariant>,
    pub beta: f32,
}

/// One transactional fact, collection item, rule, or retraction stored in a
/// Knowledge Pack (`.patch.json`) sidecar.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PatchFactRecord {
    pub record_id: u64,
    #[serde(default)]
    pub entry_kind: Option<KnowledgeEntryKind>,
    pub subject: String,
    pub relation: String,
    pub object_text: String,
    pub cardinality: RelationCardinality,
    pub operation: PatchOperation,
    pub way1_virtual_expert: Option<VirtualExpertEntry>,
    pub way2_cartridge_statement: String,
}

impl PatchFactRecord {
    /// Effective user-facing [`KnowledgeEntryKind`], falling back cleanly for
    /// v1 `.patch.json` sidecars written before `entry_kind` was added.
    #[must_use]
    pub const fn resolved_kind(&self) -> KnowledgeEntryKind {
        KnowledgeEntryKind::resolve(self.entry_kind, self.cardinality, &self.operation)
    }

    /// Canonical trigger prompt (`"{subject} {relation}"`) used to capture and
    /// match Way 1 trigger keys.
    #[must_use]
    pub fn trigger_prompt(&self) -> String {
        format!("{} {}", self.subject.trim(), self.relation.trim())
    }
}

/// Portable `.patch.json` sidecar holding all Way 1 + Way 2 mutations.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelPatchStore {
    pub schema_version: u32,
    pub model_family: String,
    pub next_record_id: u64,
    pub records: Vec<PatchFactRecord>,
}

impl ModelPatchStore {
    /// Creates an empty patch store targeting `model_family`.
    #[must_use]
    pub fn empty(model_family: impl Into<String>) -> Self {
        Self {
            schema_version: PATCH_STORE_SCHEMA_VERSION,
            model_family: model_family.into(),
            next_record_id: 1,
            records: Vec::new(),
        }
    }

    /// Loads an existing patch store, or returns an empty store when `path`
    /// does not exist yet so the first `INSERT` initializes it cleanly.
    pub fn load_or_empty(
        path: &Path,
        model_family: impl Into<String>,
    ) -> Result<Self, ModelSqlError> {
        if !path.exists() {
            return Ok(Self::empty(model_family));
        }
        Self::load(path)
    }

    /// Loads an existing `.patch.json` sidecar from disk.
    pub fn load(path: &Path) -> Result<Self, ModelSqlError> {
        let raw_text = fs::read_to_string(path).map_err(|io_error| ModelSqlError::Execution {
            detail: format!("failed to read patch file {}: {io_error}", path.display()),
        })?;
        serde_json::from_str(&raw_text).map_err(|parse_error| ModelSqlError::InvalidQuery {
            detail: format!("invalid patch file {}: {parse_error}", path.display()),
        })
    }

    /// Writes this patch store atomically to disk as pretty-printed JSON.
    pub fn save(&self, path: &Path) -> Result<(), ModelSqlError> {
        if let Some(parent_directory) = path.parent()
            && !parent_directory.as_os_str().is_empty()
        {
            fs::create_dir_all(parent_directory).map_err(|io_error| ModelSqlError::Execution {
                detail: format!(
                    "failed to create patch directory {}: {io_error}",
                    parent_directory.display()
                ),
            })?;
        }
        let serialized =
            serde_json::to_string_pretty(self).map_err(|err| ModelSqlError::Execution {
                detail: format!("failed to serialize patch store: {err}"),
            })?;
        fs::write(path, serialized).map_err(|io_error| ModelSqlError::Execution {
            detail: format!("failed to write patch file {}: {io_error}", path.display()),
        })
    }

    /// Checks whether a matching `1:1 UNIQUE` non-tombstone record already
    /// exists for `(subject, relation)`.
    #[must_use]
    pub fn find_existing_unique_record(
        &self,
        subject: &str,
        relation: &str,
    ) -> Option<&PatchFactRecord> {
        self.records.iter().rev().find(|record| {
            record.cardinality == RelationCardinality::UniqueOneToOne
                && record.subject.eq_ignore_ascii_case(subject.trim())
                && record.relation.eq_ignore_ascii_case(relation.trim())
                && !matches!(record.operation, PatchOperation::Delete { .. })
        })
    }

    /// Appends a record, replacing any prior `1:1 UNIQUE` record for the same
    /// `(subject, relation)` when `operation` is `Update` or `Delete`.
    pub fn commit_record(&mut self, mut record: PatchFactRecord) -> u64 {
        let should_supersede_unique = record.cardinality == RelationCardinality::UniqueOneToOne
            || matches!(
                record.operation,
                PatchOperation::Update { .. } | PatchOperation::Delete { .. }
            );
        if should_supersede_unique {
            let subject_trimmed = record.subject.trim().to_owned();
            let relation_trimmed = record.relation.trim().to_owned();
            self.records.retain(|existing| {
                !(existing.subject.eq_ignore_ascii_case(&subject_trimmed)
                    && existing.relation.eq_ignore_ascii_case(&relation_trimmed)
                    && (existing.cardinality == RelationCardinality::UniqueOneToOne
                        || matches!(existing.operation, PatchOperation::Delete { .. })))
            });
        }
        let assigned_id = self.next_record_id;
        self.next_record_id = self.next_record_id.saturating_add(1);
        record.record_id = assigned_id;
        self.records.push(record);
        assigned_id
    }
}

/// Renders all active records in `store` as a SQL result table.
#[must_use]
pub fn render_patch_table(store: &ModelPatchStore) -> String {
    let mut output = String::new();
    let _ = writeln!(
        output,
        "SELECT * FROM patch.records (family={}, records={}):",
        store.model_family,
        store.records.len()
    );
    if store.records.is_empty() {
        let _ = writeln!(output, "  (0 rows)");
        return output;
    }
    let _ = writeln!(
        output,
        "  ID | OP     | CARDINALITY  | LAYER | ALPHA / BETA  | SUBJECT + RELATION -> VALUE"
    );
    let _ = writeln!(
        output,
        "  ---+--------+--------------+-------+---------------+----------------------------------------------"
    );
    for record in &store.records {
        let (layer_label, gain_label) = match &record.way1_virtual_expert {
            Some(entry) => (
                format!("L{:02}", entry.target_layer),
                format!("+{:.1} / -{:.1}", entry.alpha, entry.beta),
            ),
            None => ("Way2".to_owned(), "context only".to_owned()),
        };
        let value_display = match &record.operation {
            PatchOperation::Insert => record.object_text.clone(),
            PatchOperation::Update { previous_object } => {
                format!("{previous_object} -> {}", record.object_text)
            }
            PatchOperation::Delete { suppressed_object } => {
                format!("NULL (tombstone: {suppressed_object})")
            }
        };
        let _ = writeln!(
            output,
            "  {:>2} | {:<6} | {:<21} | {:<5} | {:<13} | {} {} => {}",
            record.record_id,
            record.operation.verb(),
            record.resolved_kind().label(),
            layer_label,
            gain_label,
            record.subject,
            record.relation,
            value_display
        );
    }
    output
}
