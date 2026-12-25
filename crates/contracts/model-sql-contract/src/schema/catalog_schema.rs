//! Model-agnostic four-tier relational schema descriptors for sparse MoE models.
//!
//! Each table maps a physical weight group or runtime state buffer to its
//! Astronomical formal memory area (`docs/glossary.md`) so engineers can read a
//! model checkpoint like a database catalog rather than opaque tensor names.

use serde::{Deserialize, Serialize};

/// Which storage tier of the database engine owns a table.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StorageTier {
    /// Immutable model weights held in memory, `astro_expert_cache`, or SSD shards.
    FrozenCatalog,
    /// Per-request mutable state in `astro_decoder_state_cache` and `astro_ssd_prompt_cache`.
    MutableSession,
    /// Transient per-step tuples allocated inside `mlx_working_buffers`.
    InFlightPipeline,
    /// Speculative draft-tree savepoint buffers (`DFlash2` / `DSpark` / MTP).
    SpeculativeSavepoint,
}

impl StorageTier {
    /// Human-readable SQL comment banner for this tier.
    #[must_use]
    pub const fn banner_title(self) -> &'static str {
        match self {
            Self::FrozenCatalog => "TIER 1: FROZEN CATALOG TABLES (IMMUTABLE CHECKPOINT STORAGE)",
            Self::MutableSession => {
                "TIER 2: MUTABLE SESSION TABLES (astro_decoder_state_cache & astro_ssd_prompt_cache)"
            }
            Self::InFlightPipeline => {
                "TIER 3: IN-FLIGHT PIPELINE TUPLES (mlx_working_buffers PER STEP)"
            }
            Self::SpeculativeSavepoint => {
                "TIER 4: SPECULATIVE SAVEPOINT BUFFERS (OPTIMISTIC DRAFT & VERIFY)"
            }
        }
    }
}

/// One typed column inside a model database table.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ColumnDescriptor {
    pub column_name: String,
    pub sql_type: String,
    pub constraint: Option<String>,
    pub comment: String,
}

/// One logical database table mapped directly to physical checkpoint tensors or
/// runtime state buffers, carrying three levels of progressive disclosure:
/// plain-English screen copy, SQL mental model, and raw tensor/DDL geometry.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct TableDescriptor {
    pub tier: StorageTier,
    pub table_name: String,
    /// Plain-English title shown first on Observatory cards (`docs/glossary.md`).
    #[serde(default)]
    pub plain_title: String,
    /// Friendly one-sentence explanation for non-ML users.
    #[serde(default)]
    pub plain_summary: String,
    /// Guided-tour identifiers (`facts_vs_reasoning`, `million_token_memory`,
    /// `knowledge_packs`) that highlight this table during interactive tours.
    #[serde(default)]
    pub tour_topics: Vec<String>,
    pub sql_role: String,
    /// Formal Astronomical memory area (`docs/glossary.md`).
    pub formal_memory_area: String,
    pub row_count_description: String,
    pub quantization_summary: String,
    pub storage_bytes: Option<u64>,
    pub per_token_or_fixed_note: Option<String>,
    pub columns: Vec<ColumnDescriptor>,
    pub partitioning_note: Option<String>,
}

/// Aggregate checkpoint and runtime byte accounting in binary gigabytes (`2^30`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MemoryFootprintSummary {
    pub total_checkpoint_bytes: u64,
    pub resident_text_bytes: u64,
    pub always_resident_core_bytes: u64,
    pub astro_expert_cache_complete_bytes: u64,
    pub ssd_ngram_table_bytes: u64,
    pub vision_tower_bytes: u64,
    pub fixed_recurrent_state_bytes: u64,
    pub kv_state_bytes_per_token: u64,
}

/// Complete four-tier SQL catalog emitted by `DESCRIBE SCHEMA`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DatabaseSchema {
    pub model_name: String,
    pub architecture_family: String,
    pub model_directory: String,
    pub vocabulary_size: u32,
    pub hidden_size: u32,
    pub layer_count: u32,
    pub maximum_context_tokens: u32,
    pub active_experts_per_token: u32,
    pub routed_experts_per_layer: u32,
    pub residual_lane_count: u32,
    pub footprint: MemoryFootprintSummary,
    pub tables: Vec<TableDescriptor>,
}
