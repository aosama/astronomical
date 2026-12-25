//! Structured query-plan nodes and runtime telemetry emitted by `EXPLAIN ANALYZE`.

use serde::{Deserialize, Serialize};

/// Configuration for one opt-in `EXPLAIN ANALYZE` diagnostic execution.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ExplainAnalyzeOptions {
    pub prompt: String,
    /// Number of top next-token candidates returned by `FULL-CATALOG RANK`.
    pub top_k_tokens: usize,
    /// Whether to run Logit Lens (`hyper_connection_mixer` -> `lm_head`) after
    /// each decoder layer to show where the answer crystallizes.
    pub enable_logit_lens: bool,
    /// Optional MLX memory ceiling in binary gigabytes (`2^30` bytes).
    pub memory_limit_binary_gb: u64,
    /// Optional layer filter (when `Some`, prints detailed operator nodes only
    /// for layers in this inclusive range while still executing the full stack).
    pub layer_filter_start: Option<usize>,
    pub layer_filter_end: Option<usize>,
}

impl Default for ExplainAnalyzeOptions {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            top_k_tokens: 5,
            enable_logit_lens: false,
            memory_limit_binary_gb: 26,
            layer_filter_start: None,
            layer_filter_end: None,
        }
    }
}

/// Intention-revealing SQL operator taxonomy replacing opaque ML terminology.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum OperatorKind {
    PkLookup,
    NgramHashLookup,
    BusRead,
    RollingUpsert,
    BrinHistoryJoin,
    ShardRouterLimitK,
    FinalBusMerge,
    FullCatalogRank,
}

impl OperatorKind {
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::PkLookup => "PK LOOKUP",
            Self::NgramHashLookup => "NGRAM HASH LOOKUP",
            Self::BusRead => "BUS READ",
            Self::RollingUpsert => "ROLLING UPSERT",
            Self::BrinHistoryJoin => "BRIN-INDEXED HISTORY JOIN",
            Self::ShardRouterLimitK => "SHARD ROUTER LIMIT K",
            Self::FinalBusMerge => "FINAL BUS MERGE",
            Self::FullCatalogRank => "FULL-CATALOG RANK",
        }
    }
}

/// One routed MoE expert selected for the inspected token position.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoutedExpertSelection {
    pub expert_id: u32,
    pub router_weight: f32,
}

/// One prime-hashed row lookup performed by Qwen 4's Layer-1 N-gram table.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct NgramLookupRow {
    pub head_index: u32,
    pub ngram_order: u32,
    pub global_row_id: u64,
    pub shard_index: usize,
    pub shard_local_row: u64,
}

/// Aggregate retention (`exp(g)`) and write (`beta`) gate statistics across all
/// Gated DeltaNet heads for the inspected token.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeltaNetGateStats {
    pub head_count: usize,
    pub retention_mean: f32,
    pub retention_min: f32,
    pub retention_max: f32,
    pub write_beta_mean: f32,
    pub write_beta_max: f32,
}

/// Sparse full-attention BRIN indexer statistics for the inspected token.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct BrinJoinStats {
    pub total_context_tokens: usize,
    pub indexer_budget_tokens: u32,
    pub compress_ratio_tokens: u32,
    pub brin_pruning_engaged: bool,
    pub complete_blocks_available: usize,
    pub blocks_kept: usize,
}

/// One ranked vocabulary candidate from `FULL-CATALOG RANK` (`lm_head`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PredictedTokenCandidate {
    pub rank: usize,
    pub token_id: u32,
    pub decoded_text: String,
    pub logit: f32,
    pub probability: f32,
}

/// Intermediate Logit Lens snapshot captured after one decoder layer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LogitLensLayerSnapshot {
    pub layer_index: usize,
    pub top_candidates: Vec<PredictedTokenCandidate>,
}

/// One node in the executed SQL query plan.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QueryPlanNode {
    pub operator: OperatorKind,
    pub layer_index: Option<usize>,
    pub table_name: String,
    pub elapsed_millis: f64,
    pub weight_bytes_scanned: u64,
    pub effective_bandwidth_gb_per_second: f64,
    pub summary_detail: String,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub routed_experts: Vec<RoutedExpertSelection>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shared_expert_gate: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lane_write_back_weights: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ngram_lookup_rows: Option<Vec<NgramLookupRow>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub deltanet_gate_stats: Option<DeltaNetGateStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub brin_join_stats: Option<BrinJoinStats>,
}

impl QueryPlanNode {
    /// Builds a query-plan node with computed binary `GB/s` bandwidth and empty
    /// optional telemetry fields ready for operator-specific enrichment.
    #[must_use]
    pub fn new(
        operator: OperatorKind,
        layer_index: Option<usize>,
        table_name: impl Into<String>,
        elapsed_millis: f64,
        weight_bytes_scanned: u64,
        summary_detail: impl Into<String>,
    ) -> Self {
        Self {
            operator,
            layer_index,
            table_name: table_name.into(),
            elapsed_millis,
            weight_bytes_scanned,
            effective_bandwidth_gb_per_second:
                crate::binary_units::effective_bandwidth_binary_gb_per_second(
                    weight_bytes_scanned,
                    elapsed_millis,
                ),
            summary_detail: summary_detail.into(),
            routed_experts: Vec::new(),
            shared_expert_gate: None,
            lane_write_back_weights: None,
            ngram_lookup_rows: None,
            deltanet_gate_stats: None,
            brin_join_stats: None,
        }
    }
}

/// Complete `EXPLAIN ANALYZE` report for one diagnostic prompt pass.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExplainAnalyzeReport {
    pub model_name: String,
    pub architecture_family: String,
    pub prompt: String,
    pub prompt_token_ids: Vec<u32>,
    pub prompt_token_texts: Vec<String>,
    pub inspected_token_position: usize,
    pub total_elapsed_millis: f64,
    pub total_weight_bytes_scanned: u64,
    pub aggregate_bandwidth_gb_per_second: f64,
    pub plan_nodes: Vec<QueryPlanNode>,
    pub final_predictions: Vec<PredictedTokenCandidate>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub logit_lens: Vec<LogitLensLayerSnapshot>,
}
