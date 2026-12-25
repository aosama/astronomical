//! Typed request and report structs for `INSERT`, `UPDATE`, `DELETE`, and
//! `SELECT` queries across any [`crate::ModelDatabaseBackend`].

use serde::{Deserialize, Serialize};

use crate::explain::PredictedTokenCandidate;
use crate::patch::{ConflictResolution, ExecutionMode, PatchOperation, RelationCardinality};

/// Request payload for `INSERT`, `UPDATE`, or `DELETE` into a `.patch.json`
/// sidecar.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MutationRequest {
    pub subject: String,
    pub relation: String,
    pub object_text: String,
    pub cardinality: RelationCardinality,
    pub conflict_resolution: ConflictResolution,
    pub operation: PatchOperation,
    pub target_layer: usize,
    pub memory_limit_binary_gb: u64,
}

/// Summary returned after committing one DML mutation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MutationOutcome {
    pub record_id: u64,
    pub operation_verb: String,
    pub cardinality: RelationCardinality,
    pub target_layer: usize,
    pub alpha: f32,
    pub beta: f32,
    pub way2_statement: String,
    pub base_top_prediction: Option<PredictedTokenCandidate>,
}

/// Request payload for Dual-Engine `SELECT`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SelectRequest {
    pub prompt: String,
    pub mode: ExecutionMode,
    pub top_k_tokens: usize,
    pub generate_tokens: usize,
    pub memory_limit_binary_gb: u64,
}

/// Telemetry of one Way 1 Virtual 257th Expert firing during `SELECT`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TriggeredVirtualExpert {
    pub record_id: u64,
    pub layer_index: usize,
    pub cosine_score: f32,
    pub gate_strength: f32,
}

/// Complete output of `model-sql select`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SelectReport {
    pub model_name: String,
    pub mode: ExecutionMode,
    pub prompt: String,
    pub way2_prefix_applied: bool,
    pub triggered_way1_experts: Vec<TriggeredVirtualExpert>,
    pub top_predictions: Vec<PredictedTokenCandidate>,
    pub generated_continuation: String,
}
