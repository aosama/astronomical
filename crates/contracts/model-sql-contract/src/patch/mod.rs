//! Dual-engine LSM-Tree patch sidecar (`Way 1` Parametric Virtual 257th Expert
//! and `Way 2` State Cartridge records) for transactional `INSERT`, `UPDATE`,
//! `DELETE`, and `SELECT` over frozen sparse MoE checkpoints (`#3451`).

pub mod patch_store;
pub mod virtual_expert_math;

#[cfg(test)]
mod patch_store_tests;

pub use patch_store::{
    ConflictResolution, DEFAULT_COSINE_THRESHOLD, ExecutionMode, KnowledgeEntryKind,
    ModelPatchStore, PatchFactRecord, PatchOperation, QWEN4_DEFAULT_FACT_LAYER,
    RelationCardinality, SuppressedTokenVariant, VirtualExpertEntry, render_patch_table,
};
pub use virtual_expert_math::{
    VirtualExpertMatch, build_way2_cartridge_prefix, collect_matching_retraction_token_ids,
    cosine_similarity, evaluate_virtual_expert_delta, format_knowledge_pack_statement,
    normalize_unit_vector,
};
