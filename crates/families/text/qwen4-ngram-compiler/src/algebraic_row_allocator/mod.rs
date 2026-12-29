//! Pure-Rust Stage-1b expression×N-gram mapping matrix and closed-form ridge row allocator
//! (`EngramEdit` `arXiv:2610.10533` §3.2–3.3, issue #3599 Phase 3 / Option B).

pub mod allocator;
pub mod representatives;
pub mod ridge_solver;

pub use allocator::{
    AlgebraicRowAllocationOutcome, AlgebraicRowAllocationRequest, BIGRAM_REUSE_PENALTY_MULTIPLIER,
    ClusterDeltaTarget, DEFAULT_STAGE1B_TRIGRAM_LAMBDA, RowAllocationDiagnostics,
    allocate_ngram_rows_algebraically,
};
pub use representatives::{
    assign_answer_clusters, locate_prompt_pulse_positions, select_stage1a_representative_indices,
};
pub use ridge_solver::{MappingIncidenceRow, clamp_row_deltas_rms, solve_ridge_mapping_system};
