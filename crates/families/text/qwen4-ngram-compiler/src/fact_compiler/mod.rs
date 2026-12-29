//! Module declarations and re-exports for the differentiable Qwen4 Layer-1 N-gram `EngramEdit` fact compiler.

pub mod delta_batch_prep;
pub mod delta_stage0_preopen;
pub mod delta_ste_repair;
pub mod delta_target_solver;
pub mod engram_edit_stage0;
pub mod engram_edit_stage2;
pub mod engram_edit_stage2_local;
pub mod engram_edit_stage2_teacher;
pub mod head_row_aliasing;
pub mod kl_preservation;
pub mod optimizer;
pub mod ple_gate_invariance;
pub mod row_bindings;
pub mod sequence_objective;
pub mod sequence_span_loss;
pub mod ste_quantize;

pub use engram_edit_stage2::compile_facts_via_engram_edit;
pub use optimizer::{
    CompiledRowPayload, FactCompileOutcome, compile_sequence_subset_into_ngram_rows,
};
