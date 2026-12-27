//! Module declarations and re-exports for the differentiable Qwen4 Layer-1 N-gram `EngramEdit` fact compiler.

pub mod engram_edit_stage0;
pub mod engram_edit_stage2;
pub mod optimizer;
pub mod row_bindings;
pub mod sequence_objective;
pub mod ste_quantize;

pub use engram_edit_stage2::compile_facts_via_engram_edit;
pub use optimizer::{
    CompiledRowPayload, FactCompileOutcome, compile_sequence_subset_into_ngram_rows,
};
