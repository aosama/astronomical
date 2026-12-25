//! Model-agnostic request, result, and rendering types for Knowledge Pack
//! mutations and conversational/completion `SELECT` (`#3451`, `#3516`, `#3517`).

pub mod dml_renderer;
pub mod dml_types;

#[cfg(test)]
mod dml_renderer_tests;

pub use dml_renderer::{render_mutation_outcome, render_select_report};
pub use dml_types::{
    AnswerProvenance, AnswerProvenanceKind, MutationOutcome, MutationRequest, PromptFraming,
    SelectReport, SelectRequest, TriggeredVirtualExpert,
};
