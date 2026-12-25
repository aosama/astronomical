//! Model-agnostic request, result, and rendering types for transactional
//! `INSERT`, `UPDATE`, Tombstone `DELETE`, and Dual-Engine `SELECT` (`#3451`).

pub mod dml_renderer;
pub mod dml_types;

#[cfg(test)]
mod dml_renderer_tests;

pub use dml_renderer::{render_mutation_outcome, render_select_report};
pub use dml_types::{
    MutationOutcome, MutationRequest, SelectReport, SelectRequest, TriggeredVirtualExpert,
};
