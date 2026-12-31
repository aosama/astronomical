//! Family-agnostic memory governance state, lease policy arithmetic, ledger
//! shape construction, and load-time layer probe shapes.

mod governed_leases;
mod governed_memory;
mod layer_probe_shape;
mod memory_governance_helpers;
mod model_memory_shape;

pub use governed_leases::{
    layer_major_group_workspace_budget_bytes, prompt_read_ahead_mlx_buffer_cache_headroom_bytes,
};
pub use governed_memory::{CompletedForwardMemoryReadings, GovernedMemory};
pub use layer_probe_shape::LayerProbeShape;
pub use memory_governance_helpers::{
    ExpertTableTrim, larger_of_what_was_measured, ledger_phase_for, log_ledger_reading,
};
pub use model_memory_shape::{dense_model_memory_shape, sparse_model_memory_shape};
