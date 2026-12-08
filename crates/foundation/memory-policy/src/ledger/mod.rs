//! The memory ledger: one owner for the whole MLX limit (issue #2221).
//!
//! Every byte under the limit belongs to exactly one named account. The
//! accounts that have to exist come first: the weights that never stream,
//! the conversation's stored state, one layer's MLX working buffers, the slots a
//! streamed layer is read into, any short-lived leases, and a safety margin.
//! Whatever is left is the capacity for kept weights. Nothing sets that
//! capacity directly; it is always the remainder, so it can only change when
//! one of the accounts in front of it changes.
//!
//! The ledger is arithmetic over numbers the engine hands it. It samples no
//! runtime and keeps no weights, which is why a whole request's memory
//! behaviour can be replayed in a test without a model.
//!
//! - `phase` — what the model is doing, as far as memory is concerned.
//! - `model_shape` — what a loaded model occupies and could keep.
//! - `mlx_working_buffers` — the measured MLX working buffers of one layer, by phase.
//! - `lease` — short-lived needs outside the normal pattern.
//! - `accounts` — the accounts at one instant and the rule that composes them.
//! - `memory_ledger` — the accounts' arithmetic: the events that change them.
//! - `governor` — the one owner an engine talks to: every event answers
//!   with the kept-weight capacity now in force.
//! - `reconciliation` — the ledger compared with what MLX reports.
//! - `system_wired_ceiling` — how much of the limit to leave unused so macOS
//!   keeps MLX's memory wired.

pub mod accounts;
pub mod governor;
pub mod lease;
pub mod memory_ledger;
pub mod mlx_working_buffers;
pub mod model_shape;
pub mod phase;
pub mod reconciliation;
pub mod sparse_kv_offload;
pub mod system_wired_ceiling;
pub mod wired_outside_mlx_window;

pub use accounts::LedgerAccounts;
pub use governor::{
    KeptWeightCapacity, LedgerReading, MAXIMUM_REDO_ATTEMPT_COUNT, MeasuredStep, MemoryGovernor,
    RedoAttempt, StepVerdict,
};
pub use lease::{LeaseId, LeasePurpose};
pub use memory_ledger::{MemoryLedger, MemoryLedgerError};
pub use mlx_working_buffers::{MlxWorkingBufferMeasurements, MlxWorkingBufferReserve};
pub use model_shape::ModelMemoryShape;
pub use phase::LedgerPhase;
pub use reconciliation::{HeldMemory, LedgerReconciliation};
pub use sparse_kv_offload::{
    MINIMUM_WORKING_SET_HEADROOM_MULTIPLIER, SparseKvOffloadBudgetError,
    SparseKvOffloadBudgetInputs, SparseKvOffloadGeometry, SparseKvRetentionMode,
    plan_sparse_kv_offload_budget,
};
