//! Worker process lifecycle: launch, containment, replacement, and model swap.

pub mod child;
pub mod containment;
pub mod crash_loop_guard;
pub mod exit_description;
pub mod failure_relaunch;
pub mod full_duplex_ipc;
pub mod load_deadline;
pub mod metal_residency_refresh;
pub mod model_swap;
pub mod relaunch_memory;
pub mod replacement;
pub mod startup_runtime;
pub mod stderr_tail;
