//! Worker command loop, idle dispatch, memory ceilings/ledgers, AGX keep-alive,
//! fatal containment, and shared active-request state.

pub(in crate::engine_backed_worker) mod agx_residency_keep_alive;
pub(in crate::engine_backed_worker) mod command_inbox;
pub(in crate::engine_backed_worker) mod fatal;
pub(in crate::engine_backed_worker) mod forward_pass_memory;
pub(in crate::engine_backed_worker) mod idle_command;
pub(in crate::engine_backed_worker) mod memory_ledger_snapshot;
pub(in crate::engine_backed_worker) mod memory_limit;
pub(in crate::engine_backed_worker) mod protocol;
pub(in crate::engine_backed_worker) mod support;
