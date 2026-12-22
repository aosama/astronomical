//! Worker idle lifecycle: periodic idle ticks, automatic idle model unloading,
//! and deferred idle maintenance draining.

pub(crate) mod idle_drain;
pub(super) mod idle_iteration;
pub(crate) mod idle_model_unload;
