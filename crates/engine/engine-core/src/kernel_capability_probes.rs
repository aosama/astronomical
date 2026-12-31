//! Shared custom Metal kernel capability probes built on `model-primitives`.
//!
//! Named `kernel_capability_probes` at the crate root (beside
//! `kernel_capability_registry` and `kernel_capability_report`) so
//! `model-serving`'s glob re-export of both `engine_core::*` and `qwen35::*`
//! does not collide on `qwen35::kernel_capability`.

#[path = "kernel_capability/gated_delta_probes.rs"]
pub mod gated_delta_probes;
#[path = "kernel_capability/gdn_tree_prework_probe.rs"]
pub mod gdn_tree_prework_probe;

pub use gated_delta_probes::{
    GATED_DELTA_BOUNDARY_CHECKPOINT, GATED_DELTA_SEQUENCE, GDN_DECODE_PREWORK,
    GatedDeltaBoundaryCheckpointProbe, GatedDeltaSequenceProbe, GdnDecodePreworkProbe,
};
pub use gdn_tree_prework_probe::{GDN_TREE_PREWORK, GdnTreePreworkProbe};
