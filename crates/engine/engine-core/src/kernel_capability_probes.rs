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
#[path = "kernel_capability/quantized_kv_attention_probe.rs"]
pub mod quantized_kv_attention_probe;
#[path = "kernel_capability/row_batched_matmul_probe.rs"]
pub mod row_batched_matmul_probe;
#[path = "kernel_capability/sorted_expert_matmul_probe.rs"]
pub mod sorted_expert_matmul_probe;
#[path = "kernel_capability/sorted_expert_shared_combination_probe.rs"]
pub mod sorted_expert_shared_combination_probe;
#[path = "kernel_capability/sorted_expert_tiled_matmul_probe.rs"]
pub mod sorted_expert_tiled_matmul_probe;
#[path = "kernel_capability/sorted_expert_weighted_sum_probe.rs"]
pub mod sorted_expert_weighted_sum_probe;

pub use gated_delta_probes::{
    GATED_DELTA_BOUNDARY_CHECKPOINT, GATED_DELTA_SEQUENCE, GDN_DECODE_PREWORK,
    GatedDeltaBoundaryCheckpointProbe, GatedDeltaSequenceProbe, GdnDecodePreworkProbe,
};
pub use gdn_tree_prework_probe::{GDN_TREE_PREWORK, GdnTreePreworkProbe};
pub use quantized_kv_attention_probe::QUANTIZED_KV_ATTENTION;
pub use row_batched_matmul_probe::ROW_BATCHED_MATMUL;
pub use sorted_expert_matmul_probe::SORTED_EXPERT_MATMUL;
pub use sorted_expert_shared_combination_probe::SORTED_EXPERT_SHARED_COMBINATION;
pub use sorted_expert_tiled_matmul_probe::{
    SORTED_EXPERT_TILED_MATMUL, SORTED_EXPERT_TILED_MATMUL_2BIT, SORTED_EXPERT_TILED_MATMUL_5BIT,
    SORTED_EXPERT_TILED_MATMUL_6BIT, SORTED_EXPERT_TILED_MATMUL_8BIT,
    SORTED_EXPERT_TILED_MATMUL_FAMILIES,
};
pub use sorted_expert_weighted_sum_probe::{
    SORTED_EXPERT_WEIGHTED_SUM, SortedExpertWeightedSumProbe,
};

#[cfg(test)]
mod probe_test_runtime {
    use runtime_integration::{MlxMemoryLimits, MlxRuntime};

    pub(super) fn probe_test_runtime() -> MlxRuntime {
        MlxRuntime::initialize(
            MlxMemoryLimits::new(512 * 1024 * 1024, 512 * 1024 * 1024)
                .expect("the probe test memory limits are valid"),
        )
        .expect("the direct MLX runtime initializes")
    }
}
