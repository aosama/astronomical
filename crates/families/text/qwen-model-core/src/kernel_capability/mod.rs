//! The Qwen 3.5 family's custom Metal kernel probes: shared probes live in
//! `engine_core::kernel_capability_probes` and Qwen-specific probes live here.
//! The family-neutral verdict registry lives in
//! `engine_core::kernel_capability_registry`; this family's probe list is in
//! `family_probes`.

#[cfg(feature = "direct-mlx")]
mod family_probes;
#[cfg(feature = "direct-mlx")]
pub mod prism_hadamard_probes;
#[cfg(all(test, feature = "direct-mlx"))]
mod probe_test_runtime;

#[cfg(feature = "direct-mlx")]
pub use engine_core::kernel_capability_probes::{
    GATED_DELTA_BOUNDARY_CHECKPOINT, GATED_DELTA_SEQUENCE, GDN_DECODE_PREWORK, GDN_TREE_PREWORK,
    GdnTreePreworkProbe, QUANTIZED_KV_ATTENTION, ROW_BATCHED_MATMUL, SORTED_EXPERT_MATMUL,
    SORTED_EXPERT_SHARED_COMBINATION, SORTED_EXPERT_TILED_MATMUL, SORTED_EXPERT_TILED_MATMUL_2BIT,
    SORTED_EXPERT_TILED_MATMUL_5BIT, SORTED_EXPERT_TILED_MATMUL_6BIT,
    SORTED_EXPERT_TILED_MATMUL_8BIT, SORTED_EXPERT_TILED_MATMUL_FAMILIES,
    SORTED_EXPERT_WEIGHTED_SUM, SortedExpertWeightedSumProbe, gated_delta_probes,
    gdn_tree_prework_probe, quantized_kv_attention_probe, row_batched_matmul_probe,
    sorted_expert_matmul_probe, sorted_expert_shared_combination_probe,
    sorted_expert_tiled_matmul_probe, sorted_expert_weighted_sum_probe,
};
#[cfg(feature = "direct-mlx")]
pub use engine_core::kernel_capability_registry::install_forced_worker_verdicts_for_tests;
pub use engine_core::kernel_capability_registry::{
    CustomKernelVerdict, CustomMetalKernelFamily, CustomMetalKernelProbe, KernelCapabilityError,
    KernelUnsupportedReason, WorkerKernelCapabilities, validate_probe_outputs,
};
#[cfg(feature = "direct-mlx")]
pub use family_probes::worker_process_kernel_capabilities;
#[cfg(feature = "direct-mlx")]
pub use prism_hadamard_probes::PRISM_HADAMARD_SIGNED_ROTATION;
