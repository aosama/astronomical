//! Expert storage shared by every model family with sparse experts: the
//! quantized expert manifests, the bounded MLX reader, and the
//! retained-expert ownership records. It names no family type. The pure
//! safetensors-header parsing (over `memory-policy`'s `safetensors` and
//! `strict_json`) and the `astro_expert_cache` statistics are re-exported from
//! the policy crate.

#[cfg(feature = "direct-mlx")]
mod bounded_expert_reader;
#[cfg(feature = "direct-mlx")]
mod expert_slot_arrays;
#[cfg(feature = "direct-mlx")]
mod expert_slot_filler;
#[cfg(feature = "direct-mlx")]
mod expert_slot_page;
pub mod quantized_expert_manifest;
pub mod quantized_expert_validation;
mod retained_expert_ownership;
mod source_manifests;

#[cfg(test)]
mod quantized_expert_page_manifest_tests;
#[cfg(test)]
mod retained_expert_ownership_tests;

pub use memory_policy::expert_paging::AstroExpertCacheStatistics;
// Module re-export: qwen3_5_core reaches the parser by module path
// (`crate::expert_paging::safetensors_header::parse_safetensors_header`).
pub use memory_policy::expert_paging::safetensors_header;
pub use quantized_expert_manifest::{
    ExpertManifestError, ExpertPageRoutePartition, QuantizationMode, QuantizedExpertLayerPlan,
    QuantizedExpertPageManifest, QuantizedExpertShardManifest, QuantizedExpertSourceInterval,
    QuantizedExpertTensorRange, QuantizedTensorSource,
    build_quantized_expert_page_manifest_from_plan,
};
pub use quantized_expert_validation::{
    validate_expert_ids, validate_quantization_contract, validate_source_intervals,
    validate_virtual_intervals,
};
pub use retained_expert_ownership::{RetainedExpertReclamation, last_prefill_chunk_demand_weight};
pub use safetensors_header::{
    SafetensorsDtype, SafetensorsHeader, SafetensorsHeaderError, TensorHeaderEntry,
    parse_safetensors_header,
};

/// Family-owned expert payload retained by the shared RAM policy.
pub trait ExpertWeightPage: std::fmt::Debug {
    fn resident_payload_byte_count(&self) -> u64;
}
#[cfg(feature = "direct-mlx")]
pub use bounded_expert_reader::{
    ResidentTensorOverlay, load_quantized_expert_page,
    load_quantized_expert_page_with_resident_overlay,
};
#[cfg(feature = "direct-mlx")]
pub use expert_slot_arrays::{
    StreamedPageRouteArrays, build_streamed_page_route_arrays, expert_assignment_positions_array,
    pad_array_to_warm_capacity, rebuild_owned_affine_from_iter, remap_expert_page_slots,
    validate_expert_route_partition, write_owned_affine_row_into_slot,
    write_quantized_triple_into_slot, write_row_into_slot,
};
#[cfg(feature = "direct-mlx")]
pub use expert_slot_filler::ExpertSlotFiller;
#[cfg(feature = "direct-mlx")]
pub use expert_slot_page::{ExpertSlotPage, PreparedExpertPageViews};
#[cfg(feature = "direct-mlx")]
pub use source_manifests::{build_source_manifests, contiguous_selected_runs};
