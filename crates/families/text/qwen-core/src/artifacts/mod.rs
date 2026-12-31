mod artifact;
mod artifact_helpers;
mod artifact_inventory;
#[cfg(test)]
mod artifact_public_reason_tests;
pub mod atlas_artifact;
pub mod atlas_expert_layer_plans;
pub mod dense_mtp_head_sidecar;
#[cfg(any(test, feature = "test-support"))]
pub mod dense_mtp_head_test_support;
pub mod dense_tensor_spec;
#[cfg(feature = "direct-mlx")]
mod dtype_validation;
mod folded_ternary_artifact;
mod memory_geometry_measurements;
pub mod moe_mtp_head_tensor_spec;
mod optiq_metadata_validation;
pub mod quantized_expert_layer_plan;
pub mod qwen4_exp_mtp_tensor_spec;
pub mod qwen4_exp_tensor_spec;
#[cfg(feature = "direct-mlx")]
pub mod serving_artifact;
mod shard_index;
#[cfg(any(test, feature = "test-support"))]
pub mod shard_index_test_support;
pub mod tensor_spec;
mod validated_artifact;
mod vision_validation;

pub use super::configuration::{Qwen3_5Config, Qwen3_5ConfigError, Qwen3_5FeedForwardArchitecture};
pub use super::quantizations;
pub use super::quantizations::producers::optiq::{OptiQMetadata, OptiQMetadataError};
pub use super::vision::{Qwen3_5VisionConfig, vision_tensor_spec};
pub use artifact::{Qwen3_5ArtifactValidationError, Qwen3_5ArtifactValidator};
pub use atlas_expert_layer_plans::expert_layer_plans_for_validated_artifact;
#[cfg(feature = "direct-mlx")]
pub use dtype_validation::bound_dtype_matches_profile;
#[cfg(feature = "direct-mlx")]
pub use engine_core::expert_paging::{
    ExpertManifestError, QuantizationMode, QuantizedExpertLayerPlan, QuantizedTensorSource,
    SafetensorsDtype, build_quantized_expert_page_manifest_from_plan, load_quantized_expert_page,
};
pub use memory_geometry_measurements::{
    Qwen3_5MemoryGeometryError, model_memory_geometry_from_validated_artifact,
};
pub use model_discovery::families::qwen35::{
    DEFAULT_QWEN_ANE_MIXER_OUT_TILE_TOKENS, DEFAULT_QWEN_ANE_VISION_PATCH_BUCKETS,
    QWEN_ANE_PREFILL_FORMAT_VERSION, QWEN_ANE_PREFILL_MANIFEST_FILE_NAME,
    QWEN_ANE_VISION_FORMAT_VERSION, QWEN_ANE_VISION_MANIFEST_FILE_NAME,
    QwenAneAttentionInSliceManifest, QwenAneAttnGateSliceManifest, QwenAneMixerOutSliceManifest,
    QwenAnePrefillManifest, QwenAnePrefillWeightEncoding, QwenAneSharedExpertSliceManifest,
    QwenAneVisionAttentionTiling, QwenAneVisionManifest, QwenAneVisionWeightEncoding,
    ValidatedQwenAnePrefillSidecar, ValidatedQwenAneVisionSidecar,
};
pub use quantized_expert_layer_plan::{
    build_quantized_expert_layer_plan, build_quantized_expert_layer_plans,
};
pub use shard_index::{MAXIMUM_INDEX_BYTES, Qwen3_5ArtifactError, Qwen3_5ShardIndex};
pub use tensor_spec::qwen3_5_language_tensor_profiles;
#[cfg(feature = "direct-mlx")]
pub use tensor_spec::qwen3_5_resident_language_tensor_profiles;
pub use validated_artifact::ValidatedQwen3_5Artifact;
