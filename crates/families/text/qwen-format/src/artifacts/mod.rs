mod artifact_inventory;
mod artifact_traits;
pub mod dense_tensor_spec;
#[cfg(feature = "direct-mlx")]
mod dtype_validation;
pub mod memory_geometry;
pub mod moe_mtp_head_tensor_spec;
pub mod quantized_expert_layer_plan;
pub mod qwen4_exp_tensor_spec;
mod shard_index;
#[cfg(any(test, feature = "test-support"))]
pub mod shard_index_test_support;
pub mod sharded_validation;
pub mod tensor_spec;
pub mod validated_core;
pub mod validated_sources;

pub use super::configuration::{Qwen3_5Config, Qwen3_5ConfigError, Qwen3_5FeedForwardArchitecture};
pub use super::quantizations;
pub use super::quantizations::producers::optiq::{OptiQMetadata, OptiQMetadataError};
pub use super::vision::{Qwen3_5VisionConfig, vision_tensor_spec};
pub use artifact_inventory::{build_index_tensor_inventory, source_id_by_file_name};
pub use artifact_traits::QwenFormatArtifact;
#[cfg(feature = "direct-mlx")]
pub use artifact_traits::QwenVisionSidecarArtifact;
#[cfg(feature = "direct-mlx")]
pub use dtype_validation::bound_dtype_matches_profile;
pub use memory_geometry::{QwenMemoryGeometryError, measure_qwen_moe_memory_geometry};
pub use quantized_expert_layer_plan::{
    build_quantized_expert_layer_plan, build_quantized_expert_layer_plan_with_stored_names,
    build_quantized_expert_layer_plan_with_stored_names_and_safetensors_header_cache,
    build_quantized_expert_layer_plans,
};
pub use shard_index::{MAXIMUM_INDEX_BYTES, Qwen3_5ArtifactError, Qwen3_5ShardIndex};
pub use tensor_spec::qwen3_5_language_tensor_profiles;
#[cfg(feature = "direct-mlx")]
pub use tensor_spec::qwen3_5_resident_language_tensor_profiles;
pub use validated_core::{
    ValidatedQwenArtifactCore, captured_required_bytes, collect_qwen_recognized_profiles,
    directory_declares_model_type, has_validated_vision_tower, parse_qwen_shard_index,
    read_validated_required_file_bytes, required_file_profile, validate_qwen_shard_sources,
    validate_required_files_with_optional_generation_config, validate_sharded_qwen_required_files,
};

pub use artifact_validation::derive_revision_from_config_bytes;
