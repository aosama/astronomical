//! Disk-only Qwen 4 (`DESCRIBE SCHEMA`) inspector.
//!
//! Validates a local checkpoint folder through Astronomical's own
//! [`Qwen3_5ArtifactValidator`] and reads SafeTensors headers + memory geometry
//! without allocating GPU memory or loading weight payloads.

use std::path::Path;

use artifact_validation::TensorSemanticRole;
use qwen35::qwen3_5_core::configuration::{
    Qwen3_5Config, Qwen4ArchitectureVariant, Qwen4ExpArchitecture,
};
use qwen35::qwen3_5_core::quantizations::mlx_quantization::ModuleQuantizationProfile;
use qwen35::{
    Qwen3_5ArtifactValidator, Qwen3_5FeedForwardArchitecture, ValidatedQwen3_5Artifact,
    model_memory_geometry_from_validated_artifact,
};

use crate::backend::ModelSqlError;
use crate::schema::{DatabaseSchema, MemoryFootprintSummary};

use super::schema_inspector_tables::build_qwen4_tables;

/// Validator output budget used purely to satisfy artifact validation; schema
/// inspection never decodes tokens.
const SCHEMA_VALIDATION_MAX_OUTPUT_TOKENS: u32 = 4_096;

/// Inspects a local Qwen 4 checkpoint directory on disk and builds its
/// four-tier [`DatabaseSchema`].
pub fn describe_qwen4_schema(model_directory: &Path) -> Result<DatabaseSchema, ModelSqlError> {
    if !model_directory.is_dir() {
        return Err(ModelSqlError::MissingModelDirectory {
            path: model_directory.display().to_string(),
        });
    }
    let validated_artifact = Qwen3_5ArtifactValidator::new()
        .validate(model_directory, SCHEMA_VALIDATION_MAX_OUTPUT_TOKENS)
        .map_err(|validation_error| ModelSqlError::ArtifactValidation {
            detail: validation_error.to_string(),
        })?;
    let architecture = require_qwen4_moe_architecture(validated_artifact.config())?;
    let footprint = compute_qwen4_footprint(&validated_artifact, model_directory)?;
    let tables = build_qwen4_tables(
        &validated_artifact,
        model_directory,
        architecture,
        &footprint,
    );
    let model_name = model_directory
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| validated_artifact.model_id().to_owned());
    let config = validated_artifact.config();
    Ok(DatabaseSchema {
        model_name,
        architecture_family: architecture_family_label(architecture.variant),
        model_directory: model_directory.display().to_string(),
        vocabulary_size: config.vocabulary_size(),
        hidden_size: config.hidden_size(),
        layer_count: config.layer_count(),
        maximum_context_tokens: config.maximum_position_count(),
        active_experts_per_token: config.experts_per_token(),
        routed_experts_per_layer: config.expert_count(),
        residual_lane_count: architecture.residual_lane_count,
        footprint,
        tables,
    })
}

pub(super) fn format_quantization_profile(profile: ModuleQuantizationProfile) -> String {
    if profile.is_unquantized() {
        "BF16 unquantized".to_owned()
    } else if profile.is_jangtq2_codebook() {
        format!("{}-bit jangtq2 codebook", profile.bits)
    } else {
        format!("{}-bit affine (group={})", profile.bits, profile.group_size)
    }
}

pub(super) fn compute_fixed_deltanet_state_bytes(config: &Qwen3_5Config) -> u64 {
    let full_attention_count = config.full_attention_decoder_layer_indexes().len() as u64;
    let linear_layer_count = u64::from(config.layer_count()).saturating_sub(full_attention_count);
    // Each Gated DeltaNet layer stores an FP32 `[linear_v_heads, k_dim, v_dim]`
    // recurrent matrix plus a BF16 short convolution window `(conv_k - 1) * conv_dim`.
    let recurrent_bytes_per_layer = u64::from(config.linear_value_head_count())
        * u64::from(config.linear_key_head_dimension())
        * u64::from(config.linear_value_head_dimension())
        * 4;
    let convolution_slots = u64::from(
        config
            .linear_convolution_kernel_dimension()
            .saturating_sub(1),
    );
    let convolution_bytes_per_layer =
        convolution_slots * u64::from(config.linear_convolution_dimension()) * 2;
    linear_layer_count * (recurrent_bytes_per_layer + convolution_bytes_per_layer)
}

pub(super) fn compute_kv_bytes_per_token(config: &Qwen3_5Config) -> u64 {
    let full_attention_count = config.full_attention_decoder_layer_indexes().len() as u64;
    // Key + Value in BF16 (2 bytes each) across every full-attention layer.
    full_attention_count
        * 2
        * u64::from(config.key_value_head_count())
        * u64::from(config.head_dimension())
        * 2
}

fn require_qwen4_moe_architecture(
    config: &Qwen3_5Config,
) -> Result<Qwen4ExpArchitecture, ModelSqlError> {
    let Some(architecture) = config.qwen4_exp_architecture() else {
        return Err(ModelSqlError::UnsupportedArchitecture {
            detail:
                "checkpoint is Qwen 3.5 rather than Qwen 4 (missing qwen4_exp / qwen4_moe fields)"
                    .to_owned(),
        });
    };
    if config.feed_forward_architecture() != Qwen3_5FeedForwardArchitecture::MixtureOfExperts {
        return Err(ModelSqlError::UnsupportedArchitecture {
            detail: "expected sparse Mixture-of-Experts feed-forward architecture".to_owned(),
        });
    }
    Ok(architecture)
}

fn compute_qwen4_footprint(
    validated_artifact: &ValidatedQwen3_5Artifact,
    model_directory: &Path,
) -> Result<MemoryFootprintSummary, ModelSqlError> {
    let config = validated_artifact.config();
    let (memory_geometry, _startup_transient_bytes) =
        model_memory_geometry_from_validated_artifact(validated_artifact, model_directory)
            .map_err(|geometry_error| ModelSqlError::ArtifactValidation {
                detail: geometry_error.to_string(),
            })?;
    let total_text_bytes = validated_artifact
        .text_weight_payload_bytes()
        .unwrap_or_else(|| validated_artifact.total_payload_bytes());
    let resident_text_bytes = validated_artifact
        .resident_text_weight_payload_bytes()
        .unwrap_or(total_text_bytes);
    let ssd_ngram_table_bytes = total_text_bytes.saturating_sub(resident_text_bytes);
    let vision_tower_bytes = validated_artifact
        .payload_bytes_for_semantic_role(TensorSemanticRole::Vision)
        .unwrap_or(0);
    Ok(MemoryFootprintSummary {
        total_checkpoint_bytes: validated_artifact.total_payload_bytes(),
        resident_text_bytes,
        always_resident_core_bytes: memory_geometry.model_core_payload_bytes,
        astro_expert_cache_complete_bytes: memory_geometry.complete_expert_payload_bytes,
        ssd_ngram_table_bytes,
        vision_tower_bytes,
        fixed_recurrent_state_bytes: compute_fixed_deltanet_state_bytes(config),
        kv_state_bytes_per_token: compute_kv_bytes_per_token(config),
    })
}

pub(super) fn architecture_family_label(variant: Qwen4ArchitectureVariant) -> String {
    match variant {
        Qwen4ArchitectureVariant::FlashNext => "Qwen4 Flash-Next (qwen4_exp)".to_owned(),
        Qwen4ArchitectureVariant::Qwen4Moe => "Qwen4 MoE (qwen4_moe)".to_owned(),
    }
}
