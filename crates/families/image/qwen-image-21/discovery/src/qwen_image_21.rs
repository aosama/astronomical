//! Discovery for the reviewed Qwen-Image-2.1 MLX diffusion pipeline.
//!
//! The pipeline contains three independently owned components. Discovery proves their public
//! identities, geometry, safetensors inventory, and license provenance without claiming that an
//! engine can execute them.

use std::path::Path;

use model_discovery::ModelFamily;

use thiserror::Error;

use crate::qwen_image_21_documents::{
    PipelineIndex, QwenImage21TextEncoderGeometry, QwenImage21TransformerGeometry,
    QwenImage21VaeGeometry,
};
use model_discovery::bounded_artifact_file;
use model_discovery::model_card_front_matter::has_front_matter_value;
use model_discovery::{
    DiffusionPipelineConfigurationFailure, DiffusionPipelineGeometryChecks,
    FlowMatchSchedulerProfile, ImageDirectoryEvidence, ImageGenerationCapabilities,
    IndexedSafetensorsMeasurementError, ModelLicense, classifies_pipeline_index_with,
    measure_indexed_safetensors_component_bytes, pipeline_provenance,
    require_bounded_nonempty_sidecars, verify_diffusion_pipeline_geometries,
};

const CANONICAL_MODEL_ID: &str = "Qwen-Image-2.1-MLX-4bit";
const PROVIDER_MODEL_ID: &str = "mlx-community/Qwen-Image-2.1-MLX-4bit";
const PIPELINE_CLASS_NAME: &str = "QwenImage21Pipeline";
const MAXIMUM_JSON_BYTES: u64 = 4 * 1024 * 1024;
/// The scheduler settings the reviewed build ships with.
const REVIEWED_SCHEDULER_PROFILE: FlowMatchSchedulerProfile = FlowMatchSchedulerProfile {
    max_image_seq_len: 8192,
    max_shift: 0.9,
    shift: 1.0,
    shift_terminal: Some(0.02),
};
const MAXIMUM_COMPONENT_INDEX_BYTES: u64 = 32 * 1024 * 1024;
const MAXIMUM_SIDECAR_BYTES: u64 = 64 * 1024 * 1024;
const MAXIMUM_README_BYTES: u64 = 256 * 1024;
const REQUIRED_PROCESSOR_FILES: [&str; 9] = [
    "processor/added_tokens.json",
    "processor/chat_template.jinja",
    "processor/merges.txt",
    "processor/preprocessor_config.json",
    "processor/special_tokens_map.json",
    "processor/tokenizer.json",
    "processor/tokenizer_config.json",
    "processor/video_preprocessor_config.json",
    "processor/vocab.json",
];
const REVIEWED_COMPONENTS: [(&str, &str, &str); 3] = [
    (
        "text_encoder",
        "Qwen3VLForConditionalGeneration",
        "text encoder",
    ),
    (
        "transformer",
        "QwenImage21Transformer2DModel",
        "transformer",
    ),
    ("vae", "AutoencoderKLQwenImage21", "VAE"),
];

/// Bounded, path-free rejection for a package that does not prove the reviewed T2I profile.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum QwenImage21DirectoryVerificationError {
    #[error("Qwen-Image-2.1 pipeline index is missing, malformed, oversized, or unsupported")]
    InvalidPipelineIndex,
    #[error("Qwen-Image-2.1 transformer configuration does not match the reviewed profile")]
    InvalidTransformerConfiguration,
    #[error("Qwen-Image-2.1 text encoder configuration does not match the reviewed profile")]
    InvalidTextEncoderConfiguration,
    #[error("Qwen-Image-2.1 VAE configuration does not match the reviewed profile")]
    InvalidVaeConfiguration,
    #[error("Qwen-Image-2.1 scheduler configuration does not match the reviewed profile")]
    InvalidSchedulerConfiguration,
    #[error("Qwen-Image-2.1 license provenance is missing or invalid")]
    InvalidLicenseProvenance,
    #[error("Qwen-Image-2.1 processor file {processor_file} is missing, empty, or oversized")]
    MissingOrInvalidProcessorFile { processor_file: &'static str },
    #[error("Qwen-Image-2.1 {component} safetensors index is invalid")]
    InvalidComponentWeightIndex { component: &'static str },
    #[error("Qwen-Image-2.1 {component} weight file is missing, empty, or invalid")]
    MissingOrInvalidWeightFile { component: &'static str },
    #[error("Qwen-Image-2.1 weight size exceeds the supported integer range")]
    ModelSizeOverflow,
    #[error("Qwen-Image-2.1 immutable revision evidence is missing")]
    MissingRevision,
}

/// Reports whether a Diffusers pipeline index names the reviewed Qwen-Image-2.1 package.
pub fn classifies_pipeline_index(pipeline_index_bytes: &[u8]) -> Result<bool, serde_json::Error> {
    classifies_pipeline_index_with(
        pipeline_index_bytes,
        PIPELINE_CLASS_NAME,
        is_reviewed_pipeline,
    )
}

/// Verifies one selected pipeline package without treating nested component configs as models.
pub fn verify_model_directory(
    model_directory: &Path,
) -> Result<ImageDirectoryEvidence, QwenImage21DirectoryVerificationError> {
    verify_diffusion_pipeline_geometries(
        model_directory,
        &DiffusionPipelineGeometryChecks {
            maximum_json_bytes: MAXIMUM_JSON_BYTES,
            is_reviewed_pipeline_index: is_reviewed_pipeline,
            is_reviewed_transformer: is_reviewed_transformer_geometry,
            is_reviewed_text_encoder: is_reviewed_text_encoder_geometry,
            is_reviewed_vae: is_reviewed_vae_geometry,
            scheduler_profile: &REVIEWED_SCHEDULER_PROFILE,
        },
    )
    .map_err(map_pipeline_configuration_failure)?;
    validate_processor_files(model_directory)?;
    validate_license_provenance(model_directory)?;
    let model_size_bytes = measure_reviewed_weight_bytes(model_directory)?;
    let (provider_model_id, revision) = pipeline_provenance(model_directory, PROVIDER_MODEL_ID)
        .ok_or(QwenImage21DirectoryVerificationError::MissingRevision)?;

    Ok(ImageDirectoryEvidence {
        canonical_model_id: CANONICAL_MODEL_ID.to_owned(),
        provider_model_id,
        revision,
        license: ModelLicense::QwenResearch,
        capabilities: ImageGenerationCapabilities {
            supports_text_to_image: true,
            supports_image_editing: false,
            supports_multiple_reference_images: false,
            // The reference pipeline's own default; lower counts quarter-denoise the render.
            default_steps: 40,
            // The serving profile's reviewed envelope: 256-pixel minimum side, 1024-pixel
            // maximum, and the VAE's 32-pixel spatial multiple.
            minimum_dimension_pixels: 256,
            maximum_dimension_pixels: 1_024,
            dimension_multiple_pixels: 32,
        },
        model_size_bytes,
    })
}

const fn map_pipeline_configuration_failure(
    failure: DiffusionPipelineConfigurationFailure,
) -> QwenImage21DirectoryVerificationError {
    match failure {
        DiffusionPipelineConfigurationFailure::PipelineIndex => {
            QwenImage21DirectoryVerificationError::InvalidPipelineIndex
        }
        DiffusionPipelineConfigurationFailure::Transformer => {
            QwenImage21DirectoryVerificationError::InvalidTransformerConfiguration
        }
        DiffusionPipelineConfigurationFailure::TextEncoder => {
            QwenImage21DirectoryVerificationError::InvalidTextEncoderConfiguration
        }
        DiffusionPipelineConfigurationFailure::Vae => {
            QwenImage21DirectoryVerificationError::InvalidVaeConfiguration
        }
        DiffusionPipelineConfigurationFailure::Scheduler => {
            QwenImage21DirectoryVerificationError::InvalidSchedulerConfiguration
        }
    }
}

fn is_reviewed_pipeline(pipeline_index: &PipelineIndex) -> bool {
    pipeline_index.class_name == PIPELINE_CLASS_NAME
        && pipeline_index.processor == ["transformers", "Qwen3VLProcessor"]
        && pipeline_index.scheduler == ["diffusers", "FlowMatchEulerDiscreteScheduler"]
        && pipeline_index.text_encoder == ["transformers", "Qwen3VLForConditionalGeneration"]
        && pipeline_index.transformer == ["diffusers", "QwenImage21Transformer2DModel"]
        && pipeline_index.vae == ["diffusers", "AutoencoderKLQwenImage21"]
}

fn is_reviewed_transformer_geometry(geometry: &QwenImage21TransformerGeometry) -> bool {
    has_reviewed_transformer_dimensions(geometry) && has_reviewed_transformer_quantization(geometry)
}

fn has_reviewed_transformer_dimensions(geometry: &QwenImage21TransformerGeometry) -> bool {
    geometry.class_name == "QwenImage21Transformer2DModel"
        && geometry.attention_head_dim == 128
        && geometry.axes_dims_rope == [16, 56, 56]
        && geometry.context_in_dim == 4096
        && geometry.in_channels == 64
        && geometry.num_attention_heads == 32
        && geometry.num_layers == 32
        && geometry.out_channels == 64
        && geometry.patch_size == 1
        && geometry.mlp_ratio == 3
        && geometry.eps == 0.000001
        && geometry.causal_condition
}

fn has_reviewed_transformer_quantization(geometry: &QwenImage21TransformerGeometry) -> bool {
    geometry.quantization.bits == 4
        && geometry.quantization.group_size == 64
        && geometry.quantization.mode == "affine"
        && geometry.mlx_format
}

fn is_reviewed_text_encoder_geometry(geometry: &QwenImage21TextEncoderGeometry) -> bool {
    has_reviewed_text_encoder_envelope(geometry)
        && has_reviewed_text_encoder_backbone_dimensions(geometry)
        && has_reviewed_text_encoder_rope(geometry)
}

fn has_reviewed_text_encoder_envelope(geometry: &QwenImage21TextEncoderGeometry) -> bool {
    geometry.architectures == ["Qwen3VLForConditionalGeneration"]
        && geometry.dtype == "bfloat16"
        && geometry.model_type == "qwen3_vl"
        && !geometry.tie_word_embeddings
        && geometry.quantization.bits == 4
        && geometry.quantization.group_size == 64
        && geometry.quantization.mode == "affine"
        && geometry.mlx_format
}

fn has_reviewed_text_encoder_backbone_dimensions(
    geometry: &QwenImage21TextEncoderGeometry,
) -> bool {
    let text_config = &geometry.text_config;
    text_config.dtype == "bfloat16"
        && !text_config.attention_bias
        && text_config.attention_dropout == 0.0
        && text_config.head_dim == 128
        && text_config.hidden_act == "silu"
        && text_config.hidden_size == 4096
        && text_config.intermediate_size == 12288
        && text_config.max_position_embeddings == 262144
        && text_config.model_type == "qwen3_vl_text"
        && text_config.num_attention_heads == 32
        && text_config.num_hidden_layers == 36
        && text_config.num_key_value_heads == 8
        && text_config.vocab_size == 151_936
}

fn has_reviewed_text_encoder_rope(geometry: &QwenImage21TextEncoderGeometry) -> bool {
    let text_config = &geometry.text_config;
    text_config.rms_norm_eps == 0.000001
        && text_config.rope_scaling.mrope_interleaved
        && text_config.rope_scaling.mrope_section == [24, 20, 20]
        && text_config.rope_scaling.rope_type == "default"
        && text_config.rope_theta == 5_000_000
        && text_config.use_cache
}

fn is_reviewed_vae_geometry(geometry: &QwenImage21VaeGeometry) -> bool {
    has_reviewed_vae_dimensions(geometry) && has_reviewed_vae_latent_statistics(geometry)
}

fn has_reviewed_vae_dimensions(geometry: &QwenImage21VaeGeometry) -> bool {
    geometry.class_name == "AutoencoderKLQwenImage21"
        && geometry.attn_scales.is_empty()
        && geometry.base_dim == 96
        && geometry.decoder_base_dim == 144
        && geometry.dim_mult == [1, 2, 4, 8, 8]
        && geometry.dropout == 0.0
        && geometry.in_channels == 4
        && geometry.is_residual
        && geometry.num_res_blocks == 2
        && geometry.out_channels == 4
        && geometry.patch_size.is_none()
}

fn has_reviewed_vae_latent_statistics(geometry: &QwenImage21VaeGeometry) -> bool {
    geometry.latents_mean.len() == geometry.z_dim as usize
        && geometry.latents_std.len() == geometry.z_dim as usize
        && geometry
            .latents_std
            .iter()
            .all(|std_value| *std_value > 0.0)
        && geometry.scale_factor_spatial == 16
        && geometry.scale_factor_temporal == 8
        && geometry.temporal_downsample == [false, true, true, true]
        && geometry.z_dim == 64
        && geometry.mlx_format
}

fn validate_processor_files(
    model_directory: &Path,
) -> Result<(), QwenImage21DirectoryVerificationError> {
    require_bounded_nonempty_sidecars(
        model_directory,
        &REQUIRED_PROCESSOR_FILES,
        MAXIMUM_SIDECAR_BYTES,
    )
    .map_err(|processor_file| {
        QwenImage21DirectoryVerificationError::MissingOrInvalidProcessorFile { processor_file }
    })
}

fn validate_license_provenance(
    model_directory: &Path,
) -> Result<(), QwenImage21DirectoryVerificationError> {
    let readme_bytes = bounded_artifact_file::read_bounded_nonempty_file(
        &model_directory.join("README.md"),
        MAXIMUM_README_BYTES,
    )
    .map_err(|_| QwenImage21DirectoryVerificationError::InvalidLicenseProvenance)?;
    let readme = std::str::from_utf8(&readme_bytes)
        .map_err(|_| QwenImage21DirectoryVerificationError::InvalidLicenseProvenance)?;
    (has_front_matter_value(readme, "license", "other")
        && has_front_matter_value(readme, "license_name", "qwen-research")
        && has_front_matter_value(readme, "base_model", "Qwen/Qwen-Image-2.1"))
    .then_some(())
    .ok_or(QwenImage21DirectoryVerificationError::InvalidLicenseProvenance)
}

fn measure_reviewed_weight_bytes(
    model_directory: &Path,
) -> Result<u64, QwenImage21DirectoryVerificationError> {
    let mut total_weight_size_bytes = 0_u64;
    for (component_directory, _, component_error_name) in REVIEWED_COMPONENTS {
        total_weight_size_bytes = total_weight_size_bytes
            .checked_add(measure_component_weight_bytes(
                model_directory,
                component_directory,
                component_error_name,
            )?)
            .ok_or(QwenImage21DirectoryVerificationError::ModelSizeOverflow)?;
    }
    Ok(total_weight_size_bytes)
}

fn measure_component_weight_bytes(
    model_directory: &Path,
    component_directory: &str,
    component_error_name: &'static str,
) -> Result<u64, QwenImage21DirectoryVerificationError> {
    measure_indexed_safetensors_component_bytes(
        &model_directory.join(component_directory),
        MAXIMUM_COMPONENT_INDEX_BYTES,
    )
    .map_err(|measurement_error| match measurement_error {
        IndexedSafetensorsMeasurementError::InvalidWeightIndex => {
            QwenImage21DirectoryVerificationError::InvalidComponentWeightIndex {
                component: component_error_name,
            }
        }
        IndexedSafetensorsMeasurementError::MissingOrInvalidWeightFile => {
            QwenImage21DirectoryVerificationError::MissingOrInvalidWeightFile {
                component: component_error_name,
            }
        }
        IndexedSafetensorsMeasurementError::SizeOverflow => {
            QwenImage21DirectoryVerificationError::ModelSizeOverflow
        }
    })
}

/// The Qwen-Image-2.1 image family.
pub const QWEN_IMAGE_21_MODEL_FAMILY: ModelFamily = ModelFamily::named("qwen_image_21");
