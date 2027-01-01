//! Optional dense Qwen 3.5 multi-token-prediction sidecar (`mtp/`).

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use artifact_validation::TensorProfile;
use mlx_bridge::MlxArray;
use qwen_format::configuration::{Qwen3_5Config, Qwen3_5FeedForwardArchitecture};
use runtime_integration::{MlxRuntime, MlxSafetensors};
use text_generation::execution_error::TextExecutionError;

use super::layer_weights::{DenseFullAttentionWeights, DenseMlpWeights};
use super::projection::{DenseAffineWeights, DenseProjection};
use crate::artifact::dense_mtp_head_sidecar::{
    DENSE_MTP_HEAD_CONFIG_FILE_NAME, DENSE_MTP_HEAD_FOLDER_NAME, DENSE_MTP_HEAD_FUSION_MODULE,
    DENSE_MTP_HEAD_LAYER_PREFIX, DENSE_MTP_HEAD_WEIGHTS_FILE_NAME, DenseMtpHeadSidecar,
    DenseMtpHeadSidecarError, MAXIMUM_DENSE_MTP_HEAD_CONFIG_BYTES, dense_mtp_head_tensor_profiles,
};

/// Bound weights of an optional dense `mtp/` sidecar head.
#[derive(Debug)]
pub struct DenseMtpHeadWeights {
    pub embedding_norm_scale: MlxArray,
    pub hidden_norm_scale: MlxArray,
    pub fusion_projection: DenseProjection,
    pub input_normalization_weight: MlxArray,
    pub attention: DenseFullAttentionWeights,
    pub post_attention_normalization_weight: MlxArray,
    pub mlp: DenseMlpWeights,
    pub final_norm_scale: MlxArray,
    pub head_file: MlxSafetensors,
    pub payload_byte_count: u64,
}

/// Refusal reasons when an `mtp/` sidecar cannot be loaded.
#[derive(Debug, thiserror::Error)]
pub enum DenseMtpHeadLoadError {
    #[error("the head's configuration was refused: {0}")]
    Configuration(#[from] DenseMtpHeadSidecarError),
    #[error("the head's {file_name} could not be read: {reason}")]
    Read {
        file_name: &'static str,
        reason: std::io::ErrorKind,
    },
    #[error("the head's weights file header is invalid: {description}")]
    Header { description: String },
    #[error("the head's config.json is larger than a head configuration can be")]
    ConfigurationTooLarge,
    #[error("the head's weights could not be bound: {0}")]
    Binding(#[from] TextExecutionError),
}

/// Located `mtp/` sidecar metadata read before touching the GPU.
#[derive(Debug)]
pub struct LocatedDenseMtpHead {
    pub sidecar: DenseMtpHeadSidecar,
    pub weights_path: PathBuf,
    pub shipped_tensor_names: BTreeSet<String>,
}

/// Loads an optional dense MTP sidecar beside `model_directory`.
pub fn load_dense_mtp_head_weights(
    runtime: &MlxRuntime,
    model_config: &Qwen3_5Config,
    model_directory: &Path,
) -> Result<Option<DenseMtpHeadWeights>, DenseMtpHeadLoadError> {
    let Some(located) = locate_dense_mtp_head(model_config, model_directory)? else {
        return Ok(None);
    };
    let head_config = located.sidecar.head_config(model_config);
    let (head_file, mut tensors) = load_head_tensor_map(runtime, &located, &head_config)?;
    Ok(Some(bind_dense_mtp_head_tensors(
        &mut tensors,
        &head_config,
        head_file,
    )?))
}

fn load_head_tensor_map(
    runtime: &MlxRuntime,
    located: &LocatedDenseMtpHead,
    head_config: &Qwen3_5Config,
) -> Result<(MlxSafetensors, HashMap<String, MlxArray>), DenseMtpHeadLoadError> {
    let file =
        std::fs::File::open(&located.weights_path).map_err(|err| DenseMtpHeadLoadError::Read {
            file_name: DENSE_MTP_HEAD_WEIGHTS_FILE_NAME,
            reason: err.kind(),
        })?;
    let head_file = runtime
        .load_safetensors(file, None)
        .map_err(TextExecutionError::from)?;
    let profiles = dense_mtp_head_tensor_profiles(head_config).map_err(|err| {
        TextExecutionError::ExpertLayerPlan {
            description: err.to_string(),
        }
    })?;
    refuse_unexpected_head_tensors(&located.shipped_tensor_names, &profiles)?;
    let mut tensors = HashMap::with_capacity(profiles.len());
    for profile in &profiles {
        tensors.insert(
            profile.name.clone(),
            head_file
                .tensor(&profile.name)
                .map_err(TextExecutionError::from)?,
        );
    }
    Ok((head_file, tensors))
}

fn bind_dense_mtp_head_tensors(
    tensors: &mut HashMap<String, MlxArray>,
    head_config: &Qwen3_5Config,
    head_file: MlxSafetensors,
) -> Result<DenseMtpHeadWeights, TextExecutionError> {
    let layer = DENSE_MTP_HEAD_LAYER_PREFIX;
    let attention = bind_head_attention(tensors, head_config, layer)?;
    let mlp = bind_head_mlp(tensors, head_config, layer)?;
    Ok(DenseMtpHeadWeights {
        embedding_norm_scale: take_head_tensor(tensors, "pre_fc_norm_embedding.weight")?,
        hidden_norm_scale: take_head_tensor(tensors, "pre_fc_norm_hidden.weight")?,
        fusion_projection: take_head_projection(
            tensors,
            head_config,
            DENSE_MTP_HEAD_FUSION_MODULE,
        )?,
        input_normalization_weight: take_head_tensor(
            tensors,
            &format!("{layer}.input_layernorm.weight"),
        )?,
        attention,
        post_attention_normalization_weight: take_head_tensor(
            tensors,
            &format!("{layer}.post_attention_layernorm.weight"),
        )?,
        mlp,
        final_norm_scale: take_head_tensor(tensors, "norm.weight")?,
        head_file,
        payload_byte_count: 0,
    })
}

fn bind_head_attention(
    tensors: &mut HashMap<String, MlxArray>,
    head_config: &Qwen3_5Config,
    layer: &str,
) -> Result<DenseFullAttentionWeights, TextExecutionError> {
    Ok(DenseFullAttentionWeights {
        query_projection: take_head_projection(
            tensors,
            head_config,
            &format!("{layer}.self_attn.q_proj"),
        )?,
        key_projection: take_head_projection(
            tensors,
            head_config,
            &format!("{layer}.self_attn.k_proj"),
        )?,
        value_projection: take_head_projection(
            tensors,
            head_config,
            &format!("{layer}.self_attn.v_proj"),
        )?,
        output_projection: take_head_projection(
            tensors,
            head_config,
            &format!("{layer}.self_attn.o_proj"),
        )?,
        fused_qkv_projection: None,
        query_normalization_weight: take_head_tensor(
            tensors,
            &format!("{layer}.self_attn.q_norm.weight"),
        )?,
        key_normalization_weight: take_head_tensor(
            tensors,
            &format!("{layer}.self_attn.k_norm.weight"),
        )?,
    })
}

fn bind_head_mlp(
    tensors: &mut HashMap<String, MlxArray>,
    head_config: &Qwen3_5Config,
    layer: &str,
) -> Result<DenseMlpWeights, TextExecutionError> {
    Ok(DenseMlpWeights {
        gate_projection: take_head_projection(
            tensors,
            head_config,
            &format!("{layer}.mlp.gate_proj"),
        )?,
        up_projection: take_head_projection(tensors, head_config, &format!("{layer}.mlp.up_proj"))?,
        down_projection: take_head_projection(
            tensors,
            head_config,
            &format!("{layer}.mlp.down_proj"),
        )?,
        fused_gate_up_projection: None,
    })
}

fn take_head_tensor(
    tensors: &mut HashMap<String, MlxArray>,
    name: &str,
) -> Result<MlxArray, TextExecutionError> {
    tensors
        .remove(name)
        .ok_or_else(|| TextExecutionError::MissingTensor {
            tensor_name: name.to_owned(),
        })
}

fn take_head_projection(
    tensors: &mut HashMap<String, MlxArray>,
    head_config: &Qwen3_5Config,
    module: &str,
) -> Result<DenseProjection, TextExecutionError> {
    let scales = format!("{module}.scales");
    if tensors.contains_key(&scales) {
        let profile = head_config.quantization_profile_for_module(module);
        Ok(DenseProjection::named(
            module,
            DenseAffineWeights::Quantized {
                packed_weight: take_head_tensor(tensors, &format!("{module}.weight"))?,
                quantization_scales: take_head_tensor(tensors, &scales)?,
                quantization_biases: take_head_tensor(tensors, &format!("{module}.biases"))?,
                quantization_group_size: profile.group_size as i32,
                quantization_bits: profile.bits as i32,
            },
        ))
    } else {
        Ok(DenseProjection::named(
            module,
            DenseAffineWeights::Unquantized {
                weight: take_head_tensor(tensors, &format!("{module}.weight"))?,
            },
        ))
    }
}

/// Locates and inspects an optional `mtp/` sidecar without touching the GPU.
pub fn locate_dense_mtp_head(
    model_config: &Qwen3_5Config,
    model_directory: &Path,
) -> Result<Option<LocatedDenseMtpHead>, DenseMtpHeadLoadError> {
    if model_config.qwen4_exp_architecture().is_some()
        || model_config.feed_forward_architecture() != Qwen3_5FeedForwardArchitecture::Dense
    {
        return Ok(None);
    }
    let config_path = model_directory
        .join(DENSE_MTP_HEAD_FOLDER_NAME)
        .join(DENSE_MTP_HEAD_CONFIG_FILE_NAME);
    let Ok(metadata) = std::fs::metadata(&config_path) else {
        return Ok(None);
    };
    if !metadata.is_file() {
        return Ok(None);
    }
    if metadata.len() > MAXIMUM_DENSE_MTP_HEAD_CONFIG_BYTES {
        return Err(DenseMtpHeadLoadError::ConfigurationTooLarge);
    }
    let config_bytes = std::fs::read(&config_path).map_err(|err| DenseMtpHeadLoadError::Read {
        file_name: DENSE_MTP_HEAD_CONFIG_FILE_NAME,
        reason: err.kind(),
    })?;
    let Some(sidecar) = DenseMtpHeadSidecar::from_config_bytes(&config_bytes, model_config)? else {
        return Ok(None);
    };
    let weights_path = model_directory
        .join(DENSE_MTP_HEAD_FOLDER_NAME)
        .join(DENSE_MTP_HEAD_WEIGHTS_FILE_NAME);
    let header =
        engine_core::expert_paging::parse_safetensors_header(&weights_path).map_err(|err| {
            DenseMtpHeadLoadError::Header {
                description: err.to_string(),
            }
        })?;
    let shipped_tensor_names = header
        .tensor_entries
        .into_iter()
        .map(|entry| entry.tensor_name)
        .collect();
    Ok(Some(LocatedDenseMtpHead {
        sidecar,
        weights_path,
        shipped_tensor_names,
    }))
}

pub(crate) fn refuse_unexpected_head_tensors(
    shipped_tensor_names: &BTreeSet<String>,
    tensor_profiles: &[TensorProfile],
) -> Result<(), TextExecutionError> {
    let expected: BTreeSet<&str> = tensor_profiles
        .iter()
        .map(|profile| profile.name.as_str())
        .collect();
    for name in shipped_tensor_names {
        if !expected.contains(name.as_str()) {
            return Err(TextExecutionError::UnassignedTensor {
                tensor_name: name.clone(),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "mtp_head_weights_tests.rs"]
mod mtp_head_weights_tests;
