//! Optional 1-lane in-checkpoint MoE multi-token-prediction head
//! (`language_model.mtp.*`) weights and loader for `qwen35-moe`.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use mlx_bridge::MlxArray;
use qwen_format::artifacts::Qwen3_5ShardIndex;
use qwen_format::artifacts::moe_mtp_head_tensor_spec::{
    MOE_MTP_HEAD_FUSION_MODULE, MOE_MTP_HEAD_LAYER_PREFIX,
};
use qwen_format::configuration::Qwen3_5Config;
use runtime_integration::{MlxRuntime, MlxSafetensors};
use text_generation::execution_error::TextExecutionError;

use qwen_format::decoder::hybrid_binding::{
    QwenTensorReader, bind_hybrid_full_attention, bind_owned_affine_module,
    load_rms_norm_with_offset,
};

use super::binding::bind_moe_feed_forward;
use super::layer_weights::{MoeFeedForwardWeights, MoeFullAttentionWeights};
use super::projection::MoeProjection;
use crate::paging::Qwen35MoeExpertPage;

/// Weights of the head's single pre-norm full-attention layer and fusion stage.
#[derive(Debug)]
pub struct MoeMtpHeadLayerWeights {
    pub embedding_norm_scale: MlxArray,
    pub hidden_norm_scale: MlxArray,
    pub fusion_projection: MoeProjection,
    pub input_normalization_weight: MlxArray,
    pub attention: MoeFullAttentionWeights,
    pub post_attention_normalization_weight: MlxArray,
    pub final_norm_scale: MlxArray,
}

/// Complete resident weights for a fused 1-lane MoE MTP head.
#[derive(Debug)]
pub struct MoeMtpHeadWeights {
    pub layer: MoeMtpHeadLayerWeights,
    pub feed_forward: MoeFeedForwardWeights,
    pub experts: Qwen35MoeExpertPage,
    pub head_shards: HashMap<String, MlxSafetensors>,
}

struct MtpShardLookup<'a> {
    shard_index: &'a Qwen3_5ShardIndex,
    shards: &'a HashMap<String, MlxSafetensors>,
}

impl QwenTensorReader for MtpShardLookup<'_> {
    fn contains(&self, canonical_name: &str) -> bool {
        self.shard_index
            .mtp_head_tensor_name_to_shard_file_name()
            .contains_key(canonical_name)
    }

    fn take_tensor(&self, canonical_name: &str) -> Result<MlxArray, TextExecutionError> {
        let shard_name = self
            .shard_index
            .mtp_head_tensor_name_to_shard_file_name()
            .get(canonical_name)
            .ok_or_else(|| TextExecutionError::MissingTensor {
                tensor_name: canonical_name.to_owned(),
            })?;
        let shard =
            self.shards
                .get(shard_name)
                .ok_or_else(|| TextExecutionError::InvalidTensor {
                    tensor_name: canonical_name.to_owned(),
                    description: "MTP head tensor maps outside loaded MTP shards",
                })?;
        let stored_name = self.shard_index.stored_tensor_name_for(canonical_name);
        shard
            .tensor(&stored_name)
            .or_else(|_| shard.tensor(canonical_name))
            .map_err(TextExecutionError::from)
    }
}

/// Loads the fused `language_model.mtp.*` head when the shard index declares it.
pub fn load_moe_mtp_head_weights(
    runtime: &MlxRuntime,
    config: &Qwen3_5Config,
    shard_index: &Qwen3_5ShardIndex,
    model_directory: &Path,
    raw_hf_offsets: bool,
) -> Result<Option<MoeMtpHeadWeights>, TextExecutionError> {
    let head_shard_names: BTreeSet<String> = shard_index
        .mtp_head_tensor_name_to_shard_file_name()
        .values()
        .cloned()
        .collect();
    if head_shard_names.is_empty() {
        return Ok(None);
    }
    let head_shards = open_mtp_head_shards(runtime, model_directory, head_shard_names)?;
    let lookup = MtpShardLookup {
        shard_index,
        shards: &head_shards,
    };
    let layer = bind_mtp_head_layer_weights(runtime, &lookup, config, raw_hf_offsets)?;
    let feed_forward = bind_moe_feed_forward(&lookup, config, MOE_MTP_HEAD_LAYER_PREFIX)?;
    let experts = bind_mtp_head_experts(&lookup, config)?;
    Ok(Some(MoeMtpHeadWeights {
        layer,
        feed_forward,
        experts,
        head_shards,
    }))
}

fn open_mtp_head_shards(
    runtime: &MlxRuntime,
    model_directory: &Path,
    head_shard_names: BTreeSet<String>,
) -> Result<HashMap<String, MlxSafetensors>, TextExecutionError> {
    let mut head_shards = HashMap::with_capacity(head_shard_names.len());
    for file_name in head_shard_names {
        let file = std::fs::File::open(model_directory.join(&file_name)).map_err(|source| {
            TextExecutionError::WeightSourceDescriptor {
                description: "fused MoE MTP head shard could not be opened",
                source,
            }
        })?;
        head_shards.insert(file_name, runtime.load_safetensors(file, None)?);
    }
    Ok(head_shards)
}

fn bind_mtp_head_layer_weights(
    runtime: &MlxRuntime,
    lookup: &MtpShardLookup<'_>,
    config: &Qwen3_5Config,
    raw_hf_offsets: bool,
) -> Result<MoeMtpHeadLayerWeights, TextExecutionError> {
    Ok(MoeMtpHeadLayerWeights {
        embedding_norm_scale: load_rms_norm_with_offset(
            runtime,
            lookup,
            "language_model.mtp.pre_fc_norm_embedding.weight",
            raw_hf_offsets,
        )?,
        hidden_norm_scale: load_rms_norm_with_offset(
            runtime,
            lookup,
            "language_model.mtp.pre_fc_norm_hidden.weight",
            raw_hf_offsets,
        )?,
        fusion_projection: MoeProjection::named(
            MOE_MTP_HEAD_FUSION_MODULE,
            bind_owned_affine_module(lookup, config, MOE_MTP_HEAD_FUSION_MODULE)?,
        ),
        input_normalization_weight: load_rms_norm_with_offset(
            runtime,
            lookup,
            &format!("{MOE_MTP_HEAD_LAYER_PREFIX}.input_layernorm.weight"),
            raw_hf_offsets,
        )?,
        attention: bind_hybrid_full_attention(
            runtime,
            lookup,
            config,
            MOE_MTP_HEAD_LAYER_PREFIX,
            raw_hf_offsets,
            MoeProjection::named,
        )?,
        post_attention_normalization_weight: load_rms_norm_with_offset(
            runtime,
            lookup,
            &format!("{MOE_MTP_HEAD_LAYER_PREFIX}.post_attention_layernorm.weight"),
            raw_hf_offsets,
        )?,
        final_norm_scale: load_rms_norm_with_offset(
            runtime,
            lookup,
            "language_model.mtp.norm.weight",
            raw_hf_offsets,
        )?,
    })
}

fn bind_mtp_head_experts(
    lookup: &MtpShardLookup<'_>,
    config: &Qwen3_5Config,
) -> Result<Qwen35MoeExpertPage, TextExecutionError> {
    let switch_prefix = format!("{MOE_MTP_HEAD_LAYER_PREFIX}.mlp.switch_mlp");
    Ok(Qwen35MoeExpertPage::new(
        bind_owned_affine_module(lookup, config, &format!("{switch_prefix}.gate_proj"))?,
        bind_owned_affine_module(lookup, config, &format!("{switch_prefix}.up_proj"))?,
        bind_owned_affine_module(lookup, config, &format!("{switch_prefix}.down_proj"))?,
    ))
}
