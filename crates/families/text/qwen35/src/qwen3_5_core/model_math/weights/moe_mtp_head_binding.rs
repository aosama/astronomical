//! Binding the `language_model.mtp.*` tensors a mixture-of-experts
//! checkpoint fuses into its weight files into the head's weights, through
//! the same validation and storage conventions as the language tensors.
//!
//! Every tensor the head must have is bound, and an index that names any
//! `language_model.mtp.*` tensor more is refused, so a head of another
//! shape is never half-read.

use std::collections::{BTreeSet, HashMap};

use runtime_integration::{MlxRuntime, MlxSafetensors};
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_core::artifacts::Qwen3_5ShardIndex;
use crate::qwen3_5_core::artifacts::moe_mtp_head_tensor_spec::{
    MOE_MTP_HEAD_LAYER_PREFIX, MOE_MTP_HEAD_TENSOR_PREFIX, moe_mtp_head_tensor_profiles,
};
use crate::qwen3_5_core::configuration::Qwen3_5Config;
use crate::qwen3_5_core::model_math::feed_forward_weights::bind_qwen3_5_moe_feed_forward_weights;
use crate::qwen3_5_core::model_math::moe_mtp_head_weights::MoeMtpHeadWeights;

use super::dense_mtp_head_binding::refuse_unexpected_head_tensors;
use super::mtp_head_binding_steps::{
    IndexedHeadTensors, bind_indexed_head_tensors, refuse_unassigned_head_tensors,
    take_mtp_head_experts, take_mtp_head_layer_weights,
};

/// The head's weights from its opened weight files.
pub fn bind_moe_mtp_head_weights(
    runtime: &MlxRuntime,
    model_config: &Qwen3_5Config,
    shard_index: &Qwen3_5ShardIndex,
    head_shards: HashMap<String, MlxSafetensors>,
) -> Result<MoeMtpHeadWeights, TextExecutionError> {
    let tensor_name_to_shard_file_name = shard_index.mtp_head_tensor_name_to_shard_file_name();
    let head_tensor_names = tensor_name_to_shard_file_name
        .keys()
        .cloned()
        .collect::<BTreeSet<_>>();
    // Tiel Coder keeps the fusion projection and the router unquantized
    // while its default is 6-bit; the index says which.
    let mut head_config = model_config.clone();
    head_config.resolve_unquantized_modules_from_shard_index(&head_tensor_names);
    let tensor_profiles = moe_mtp_head_tensor_profiles(&head_config).map_err(|spec_error| {
        TextExecutionError::ExpertLayerPlan {
            description: spec_error.to_string(),
        }
    })?;
    refuse_unexpected_head_tensors(&head_tensor_names, &tensor_profiles)?;
    let mut bound_head_tensors = bind_indexed_head_tensors(
        runtime,
        &head_config,
        &tensor_profiles,
        &IndexedHeadTensors {
            shard_index,
            tensor_name_to_shard_file_name,
            head_shards: &head_shards,
        },
    )?;
    let head_weights = take_moe_mtp_head_weights(
        &mut bound_head_tensors.tensors,
        &head_config,
        head_shards,
        bound_head_tensors.payload_byte_count,
    )?;
    refuse_unassigned_head_tensors(&bound_head_tensors.tensors)?;
    Ok(head_weights)
}

fn take_moe_mtp_head_weights(
    bound_tensors: &mut HashMap<String, mlx_bridge::MlxArray>,
    head_config: &Qwen3_5Config,
    head_shards: HashMap<String, MlxSafetensors>,
    payload_byte_count: u64,
) -> Result<MoeMtpHeadWeights, TextExecutionError> {
    Ok(MoeMtpHeadWeights {
        layer: take_mtp_head_layer_weights(bound_tensors, head_config, MOE_MTP_HEAD_TENSOR_PREFIX)?,
        feed_forward: bind_qwen3_5_moe_feed_forward_weights(
            bound_tensors,
            head_config,
            MOE_MTP_HEAD_LAYER_PREFIX,
        )?,
        experts: take_mtp_head_experts(bound_tensors, head_config, MOE_MTP_HEAD_LAYER_PREFIX)?,
        head_shards,
        payload_byte_count,
    })
}

#[cfg(test)]
#[path = "moe_mtp_head_binding_tests.rs"]
mod moe_mtp_head_binding_tests;
