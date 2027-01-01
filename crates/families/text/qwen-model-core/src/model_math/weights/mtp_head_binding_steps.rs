//! The binding steps the multi-token-prediction heads share.
//!
//! Every Qwen 3.5 head names its common weights the same way under its own
//! prefix (none for a dense head's own file, `language_model.mtp.` for one
//! fused into a checkpoint). A head stored in the model's weight files,
//! Flash-Next's or a fused one, is bound tensor by tensor from the files the
//! index names, through the same validation and storage conventions as the
//! language tensors.

use std::collections::{BTreeMap, HashMap};

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxSafetensors};
use text_generation::execution_error::TextExecutionError;

use crate::TensorProfile;
use crate::artifacts::Qwen3_5ShardIndex;
use crate::configuration::Qwen3_5Config;
use crate::model_math::mtp_head_layer_weights::{MtpHeadExperts, MtpHeadLayerWeights};
use crate::model_math::weight_binding_dtype::WeightBindingDtype;

use super::attention_binding::take_full_attention_weights;
use super::{
    bind_language_tensor, take_dense_projection, take_quantized_affine_weights, take_tensor,
};

/// A head's tensors, bound, and what they occupy.
pub struct BoundHeadTensors {
    pub tensors: HashMap<String, MlxArray>,
    pub payload_byte_count: u64,
}

/// Where a head stored in the model's weight files keeps its tensors.
pub struct IndexedHeadTensors<'index> {
    pub shard_index: &'index Qwen3_5ShardIndex,
    /// The head's tensor names and the file that holds each.
    pub tensor_name_to_shard_file_name: &'index BTreeMap<String, String>,
    pub head_shards: &'index HashMap<String, MlxSafetensors>,
}

/// Binds every profiled tensor from the file the index names for it.
pub fn bind_indexed_head_tensors(
    runtime: &MlxRuntime,
    head_config: &Qwen3_5Config,
    tensor_profiles: &[TensorProfile],
    indexed_head_tensors: &IndexedHeadTensors<'_>,
) -> Result<BoundHeadTensors, TextExecutionError> {
    let mut tensors = HashMap::with_capacity(tensor_profiles.len());
    let mut payload_byte_count = 0_u64;
    for tensor_profile in tensor_profiles {
        let stored_tensor = stored_head_tensor(indexed_head_tensors, &tensor_profile.name)?;
        let (bound_tensor, tensor_payload_bytes) = bind_language_tensor(
            runtime,
            head_config,
            false,
            tensor_profile,
            stored_tensor,
            WeightBindingDtype::ForComputeDevice,
        )?;
        payload_byte_count = payload_byte_count.saturating_add(tensor_payload_bytes);
        tensors.insert(tensor_profile.name.clone(), bound_tensor);
    }
    Ok(BoundHeadTensors {
        tensors,
        payload_byte_count,
    })
}

fn stored_head_tensor(
    indexed_head_tensors: &IndexedHeadTensors<'_>,
    canonical_tensor_name: &str,
) -> Result<MlxArray, TextExecutionError> {
    let missing_tensor = || TextExecutionError::MissingTensor {
        tensor_name: canonical_tensor_name.to_owned(),
    };
    let shard_file_name = indexed_head_tensors
        .tensor_name_to_shard_file_name
        .get(canonical_tensor_name)
        .ok_or_else(missing_tensor)?;
    let head_shard = indexed_head_tensors
        .head_shards
        .get(shard_file_name)
        .ok_or_else(missing_tensor)?;
    Ok(head_shard.tensor(
        &indexed_head_tensors
            .shard_index
            .stored_tensor_name_for(canonical_tensor_name),
    )?)
}

/// A head file must hold only tensors listed in `tensor_profiles`.
pub(crate) fn refuse_unexpected_head_tensors(
    shipped_tensor_names: &std::collections::BTreeSet<String>,
    tensor_profiles: &[TensorProfile],
) -> Result<(), TextExecutionError> {
    let expected: std::collections::BTreeSet<&str> = tensor_profiles
        .iter()
        .map(|profile| profile.name.as_str())
        .collect();
    for shipped_name in shipped_tensor_names {
        if !expected.contains(shipped_name.as_str()) {
            return Err(TextExecutionError::UnassignedTensor {
                tensor_name: shipped_name.clone(),
            });
        }
    }
    Ok(())
}

/// The weights every Qwen 3.5 head has, named under `tensor_prefix`.
pub(super) fn take_mtp_head_layer_weights(
    bound_tensors: &mut HashMap<String, MlxArray>,
    head_config: &Qwen3_5Config,
    tensor_prefix: &str,
) -> Result<MtpHeadLayerWeights, TextExecutionError> {
    let layer_prefix = format!("{tensor_prefix}layers.0");
    Ok(MtpHeadLayerWeights {
        embedding_norm_scale: take_tensor(
            bound_tensors,
            format!("{tensor_prefix}pre_fc_norm_embedding.weight"),
        )?,
        hidden_norm_scale: take_tensor(
            bound_tensors,
            format!("{tensor_prefix}pre_fc_norm_hidden.weight"),
        )?,
        fusion_projection: take_dense_projection(
            bound_tensors,
            head_config,
            &format!("{tensor_prefix}fc"),
        )?,
        input_normalization_weight: take_tensor(
            bound_tensors,
            format!("{layer_prefix}.input_layernorm.weight"),
        )?,
        attention: take_full_attention_weights(bound_tensors, head_config, &layer_prefix)?,
        post_attention_normalization_weight: take_tensor(
            bound_tensors,
            format!("{layer_prefix}.post_attention_layernorm.weight"),
        )?,
        final_norm_scale: take_tensor(bound_tensors, format!("{tensor_prefix}norm.weight"))?,
    })
}

/// The routed experts of the head layer under `layer_prefix`, stored
/// stacked as `{layer_prefix}.mlp.switch_mlp.*`.
pub fn take_mtp_head_experts(
    bound_tensors: &mut HashMap<String, MlxArray>,
    head_config: &Qwen3_5Config,
    layer_prefix: &str,
) -> Result<MtpHeadExperts, TextExecutionError> {
    let expert_module_prefix = format!("{layer_prefix}.mlp.switch_mlp");
    Ok(MtpHeadExperts {
        gate_projection: take_quantized_affine_weights(
            bound_tensors,
            head_config,
            &format!("{expert_module_prefix}.gate_proj"),
        )?,
        up_projection: take_quantized_affine_weights(
            bound_tensors,
            head_config,
            &format!("{expert_module_prefix}.up_proj"),
        )?,
        down_projection: take_quantized_affine_weights(
            bound_tensors,
            head_config,
            &format!("{expert_module_prefix}.down_proj"),
        )?,
        single_expert_views: std::rc::Rc::new(std::cell::OnceCell::new()),
    })
}

/// Refuses a tensor left over after a head took everything it owns.
pub(super) fn refuse_unassigned_head_tensors(
    bound_tensors: &HashMap<String, MlxArray>,
) -> Result<(), TextExecutionError> {
    match bound_tensors.keys().next() {
        Some(unassigned_tensor_name) => Err(TextExecutionError::UnassignedTensor {
            tensor_name: unassigned_tensor_name.clone(),
        }),
        None => Ok(()),
    }
}
