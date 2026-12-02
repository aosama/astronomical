//! The weights of a multi-token-prediction head fused into a Qwen 3.5
//! mixture-of-experts checkpoint (`language_model.mtp.*`), and loading them.
//!
//! The head guesses the token after next the way a dense Qwen 3.5 head
//! does: a token's embedding and the model's final hidden state at the
//! position before it are normalized, joined and projected back to the
//! hidden width, one full-attention layer refines that, and a final norm
//! hands it to the model's own output head. Its layer's feed-forward is a
//! mixture of experts like the model's own. All 256 experts (about 0.6 GB
//! on Tiel Coder at 6 bits) stay in memory whole while replies draft, so a
//! draft step waits for no storage read.
//!
//! The head's tensors share the model's own weight files, so the loader
//! opens those files a second time for the head alone. MLX maps tensors
//! lazily, so the second map reads only the head's bytes, and only once a
//! reply drafts.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use runtime_integration::{MlxRuntime, MlxSafetensors};
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_core::artifacts::Qwen3_5ShardIndex;
use crate::qwen3_5_core::configuration::{Qwen3_5Config, Qwen3_5FeedForwardArchitecture};
use crate::qwen3_5_core::model_math::feed_forward_weights::Qwen3_5MoEFeedForwardWeights;
use crate::qwen3_5_core::model_math::mtp_head_layer_weights::{
    MtpHeadExperts, MtpHeadLayerWeights,
};
use crate::qwen3_5_core::model_math::weights::bind_moe_mtp_head_weights;

/// Everything the head owns.
#[derive(Debug)]
pub struct MoeMtpHeadWeights {
    /// The fusion, attention and final norm every Qwen 3.5 head has.
    pub layer: MtpHeadLayerWeights,
    /// The router and the shared expert.
    pub feed_forward: Qwen3_5MoEFeedForwardWeights,
    /// All of the layer's routed experts.
    pub experts: MtpHeadExperts,
    /// The head's own maps of the weight files, which the lazy arrays above
    /// read from.
    pub head_shards: HashMap<String, MlxSafetensors>,
    /// What the head occupies once a reply drafts with it.
    pub payload_byte_count: u64,
}

/// Loads the head when the checkpoint fuses one into a mixture-of-experts
/// model; `None` when `fused_head_shard_file_names` finds none.
pub fn load_moe_mtp_head_weights(
    runtime: &MlxRuntime,
    model_config: &Qwen3_5Config,
    shard_index: &Qwen3_5ShardIndex,
    model_directory: &Path,
) -> Result<Option<MoeMtpHeadWeights>, TextExecutionError> {
    let Some(head_shard_file_names) = fused_head_shard_file_names(model_config, shard_index) else {
        return Ok(None);
    };
    let mut head_shards = HashMap::with_capacity(head_shard_file_names.len());
    for shard_file_name in head_shard_file_names {
        let shard_file =
            std::fs::File::open(model_directory.join(&shard_file_name)).map_err(|open_error| {
                TextExecutionError::WeightSourceDescriptor {
                    description: "the fused multi-token-prediction head's weight file could not be opened",
                    source: open_error,
                }
            })?;
        head_shards.insert(shard_file_name, runtime.load_safetensors(shard_file, None)?);
    }
    bind_moe_mtp_head_weights(runtime, model_config, shard_index, head_shards).map(Some)
}

/// The weight files that hold a fused head's tensors; `None` for a dense or
/// Flash-Next model, whose heads are other kinds, and for a checkpoint whose
/// index names no `language_model.mtp.*` tensor.
#[must_use]
pub fn fused_head_shard_file_names(
    model_config: &Qwen3_5Config,
    shard_index: &Qwen3_5ShardIndex,
) -> Option<BTreeSet<String>> {
    if model_config.qwen4_exp_architecture().is_some()
        || model_config.feed_forward_architecture()
            != Qwen3_5FeedForwardArchitecture::MixtureOfExperts
    {
        return None;
    }
    let head_shard_file_names = shard_index
        .mtp_head_tensor_name_to_shard_file_name()
        .values()
        .cloned()
        .collect::<BTreeSet<_>>();
    (!head_shard_file_names.is_empty()).then_some(head_shard_file_names)
}

#[cfg(test)]
#[path = "moe_mtp_head_weights_tests.rs"]
mod moe_mtp_head_weights_tests;
