//! The tensors of a multi-token-prediction head fused into a Qwen 3.5
//! mixture-of-experts checkpoint as `language_model.mtp.*`, as Tiel Coder's
//! oQ pack ships it.
//!
//! The head is the dense Qwen 3.5 head's layout with a mixture-of-experts
//! feed-forward: two input norms and one projection join a token's
//! embedding with the model's hidden state, one full-attention layer with a
//! router, routed experts and a shared expert refines the row, and a final
//! norm hands it to the model's own output head. It reads the same expert
//! count and widths as the model's own layers.

use crate::{TensorDtype, TensorProfile};

use super::tensor_spec::{
    append_qwen3_5_full_attention_tensor_profiles, append_qwen3_5_moe_feed_forward_tensor_profiles,
    append_qwen3_5_quantized_affine_tensor_profiles, qwen3_5_tensor_profile,
};
use super::{Qwen3_5ArtifactError, Qwen3_5Config};

/// The prefix every tensor of the head shares.
pub const MOE_MTP_HEAD_TENSOR_PREFIX: &str = "language_model.mtp.";
/// The head's one decoder layer.
pub const MOE_MTP_HEAD_LAYER_PREFIX: &str = "language_model.mtp.layers.0";
/// The projection that joins the normalized embedding and hidden state.
pub const MOE_MTP_HEAD_FUSION_MODULE: &str = "language_model.mtp.fc";

/// Every tensor of the head, for a configuration whose `language_model.mtp.*`
/// modules already say which are stored unquantized.
pub fn moe_mtp_head_tensor_profiles(
    head_config: &Qwen3_5Config,
) -> Result<Vec<TensorProfile>, Qwen3_5ArtifactError> {
    let hidden_size = head_config.hidden_size() as usize;
    let mut profiles = Vec::new();
    append_qwen3_5_quantized_affine_tensor_profiles(
        &mut profiles,
        MOE_MTP_HEAD_FUSION_MODULE,
        &[hidden_size],
        hidden_size * 2,
        head_config.quantization_profile_for_module(MOE_MTP_HEAD_FUSION_MODULE),
    )?;
    append_qwen3_5_full_attention_tensor_profiles(
        &mut profiles,
        MOE_MTP_HEAD_LAYER_PREFIX,
        hidden_size,
        head_config.query_head_count() as usize,
        head_config.key_value_head_count() as usize,
        head_config.head_dimension() as usize,
        head_config,
    )?;
    append_qwen3_5_moe_feed_forward_tensor_profiles(
        &mut profiles,
        MOE_MTP_HEAD_LAYER_PREFIX,
        hidden_size,
        head_config,
    )?;
    for norm_name in [
        "language_model.mtp.pre_fc_norm_embedding.weight".to_owned(),
        "language_model.mtp.pre_fc_norm_hidden.weight".to_owned(),
        "language_model.mtp.norm.weight".to_owned(),
        format!("{MOE_MTP_HEAD_LAYER_PREFIX}.input_layernorm.weight"),
        format!("{MOE_MTP_HEAD_LAYER_PREFIX}.post_attention_layernorm.weight"),
    ] {
        profiles.push(qwen3_5_tensor_profile(
            norm_name,
            TensorDtype::ModelFloat,
            vec![hidden_size],
        ));
    }
    Ok(profiles)
}

#[cfg(test)]
#[path = "moe_mtp_head_tensor_spec_tests.rs"]
mod moe_mtp_head_tensor_spec_tests;
