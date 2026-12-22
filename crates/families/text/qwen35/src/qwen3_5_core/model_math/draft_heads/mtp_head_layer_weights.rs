//! What every Qwen 3.5 multi-token-prediction head has, whichever
//! feed-forward ends its one layer.
//!
//! A dense head ends its layer in a SwiGLU MLP and a head fused into a
//! mixture-of-experts checkpoint in routed experts, but both join a token's
//! embedding with the model's final hidden state through two norms and one
//! projection, refine the joined row with one pre-norm full-attention
//! layer, and hand it to the model's output head through a final norm.
//! Those weights are this one struct, so each head kind owns only its
//! feed-forward.

use mlx_bridge::MlxArray;

use crate::qwen3_5_core::model_math::decoder_layer_weights::{
    Qwen3_5AffineWeights, Qwen3_5FullAttentionWeights,
};
use crate::qwen3_5_core::model_math::dense_projection::Qwen3_5DenseProjection;

#[derive(Debug)]
pub struct MtpHeadLayerWeights {
    /// Norm of a token's embedding before the fusion projection.
    pub embedding_norm_scale: MlxArray,
    /// Norm of the model's final hidden state before the fusion projection.
    pub hidden_norm_scale: MlxArray,
    /// `[hidden] <- [embedding, hidden]`, in that order.
    pub fusion_projection: Qwen3_5DenseProjection,
    pub input_normalization_weight: MlxArray,
    pub attention: Qwen3_5FullAttentionWeights,
    pub post_attention_normalization_weight: MlxArray,
    pub final_norm_scale: MlxArray,
}

/// A head's routed experts, held whole while replies draft: each
/// projection is stacked over every expert of the head's layer along its
/// first axis. Flash-Next's head and a fused mixture-of-experts head both
/// keep theirs this way.
#[derive(Debug)]
pub struct MtpHeadExperts {
    pub gate_projection: Qwen3_5AffineWeights,
    pub up_projection: Qwen3_5AffineWeights,
    pub down_projection: Qwen3_5AffineWeights,
    pub single_expert_views: std::rc::Rc<
        std::cell::OnceCell<
            Option<crate::qwen3_5_core::model_math::fused_moe_decode::FusedMoeSingleExpertViews>,
        >,
    >,
}
