//! Native 1-lane dense decoder-layer forward pass:
//! - Linear attention uses native `[in_proj_qkv; in_proj_z; in_proj_b; in_proj_a]`.
//! - Full attention uses native interleaved `[q_proj; k_proj; v_proj]`.
//! - Runtime methods, projection dispatch, and layer math are generated from
//!   `text_generation::impl_hybrid_model_runtime_and_layers!`.

text_generation::impl_hybrid_attention_layouts!(
    linear = NativeLinearAttentionLayout,
    full = NativeFullAttentionQkvLayout,
    full_gate_offset = |_layout| None,
    full_gate_width = 0
);

use super::model::{DenseLayerWeightGuard, Qwen35DenseModel};
use crate::weights::{
    DenseDecoderLayerWeights, DenseFullAttentionWeights, DenseLinearAttentionWeights,
    DenseMlpWeights, DenseProjection, NativeFullAttentionQkvLayout, NativeLinearAttentionLayout,
    convert_dense_projection_to_register_order, convert_layer_projections_to_register_order,
};

text_generation::impl_hybrid_model_runtime_and_layers!(
    model = Qwen35DenseModel,
    guard = DenseLayerWeightGuard,
    layer = DenseDecoderLayerWeights,
    linear = DenseLinearAttentionWeights,
    full = DenseFullAttentionWeights,
    mlp = DenseMlpWeights,
    projection = DenseProjection,
    linear_layout = NativeLinearAttentionLayout,
    full_layout = NativeFullAttentionQkvLayout,
    config_fn = hybrid_config_from_qwen,
    release_maps = |model| {
        model.weights.release_shard_maps();
    },
    convert_layer = convert_layer_projections_to_register_order,
    convert_proj = convert_dense_projection_to_register_order,
    mismatch_msg = "dense Qwen3.5 decoder state kind does not match layer weights"
);
