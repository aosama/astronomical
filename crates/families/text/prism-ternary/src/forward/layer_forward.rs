//! 1-lane decoder-layer forward pass for `PrismTernaryModel`: owns Prism's
//! Hadamard-rotated projection dispatch while generating runtime and layer
//! methods from `text_generation::impl_hybrid_model_runtime_and_layers!`.

use model_primitives::affine_concatenation::{
    FusedFullAttentionQkvLayout, FusedLinearAttentionLayout,
};

use super::model::{PrismLayerWeightGuard, PrismTernaryModel};
use crate::weights::{
    PrismDecoderLayerWeights, PrismDenseMlpWeights, PrismFullAttentionWeights,
    PrismLinearAttentionWeights, PrismProjection, convert_layer_projections_to_register_order,
    convert_prism_projection_to_register_order,
};

text_generation::impl_hybrid_model_runtime_and_layers!(
    model = PrismTernaryModel,
    guard = PrismLayerWeightGuard,
    layer = PrismDecoderLayerWeights,
    linear = PrismLinearAttentionWeights,
    full = PrismFullAttentionWeights,
    mlp = PrismDenseMlpWeights,
    projection = PrismProjection,
    linear_layout = FusedLinearAttentionLayout,
    full_layout = FusedFullAttentionQkvLayout,
    config_fn = hybrid_config_from_prism,
    release_maps = |model| {
        model.weights.release_shard_map();
    },
    convert_layer = convert_layer_projections_to_register_order,
    convert_proj = convert_prism_projection_to_register_order,
    mismatch_msg = "Prism decoder state kind does not match layer weights"
);
