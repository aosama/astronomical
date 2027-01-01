//! Decoder-layer and whole-model weight containers owned by `qwen35-dense`,
//! reusing generic 1-lane hybrid containers from
//! `text_generation::layers::hybrid_weights`.

use text_generation::layers::hybrid_weights::{
    HybridAttentionWeights, HybridDecoderLayerWeights, HybridFullAttentionWeights,
    HybridLinearAttentionWeights, HybridMlpWeights,
};

use super::fusion::{NativeFullAttentionQkvLayout, NativeLinearAttentionLayout};
use super::projection::DenseProjection;

pub type DenseLinearAttentionWeights =
    HybridLinearAttentionWeights<DenseProjection, NativeLinearAttentionLayout>;
pub type DenseFullAttentionWeights =
    HybridFullAttentionWeights<DenseProjection, NativeFullAttentionQkvLayout>;
pub type DenseAttentionWeights = HybridAttentionWeights<
    DenseProjection,
    NativeLinearAttentionLayout,
    NativeFullAttentionQkvLayout,
>;
pub type DenseMlpWeights = HybridMlpWeights<DenseProjection>;
pub type DenseDecoderLayerWeights = HybridDecoderLayerWeights<
    DenseProjection,
    NativeLinearAttentionLayout,
    NativeFullAttentionQkvLayout,
>;

/// Whole resident weights of a native dense Qwen 3.5 model.
pub type DenseModelWeights = qwen_format::decoder::hybrid_binding::HybridModelWeights<
    DenseProjection,
    DenseDecoderLayerWeights,
>;

/// Returns mutable references to every projection in `layer`.
pub fn layer_projections(layer: &mut DenseDecoderLayerWeights) -> Vec<&mut DenseProjection> {
    layer.collect_projections_mut()
}
