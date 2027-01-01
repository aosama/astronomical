//! Decoder-layer and whole-model weight containers owned by `qwen35-dense`,
//! reusing generic 1-lane hybrid containers from
//! `text_generation::layers::hybrid_weights`.

use mlx_bridge::MlxArray;
use runtime_integration::MlxSafetensors;
use text_generation::layers::hybrid_weights::{
    HybridAttentionWeights, HybridDecoderLayerWeights, HybridFullAttentionWeights,
    HybridLinearAttentionWeights, HybridMlpWeights,
};

use super::fusion::{NativeFullAttentionQkvLayout, NativeLinearAttentionLayout};
use super::projection::{DenseAffineWeights, DenseProjection};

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
#[derive(Debug)]
pub struct DenseModelWeights {
    pub embedding_weights: DenseAffineWeights,
    pub final_normalization_weight: MlxArray,
    pub output_head: DenseProjection,
    pub has_tied_embeddings: bool,
    pub raw_hugging_face_norm_offsets_apply: bool,
    pub decoder_layer_weights: Vec<DenseDecoderLayerWeights>,
    pub shard_maps: Vec<MlxSafetensors>,
}

impl DenseModelWeights {
    pub fn release_shard_maps(&mut self) {
        self.shard_maps.clear();
    }
}

/// Returns mutable references to every projection in `layer`.
pub fn layer_projections(layer: &mut DenseDecoderLayerWeights) -> Vec<&mut DenseProjection> {
    layer.collect_projections_mut()
}
