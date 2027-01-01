//! Decoder-layer and whole-model weight containers owned by `prism-ternary`,
//! reusing generic 1-lane hybrid containers from
//! `text_generation::layers::hybrid_weights`.

use std::rc::Rc;

use mlx_bridge::MlxArray;
use model_primitives::affine_concatenation::{
    FusedFullAttentionQkvLayout, FusedLinearAttentionLayout,
};
use runtime_integration::MlxSafetensors;
use text_generation::layers::hybrid_weights::{
    HybridAttentionWeights, HybridDecoderLayerWeights, HybridFullAttentionWeights,
    HybridLinearAttentionWeights, HybridMlpWeights,
};

use super::projection::{PrismAffineWeights, PrismProjection};
use crate::rotation::HadamardRotation;

pub type PrismLinearAttentionWeights =
    HybridLinearAttentionWeights<PrismProjection, FusedLinearAttentionLayout>;
pub type PrismFullAttentionWeights =
    HybridFullAttentionWeights<PrismProjection, FusedFullAttentionQkvLayout>;
pub type PrismAttentionWeights = HybridAttentionWeights<
    PrismProjection,
    FusedLinearAttentionLayout,
    FusedFullAttentionQkvLayout,
>;
pub type PrismDenseMlpWeights = HybridMlpWeights<PrismProjection>;
pub type PrismDecoderLayerWeights = HybridDecoderLayerWeights<
    PrismProjection,
    FusedLinearAttentionLayout,
    FusedFullAttentionQkvLayout,
>;

/// Whole bound Prism ternary model weights.
#[derive(Debug)]
pub struct PrismModelWeights {
    pub embedding_weights: PrismAffineWeights,
    pub embedding_rotation: Option<Rc<HadamardRotation>>,
    pub final_normalization_weight: MlxArray,
    pub output_head: PrismProjection,
    pub has_tied_embeddings: bool,
    pub decoder_layer_weights: Vec<PrismDecoderLayerWeights>,
    pub shard_map: Option<MlxSafetensors>,
}

impl PrismModelWeights {
    /// Drops the backing safetensors map once all tensors are materialized or
    /// converted to register order so original bytes are not kept alive twice.
    pub fn release_shard_map(&mut self) {
        self.shard_map = None;
    }
}

/// Returns mutable references to every projection owned by one decoder layer.
pub fn layer_projections(layer: &mut PrismDecoderLayerWeights) -> Vec<&mut PrismProjection> {
    layer.collect_projections_mut()
}
