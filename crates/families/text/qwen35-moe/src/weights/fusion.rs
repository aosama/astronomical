//! Native sibling projection fusion for `qwen35-moe`, delegating to
//! `text_generation::layers::native_fusion`.

pub use model_primitives::affine_concatenation::FusedProjectionCounts;
use runtime_integration::{MlxRuntime, MlxRuntimeError};
pub use text_generation::layers::hybrid_weights::{HybridFusedFullQkv, HybridFusedLinearInputs};
use text_generation::layers::native_fusion::fuse_native_attention_layer;
pub use text_generation::layers::native_fusion::{
    NativeFullAttentionQkvLayout, NativeLinearAttentionLayout,
};

use super::layer_weights::MoeDecoderLayerWeights;
use super::projection::{MoeProjection, MoeProjectionStorage};

pub type FusedNativeLinearAttentionInputs =
    HybridFusedLinearInputs<MoeProjection, NativeLinearAttentionLayout>;

pub type FusedNativeFullAttentionQkv =
    HybridFusedFullQkv<MoeProjection, NativeFullAttentionQkvLayout>;

/// Fuses eligible sibling attention projections in one sparse MoE decoder layer.
pub fn fuse_decoder_layer_shared_projections(
    runtime: &MlxRuntime,
    layer: &mut MoeDecoderLayerWeights,
) -> Result<FusedProjectionCounts, MlxRuntimeError> {
    fuse_native_attention_layer(
        runtime,
        &mut layer.attention_weights,
        module_name,
        MoeProjection::bound,
        MoeProjection::named,
        set_fused_marker,
    )
}

fn module_name(projection: &MoeProjection) -> &str {
    projection.module_name.as_str()
}

fn set_fused_marker(projection: &mut MoeProjection) {
    projection.storage = MoeProjectionStorage::FusedIntoParent;
}

#[cfg(test)]
#[path = "fusion_tests.rs"]
mod fusion_tests;
