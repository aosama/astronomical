//! Native dense sibling row concatenation delegating to
//! `text_generation::layers::native_fusion`.

pub use model_primitives::affine_concatenation::FusedProjectionCounts;
use runtime_integration::{MlxRuntime, MlxRuntimeError};
pub use text_generation::layers::hybrid_weights::{
    HybridFusedFullQkv, HybridFusedLinearInputs, HybridFusedMlpGateUp,
};
pub use text_generation::layers::native_fusion::{
    NativeFullAttentionQkvLayout, NativeLinearAttentionLayout,
};
use text_generation::layers::native_fusion::{
    concat_native_bound_projections, fuse_native_attention_layer,
};

use super::layer_weights::{DenseDecoderLayerWeights, DenseMlpWeights};
use super::projection::{DenseProjection, DenseProjectionStorage};

/// Concatenated native Gated DeltaNet input projection.
pub type FusedNativeLinearAttentionInputs =
    HybridFusedLinearInputs<DenseProjection, NativeLinearAttentionLayout>;

/// Concatenated native interleaved full-attention projection.
pub type FusedNativeFullAttentionQkv =
    HybridFusedFullQkv<DenseProjection, NativeFullAttentionQkvLayout>;

/// Concatenated `[gate_proj; up_proj]` projection for one dense SwiGLU MLP.
pub type FusedDenseMlpGateUp = HybridFusedMlpGateUp<DenseProjection>;

/// Fuses eligible sibling projections in one dense decoder layer in place.
pub fn fuse_decoder_layer_shared_projections(
    runtime: &MlxRuntime,
    layer: &mut DenseDecoderLayerWeights,
) -> Result<FusedProjectionCounts, MlxRuntimeError> {
    let mut counts = fuse_native_attention_layer(
        runtime,
        &mut layer.attention_weights,
        module_name,
        DenseProjection::bound,
        DenseProjection::named,
        mark_fused,
    )?;
    if let Some(padding) = fuse_mlp_gate_up(runtime, &mut layer.mlp_weights)? {
        counts.dense_mlp_layers += 1;
        counts.added_padding_bytes = counts.added_padding_bytes.saturating_add(padding);
    }
    Ok(counts)
}

fn fuse_mlp_gate_up(
    runtime: &MlxRuntime,
    mlp: &mut DenseMlpWeights,
) -> Result<Option<u64>, MlxRuntimeError> {
    text_generation::layers::hybrid_weights::fuse_hybrid_mlp_gate_up(
        runtime,
        mlp,
        module_name,
        |rt, name, projs| {
            concat_native_bound_projections(
                rt,
                name,
                projs,
                DenseProjection::bound,
                DenseProjection::named,
            )
        },
        mark_fused,
    )
}

fn module_name(proj: &DenseProjection) -> &str {
    proj.module_name.as_str()
}

fn mark_fused(proj: &mut DenseProjection) {
    proj.storage = DenseProjectionStorage::FusedIntoParent;
}
