//! Native 1-lane sparse MoE Qwen 3.5 projection type aliases over
//! `text_generation::layers::native_fusion::NativeAffineProjection`.

pub use model_primitives::affine_concatenation::OwnedAffineWeights as MoeAffineWeights;
use model_primitives::affine_concatenation::QuantizedAffineSlice;
use runtime_integration::MlxRuntimeError;
pub use text_generation::layers::native_fusion::{
    NativeAffineProjection as MoeProjection, NativeAffineProjectionStorage as MoeProjectionStorage,
};

/// Borrows the quantized fields of `weights` as a [`QuantizedAffineSlice`].
#[must_use]
pub fn quantized_affine_slice(weights: &MoeAffineWeights) -> Option<QuantizedAffineSlice<'_>> {
    weights.quantized_slice()
}

/// Clones `weights` by incrementing MLX array reference counts.
pub fn retain_affine_weights(
    weights: &MoeAffineWeights,
) -> Result<MoeAffineWeights, MlxRuntimeError> {
    weights.retain_clone()
}
