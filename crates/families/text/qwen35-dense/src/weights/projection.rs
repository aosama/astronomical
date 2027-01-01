//! Native dense Qwen 3.5 projection type aliases over
//! `text_generation::layers::native_fusion::NativeAffineProjection`.

pub use model_primitives::affine_concatenation::OwnedAffineWeights as DenseAffineWeights;
pub use text_generation::layers::native_fusion::{
    NativeAffineProjection as DenseProjection,
    NativeAffineProjectionStorage as DenseProjectionStorage,
};
