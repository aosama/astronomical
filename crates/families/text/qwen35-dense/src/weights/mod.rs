//! Native dense Qwen 3.5 weights, sibling fusion, register-order conversion,
//! multi-shard binding, optional dense MTP sidecar, and SSD streaming.

mod binding;
pub mod dense_streaming;
pub mod fusion;
pub mod layer_weights;
pub mod mtp_head_weights;
pub mod projection;
pub mod register_order;

pub use binding::{BoundDenseArtifact, bind_dense_artifact, bind_dense_decoder_layer_from_tensors};
pub use dense_streaming::DenseLayerStreamer;
pub use fusion::{
    FusedDenseMlpGateUp, FusedNativeFullAttentionQkv, FusedNativeLinearAttentionInputs,
    FusedProjectionCounts, NativeFullAttentionQkvLayout, NativeLinearAttentionLayout,
    fuse_decoder_layer_shared_projections,
};
pub use layer_weights::{
    DenseAttentionWeights, DenseDecoderLayerWeights, DenseFullAttentionWeights,
    DenseLinearAttentionWeights, DenseMlpWeights, DenseModelWeights, layer_projections,
};
pub use mtp_head_weights::{
    DenseMtpHeadLoadError, DenseMtpHeadWeights, LocatedDenseMtpHead, load_dense_mtp_head_weights,
    locate_dense_mtp_head,
};
pub use projection::{DenseAffineWeights, DenseProjection, DenseProjectionStorage};
pub use register_order::{
    convert_dense_projection_to_register_order, convert_layer_projections_to_register_order,
    projection_error,
};
