//! Weight containers, native projection fusion, register-order conversion,
//! multi-shard / Atlas resident binding, and optional in-checkpoint MoE MTP
//! head loading for `qwen35-moe`.

mod binding;
pub mod fusion;
mod layer_weights;
pub mod mtp_head_weights;
mod projection;
pub mod register_order;

pub use binding::{BoundMoeArtifact, bind_moe_artifact};
pub use fusion::{
    FusedNativeFullAttentionQkv, FusedNativeLinearAttentionInputs, FusedProjectionCounts,
    NativeFullAttentionQkvLayout, NativeLinearAttentionLayout,
    fuse_decoder_layer_shared_projections,
};
pub use layer_weights::{
    MoeAttentionWeights, MoeDecoderLayerWeights, MoeFeedForwardWeights, MoeFullAttentionWeights,
    MoeLinearAttentionWeights, MoeModelWeights, MoeRouterGateWeights,
};
pub use mtp_head_weights::{MoeMtpHeadLayerWeights, MoeMtpHeadWeights, load_moe_mtp_head_weights};
pub use projection::{
    MoeAffineWeights, MoeProjection, MoeProjectionStorage, quantized_affine_slice,
    retain_affine_weights,
};
pub use register_order::{convert_moe_projection_to_register_order, projection_error};
