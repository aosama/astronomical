//! Native MLX execution for the Qwen-Image-2.1 denoising transformer.
//!
//! Port of the diffusers `QwenImage21Transformer2DModel` (single-stream, block-causal,
//! `causal_condition` modulation, one shared modulation projection for all 32 blocks). Every
//! projection is the artifact's 4-bit affine quantization, loaded directly into MLX's quantized
//! matmul layout. The high-risk index logic — 3-axis RoPE, block-causal segmentation, target
//! masks, the timestep sinusoid — reuses the family's unit-tested pure modules; this
//! module owns the MLX binding and the block equations.

pub(crate) mod blocks;
mod denoising_session;
mod execution;
mod first_block_cache;
pub(crate) mod fused_kernels;
mod preparation;
mod weights;

pub use denoising_session::{AstroImagePrefixKeyValueCache, QwenImage21DenoisingSession};
pub use execution::{
    DEFAULT_BLOCKS_PER_SUBMISSION, QwenImage21PreparedBlockProfile, QwenImage21Transformer,
};
pub use first_block_cache::{FirstBlockCacheTelemetry, FirstBlockResidualCacheConfig};
pub use preparation::QwenImage21TransformerRequest;
