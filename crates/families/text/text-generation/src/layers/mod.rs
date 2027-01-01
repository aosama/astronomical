//! Pure post-projection transformer layer helpers shared across text model
//! families (Gated DeltaNet and GQA full attention over
//! `RequestDecoderStateStack`).
//!
//! Families keep 100% ownership of their weight structs, projection fusion
//! order, register-order policy, and forward loops, and call these helpers
//! after projecting activations so no family duplicates post-projection math
//! or state-commit logic.

#[cfg(feature = "direct-mlx")]
pub mod full_attention_layer;
#[cfg(feature = "direct-mlx")]
pub mod gated_delta_layer;
#[cfg(feature = "direct-mlx")]
pub mod hybrid_forward;
#[cfg(feature = "direct-mlx")]
pub mod hybrid_kernels;
#[cfg(feature = "direct-mlx")]
pub mod hybrid_layer_dispatch;
#[cfg(feature = "direct-mlx")]
pub mod hybrid_model;
#[cfg(feature = "direct-mlx")]
pub mod hybrid_runtime_macros;
#[cfg(feature = "direct-mlx")]
pub mod hybrid_serving_stretch;
#[cfg(feature = "direct-mlx")]
pub mod hybrid_weights;
#[cfg(feature = "direct-mlx")]
pub mod native_fusion;
#[cfg(feature = "direct-mlx")]
pub mod tree_layer_rows;

#[cfg(feature = "direct-mlx")]
pub use tree_layer_rows::TreeLayerRows;
