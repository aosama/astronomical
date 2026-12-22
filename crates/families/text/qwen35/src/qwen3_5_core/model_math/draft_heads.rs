//! Multi-token prediction head weights, coarse output heads, and draft vocabularies.

#[cfg(feature = "direct-mlx")]
pub mod coarse_draft_lm_head;
#[cfg(feature = "direct-mlx")]
pub mod draft_vocabulary;
#[cfg(feature = "direct-mlx")]
pub mod moe_mtp_head_weights;
#[cfg(feature = "direct-mlx")]
pub mod mtp_head_kind;
#[cfg(feature = "direct-mlx")]
pub mod mtp_head_layer_weights;
