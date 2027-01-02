//! Inkling 2: a family of sparse text models whose decoder may run a
//! stretch of its layers several times per token (issue #2775).
//!
//! - `pack`: one pack described, from its `config.json`, as a typed value.
//! - `plan`: the order one token's layers run in, worked out at load.
//! - `network`: the model's parts and the forward that walks the plan.
//! - `request_memory`: what a request carries from token to token.
//! - `chat`: the prompt format and the reading of replies.
//! - `serving`: the adapter to the text shell's generation loop.
//! - `vision`: pictures turned into rows the language model reads.
//!
//! Dependencies point one way: `pack`, then `plan`, then `network`, then
//! `serving`. `chat` depends on none of the model code.

mod chat;
#[cfg(feature = "direct-mlx")]
mod metal_kernels;
#[cfg(feature = "direct-mlx")]
mod network;
// Pure data that needs no MLX. Only the MLX modules read them, so they
// are compiled with those modules.
#[cfg(feature = "direct-mlx")]
mod pack;
#[cfg(feature = "direct-mlx")]
mod plan;
#[cfg(feature = "direct-mlx")]
mod request_memory;
#[cfg(feature = "direct-mlx")]
mod serving;
mod vision;

pub use chat::{
    Inkling2ChatFormatError, Inkling2GenerationProcessor, Inkling2ReplyReader,
    Inkling2RequestLimits,
};
#[cfg(feature = "direct-mlx")]
pub use serving::{
    Inkling2ChatStart, Inkling2ChatStartup, Inkling2DecodeProfilerHarness, Inkling2StartupError,
    Inkling2TextEngine, start_inkling2_chat,
};
pub use vision::PictureTiling;
