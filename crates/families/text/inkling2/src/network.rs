//! The language model's arithmetic.
//!
//! Each part of the model is one type that loads its own weights and
//! applies itself, so a tensor's name appears only in the part that uses
//! it. [`LanguageModel`] assembles the parts and walks the forward plan.
//! Nothing here knows about requests, chat or serving.

mod affine_projection;
mod array_ops;
mod attention;
mod block_stream;
mod depth_mixer;
mod experts;
mod forward_pass;
mod language_model;
mod layer;
mod loop_messages;
mod message_gate;
mod output_head;
mod precision;
mod short_convolution;
mod tensors;
mod token_embedding;
mod weight_arrays;

pub(crate) use affine_projection::AffineProjection;
pub(crate) use array_ops::forward_error;
pub(crate) use forward_pass::GraphEvaluation;
pub(crate) use language_model::{ExpertPlacement, ForwardChunkOutput, LanguageModel};
pub(crate) use precision::{narrowed, wide_scalar, widened};
pub(crate) use tensors::{PackTensors, TensorScope};
pub(crate) use weight_arrays::{WeightArrays, byte_count_of};

#[cfg(test)]
mod language_model_tests;
#[cfg(all(test, feature = "direct-mlx"))]
mod ssd_streamed_model_tests;
#[cfg(test)]
mod synthetic_pack;
