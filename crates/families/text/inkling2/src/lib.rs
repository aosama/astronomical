//! Inkling 2 Mini: a looped sparse text model. Its vision tower is not
//! served yet (issue #2772).
//!
//! The schedule (which physical layer runs on which of the 48 visits) is
//! the recognition crate's. This crate holds the forward and the layout of
//! the decoder state a request carries. It starts no drafter.

#[cfg(feature = "direct-mlx")]
mod array_helpers;
mod chat;
mod decoder_state_layout;
#[cfg(feature = "direct-mlx")]
mod depth_attention;
#[cfg(feature = "direct-mlx")]
mod layer_weights;
#[cfg(feature = "direct-mlx")]
mod loop_forward;
#[cfg(feature = "direct-mlx")]
mod message_gate;
#[cfg(feature = "direct-mlx")]
mod model;
#[cfg(feature = "direct-mlx")]
mod relative_attention;
#[cfg(feature = "direct-mlx")]
mod routed_experts;
#[cfg(feature = "direct-mlx")]
mod self_attention;
#[cfg(feature = "direct-mlx")]
mod serving;
#[cfg(feature = "direct-mlx")]
mod short_convolution;
mod text_configuration;
#[cfg(feature = "direct-mlx")]
mod visit;
#[cfg(feature = "direct-mlx")]
mod visit_state;
#[cfg(feature = "direct-mlx")]
mod weight_loading;

pub use chat::{
    Inkling2GenerationProcessor, InklingChatTokenizer, InklingChatTokenizerError,
    InklingRequestLimits, InklingRequestOutput,
};
pub use decoder_state_layout::{VisitStateShape, visit_decoder_state_layout};
#[cfg(feature = "direct-mlx")]
pub use loop_forward::VisitEvaluation;
#[cfg(feature = "direct-mlx")]
pub use model::{ForwardObservations, Inkling2Model};
#[cfg(feature = "direct-mlx")]
pub use serving::{
    Inkling2ChatStart, Inkling2ChatStartup, Inkling2InferenceExecution, Inkling2ServingModel,
    Inkling2StartupError, Inkling2TextEngine, ValidatedInkling2Artifact, start_inkling2_chat,
};
pub use text_configuration::{InklingConfigurationError, InklingTextConfiguration};

#[cfg(test)]
mod decoder_state_layout_tests;
#[cfg(all(test, feature = "direct-mlx"))]
mod forward_parts_tests;
#[cfg(test)]
mod text_configuration_tests;
