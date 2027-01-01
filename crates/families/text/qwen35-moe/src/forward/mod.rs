//! Native 1-lane sparse MoE Qwen 3.5 model forward pass, layer execution,
//! MoE dispatch, and chunked prefill.

pub mod layer_forward;
pub mod model;
pub mod moe_forward;
pub mod prefill;
pub mod residency;

pub use model::Qwen35MoeModel;
pub use prefill::Qwen35MoePrefillChunkOutcome;
