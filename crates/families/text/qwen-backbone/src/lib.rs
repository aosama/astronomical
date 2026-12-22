//! Shared Qwen 3.5 / Qwen 4 streaming text model backbone (issue #3430).
//!
//! Holds the SSD-streaming expert pager, `astro_expert_cache` integration,
//! `Qwen3_5TextModel` forward/prefill/decode/speculative/decision-readout
//! execution, and layer-major span planning. Shared cleanly by `qwen35`,
//! `qwen-decision-backbone` (Kev and Clef), and `qwen35-quantization-probe`
//! without any cross-family dependency on `qwen35`.

pub mod expert_streaming;
#[cfg(feature = "direct-mlx")]
pub mod model;

pub use ::prism_hadamard as prism_hadamard_qwen35;
pub use qwen_core::artifacts::{
    Qwen3_5ArtifactError, Qwen3_5ArtifactValidationError, Qwen3_5ArtifactValidator,
    ValidatedQwen3_5Artifact,
};
pub use qwen_core::configuration::{
    Qwen3_5Config, Qwen3_5ConfigError, Qwen3_5FeedForwardArchitecture,
};
#[cfg(feature = "direct-mlx")]
pub use qwen_core::decoder::request_decoder_state_from_config::request_decoder_state_from_qwen3_5_config;
pub use qwen_core::text::{Qwen3_5Tokenizer, Qwen3_5TokenizerError};
pub use qwen_core::{ORNITH_1_0_35B_OPTIQ_4BIT_MODEL_ID, ORNITH_1_0_35B_OPTIQ_4BIT_REVISION};
pub use qwen_model_core as qwen3_5_core;
pub use qwen_model_core::kernel_capability;
#[cfg(feature = "direct-mlx")]
pub use qwen_model_core::model_math::weights::Qwen3_5Weights;
pub use qwen4_flash_next as qwen4_exp;
#[cfg(feature = "direct-mlx")]
pub use qwen4_flash_next::Qwen4ExpModelBaseExt;
#[cfg(feature = "direct-mlx")]
pub use qwen4_flash_next::accelerators::FlashNextModelAcceleratorsExt;

#[cfg(feature = "direct-mlx")]
pub(crate) use ::artifact_validation;
#[cfg(feature = "direct-mlx")]
use artifact_validation::*;
#[cfg(feature = "direct-mlx")]
use engine_core::*;
#[cfg(any(test, feature = "direct-mlx"))]
use model_primitives::*;

#[cfg(feature = "direct-mlx")]
pub use engine_core::expert_paging::{
    build_source_manifests, contiguous_selected_runs, last_prefill_chunk_demand_weight,
    load_quantized_expert_page,
};
pub use expert_streaming::route_observation::{
    RouteObservationRecord, RouteObservationRing, sorted_unique_layer_routed_expert_ids,
};
#[cfg(feature = "direct-mlx")]
pub use expert_streaming::{
    AstroExpertCache, ExpertPagingError, Qwen3_5ExpertPager, RoutedExpertProjection,
};

#[cfg(feature = "direct-mlx")]
pub use model::decision_readout::DecoderLayerRecomputation;
#[cfg(feature = "direct-mlx")]
pub use model::decoder_stack_suffix_forward::RecordedDecoderLayerInput;
#[cfg(feature = "direct-mlx")]
pub use model::layer_major_span_plan::{
    LayerMajorSpanPlan, layer_major_span_plan, layer_major_span_plan_with_pinned_prefixes,
};
#[cfg(feature = "direct-mlx")]
pub use model::{
    PagedForwardMissingRouteCollector, PagedRouteValidationOutcome, Qwen3_5MoEPagedExecutionMode,
    Qwen3_5Model as Qwen3_5TextModel,
};
#[cfg(feature = "direct-mlx")]
pub use text_generation::RequestDecoderStateStack;
#[cfg(feature = "direct-mlx")]
pub use text_generation::execution_error::TextExecutionError;
#[cfg(feature = "direct-mlx")]
pub use text_generation::model::model_chunking_configuration::TextModelChunkingConfiguration;
