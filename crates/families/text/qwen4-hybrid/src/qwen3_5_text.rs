//! Qwen4 Hybrid streaming text model execution: SSD-streaming expert pager,
//! `astro_expert_cache` integration, forward/prefill/decode/speculative passes,
//! and owner-thread inference engine.

pub mod expert_streaming;
#[cfg(feature = "direct-mlx")]
pub mod inference_execution;
#[cfg(feature = "direct-mlx")]
pub mod model;

#[cfg(feature = "direct-mlx")]
use {::artifact_validation::*, ::engine_core::*, ::model_primitives::*};

pub use crate::qwen3_5_core::artifacts::{
    Qwen3_5ArtifactError, Qwen3_5ArtifactValidationError, Qwen3_5ArtifactValidator,
    ValidatedQwen3_5Artifact,
};
pub use crate::qwen3_5_core::configuration::{
    Qwen3_5Config, Qwen3_5ConfigError, Qwen3_5FeedForwardArchitecture,
};
#[cfg(feature = "direct-mlx")]
pub use crate::qwen3_5_core::decoder::request_decoder_state_from_config::request_decoder_state_from_qwen3_5_config;
#[cfg(feature = "direct-mlx")]
pub use crate::qwen3_5_core::model_math::weights::Qwen3_5Weights;
pub use crate::qwen3_5_core::text::{Qwen3_5Tokenizer, Qwen3_5TokenizerError};
pub use crate::qwen3_5_core::{
    ORNITH_1_0_35B_OPTIQ_4BIT_MODEL_ID, ORNITH_1_0_35B_OPTIQ_4BIT_REVISION, kernel_capability,
};
#[cfg(feature = "direct-mlx")]
pub use crate::qwen4_exp::Qwen4ExpModelBaseExt;
#[cfg(feature = "direct-mlx")]
pub use crate::qwen4_exp::accelerators::FlashNextModelAcceleratorsExt;

#[cfg(feature = "direct-mlx")]
pub use engine_core::expert_paging::{
    build_source_manifests, contiguous_selected_runs, last_prefill_chunk_demand_weight,
    load_quantized_expert_page,
};
pub use expert_streaming::route_observation::{
    RouteObservationRecord, RouteObservationRing, sorted_unique_layer_routed_expert_ids,
};
#[cfg(feature = "direct-mlx")]
pub use expert_streaming::{AstroExpertCache, ExpertPagingError, Qwen3_5ExpertPager};
#[cfg(feature = "direct-mlx")]
pub use inference_execution::{
    Qwen3_5TextEngine, Qwen3_5TextEngineTestControls, TextEngineSettings,
    safe_minimum_mlx_memory_ceiling_bytes,
};
#[cfg(feature = "direct-mlx")]
pub use model::layer_major_span_plan::{
    LayerMajorSpanPlan, layer_major_span_plan, layer_major_span_plan_up_to_frontier,
    layer_major_span_plan_with_pinned_prefixes,
};
#[cfg(feature = "direct-mlx")]
pub use model::{
    LaneMixingLayerInputs, LayerProbeShape, PagedForwardMissingRouteCollector,
    PagedRouteValidationOutcome, Qwen3_5MoEAstroExpertCachePlusStreamedPageRoute,
    Qwen3_5MoEPagedExecutionMode, Qwen3_5Model as Qwen3_5TextModel, Qwen3_5TargetForwardOutput,
    direct_expert_fetch_tally::DirectExpertFetchCounts,
    in_graph_table_serving::InGraphServingCounts, qwen3_5_moe_combine_experts,
    qwen3_5_moe_combine_partial_route_outputs_for_tests,
    qwen3_5_moe_restore_expert_assignment_order, qwen3_5_moe_route_experts,
    qwen3_5_moe_sort_expert_assignments, qwen3_5_moe_sorted_expert_weighted_sum,
    qwen3_5_moe_sorted_expert_weighted_sum_kernel, qwen3_5_moe_unsorted_expert_weighted_sum,
    reply_stage_tally::ReplyStageCounts, routed_reply_recording::RoutedReplyRecording,
};
#[cfg(feature = "direct-mlx")]
pub use text_generation::RequestDecoderStateStack;
#[cfg(feature = "direct-mlx")]
pub use text_generation::execution_error::TextExecutionError;
#[cfg(feature = "direct-mlx")]
pub use text_generation::model::model_chunking_configuration::TextModelChunkingConfiguration;
