//! Qwen 3.5 text family surface: re-exports the shared `qwen-backbone` model
//! and expert-streaming types alongside this crate's owner-thread inference
//! engine (`inference_execution`).

#[cfg(feature = "direct-mlx")]
pub mod inference_execution;

#[cfg(feature = "direct-mlx")]
pub use inference_execution::{
    Qwen3_5TextEngine, Qwen3_5TextEngineTestControls, TextEngineSettings,
    safe_minimum_mlx_memory_ceiling_bytes,
};
#[cfg(feature = "direct-mlx")]
pub use qwen_backbone::model::{
    LaneMixingLayerInputs, LayerProbeShape, Qwen3_5MoEAstroExpertCachePlusStreamedPageRoute,
    Qwen3_5TargetForwardOutput, direct_expert_fetch_tally::DirectExpertFetchCounts,
    in_graph_table_serving::InGraphServingCounts, qwen3_5_moe_combine_experts,
    qwen3_5_moe_combine_partial_route_outputs_for_tests,
    qwen3_5_moe_restore_expert_assignment_order, qwen3_5_moe_route_experts,
    qwen3_5_moe_sort_expert_assignments, qwen3_5_moe_sorted_expert_weighted_sum,
    qwen3_5_moe_sorted_expert_weighted_sum_kernel, qwen3_5_moe_unsorted_expert_weighted_sum,
    reply_stage_tally::ReplyStageCounts, routed_reply_recording::RoutedReplyRecording,
};
#[cfg(feature = "direct-mlx")]
pub use qwen_backbone::{
    AstroExpertCache, DecoderLayerRecomputation, ExpertPagingError,
    PagedForwardMissingRouteCollector, PagedRouteValidationOutcome, Qwen3_5ExpertPager,
    Qwen3_5MoEPagedExecutionMode, Qwen3_5TextModel, RecordedDecoderLayerInput,
    RoutedExpertProjection, ValidatedQwen3_5Artifact, build_source_manifests,
    contiguous_selected_runs, model,
};
pub use qwen_backbone::{
    ORNITH_1_0_35B_OPTIQ_4BIT_MODEL_ID, ORNITH_1_0_35B_OPTIQ_4BIT_REVISION, RouteObservationRecord,
    RouteObservationRing, expert_streaming, sorted_unique_layer_routed_expert_ids,
};
