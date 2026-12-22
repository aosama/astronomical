//! Qwen3.5 text model execution organized by domain subsystem.

mod decode;
mod expert_paging;
mod forward_pass;
mod layer_loading;
mod memory;
mod prefill;
mod speculative;

#[cfg(feature = "direct-mlx")]
use decode::in_graph_lookup_admission;
#[cfg(feature = "direct-mlx")]
use decode::in_graph_route_lookup;
#[cfg(feature = "direct-mlx")]
pub use decode::in_graph_table_serving;
#[cfg(feature = "direct-mlx")]
use decode::mixed_decode_execution;
#[cfg(feature = "direct-mlx")]
use decode::optimistic_table_serving;
pub use decode::reply_stage_tally;
#[cfg(feature = "direct-mlx")]
pub use decode::routed_reply_recording;
#[cfg(feature = "direct-mlx")]
use expert_paging::astro_expert_cache_plus_streamed_page_route;
#[cfg(feature = "direct-mlx")]
use expert_paging::deferred_expert_demand;
pub use expert_paging::direct_expert_fetch;
pub use expert_paging::direct_expert_fetch_tally;
#[cfg(feature = "direct-mlx")]
pub use expert_paging::expert_reuse;
use expert_paging::expert_streaming_stats;
use expert_paging::paged_execution;
use expert_paging::paged_execution_guards;
#[cfg(feature = "direct-mlx")]
use expert_paging::paged_execution_mode;
#[cfg(feature = "direct-mlx")]
use expert_paging::paged_route_resolution;
#[cfg(feature = "direct-mlx")]
pub use expert_paging::phase_aware_expert_residency;
#[cfg(feature = "direct-mlx")]
use expert_paging::request_expert_storage_read_tally;
#[cfg(feature = "direct-mlx")]
pub use expert_paging::route_observation;
use expert_paging::routed_layer_input;
#[cfg(feature = "direct-mlx")]
use expert_paging::streamed_expert_assignment_steps;
#[cfg(feature = "direct-mlx")]
pub use forward_pass::decision_readout;
pub use forward_pass::decoder_stack_suffix_forward;
#[cfg(feature = "direct-mlx")]
use forward_pass::forward_layer_weights;
use forward_pass::lane_mixing_decoder_layer;
#[cfg(feature = "direct-mlx")]
pub use forward_pass::layer_submission;
pub use forward_pass::streaming_model;
#[cfg(feature = "direct-mlx")]
use layer_loading::dense_layer_counts;
#[cfg(feature = "direct-mlx")]
pub use layer_loading::dense_layer_reads;
#[cfg(feature = "direct-mlx")]
use layer_loading::dense_layer_register_order;
#[cfg(feature = "direct-mlx")]
pub use layer_loading::dense_layer_streamer;
#[cfg(feature = "direct-mlx")]
use layer_loading::dense_streaming_loading;
#[cfg(feature = "direct-mlx")]
use layer_loading::streaming_expert_runtime_loading;
#[cfg(feature = "direct-mlx")]
pub use memory::dense_layer_mlx_working_buffer_probe;
#[cfg(feature = "direct-mlx")]
pub use memory::expert_layer_mlx_working_buffer_probe;
#[cfg(feature = "direct-mlx")]
pub use memory::layer_probe_shape;
pub use memory::memory_governance;
use memory::memory_governance_helpers;
use memory::model_memory_shape;
pub use prefill::held_prompt_expert_layer;
#[cfg(feature = "direct-mlx")]
use prefill::layer_major_checkpoint_parity;
#[cfg(feature = "direct-mlx")]
pub use prefill::layer_major_prefill;
#[cfg(feature = "direct-mlx")]
use prefill::layer_major_prefill_run;
#[cfg(feature = "direct-mlx")]
pub use prefill::layer_major_span_plan;
use prefill::layer_major_span_redo;
use prefill::layer_major_span_state;
pub use prefill::prefill_complete_layer_prefetch;
use prefill::prefill_partial_layer_read;
use prefill::token_row_gate_up;
pub use speculative::draft_round_costs;
pub use speculative::draft_tap_capture;
#[cfg(feature = "direct-mlx")]
pub use speculative::drafted_rows_verification;
#[cfg(feature = "direct-mlx")]
use speculative::flash_next_tree_verification;
pub use speculative::mtp_drafting;
pub use speculative::mtp_head;
use speculative::mtp_token_picks;
use speculative::qwen3_5_mtp_head;
use speculative::tree_verification_forward;

#[cfg(feature = "direct-mlx")]
pub use crate::qwen3_5_core::model_math::{feed_forward_weights, output_combination, routing};

pub use crate::model::streaming_model::Qwen3_5TextModel as Qwen3_5Model;
pub use crate::qwen3_5_core::model::Qwen3_5ModelBase;
pub use crate::qwen3_5_core::model_math::{forward_contract, weights};
#[cfg(feature = "direct-mlx")]
pub use lane_mixing_decoder_layer::LaneMixingLayerInputs;
#[cfg(feature = "direct-mlx")]
pub use layer_probe_shape::LayerProbeShape;
pub use text_generation::execution_error as error;

#[cfg(feature = "direct-mlx")]
pub use crate::qwen3_5_core::model::target_forward_graph::Qwen3_5TargetForwardOutput;
#[cfg(feature = "direct-mlx")]
pub use error::TextExecutionError;
#[cfg(feature = "direct-mlx")]
pub use text_generation::model::model_chunking_configuration::TextModelChunkingConfiguration;
#[cfg(feature = "direct-mlx")]
pub use weights::Qwen3_5Weights;

#[cfg(feature = "direct-mlx")]
pub use crate::qwen3_5_core::artifacts::{Qwen3_5ShardIndex, ValidatedQwen3_5Artifact};
#[cfg(feature = "direct-mlx")]
pub use crate::qwen3_5_core::configuration::Qwen3_5FeedForwardArchitecture;
#[cfg(feature = "direct-mlx")]
pub use crate::qwen3_5_core::vision::{Qwen3_5VisionModel, visual_embedding_injection};
#[cfg(feature = "direct-mlx")]
pub use text_generation::RequestDecoderStateStack;

#[cfg(feature = "direct-mlx")]
pub use astro_expert_cache_plus_streamed_page_route::Qwen3_5MoEAstroExpertCachePlusStreamedPageRoute;
#[cfg(feature = "direct-mlx")]
pub use mixed_decode_execution::qwen3_5_moe_combine_partial_route_outputs_for_tests;
#[cfg(feature = "direct-mlx")]
pub use output_combination::qwen3_5_moe_combine_experts;
#[cfg(feature = "direct-mlx")]
pub use paged_execution_mode::Qwen3_5MoEPagedExecutionMode;
#[cfg(feature = "direct-mlx")]
pub use paged_route_resolution::{PagedForwardMissingRouteCollector, PagedRouteValidationOutcome};
#[cfg(feature = "direct-mlx")]
pub use routing::{
    qwen3_5_moe_restore_expert_assignment_order, qwen3_5_moe_route_experts,
    qwen3_5_moe_sort_expert_assignments, qwen3_5_moe_sorted_expert_weighted_sum,
    qwen3_5_moe_sorted_expert_weighted_sum_kernel, qwen3_5_moe_unsorted_expert_weighted_sum,
};
