//! The shared Qwen3.5 model base type and its paging-free execution pieces.

pub mod attention;
pub mod drafting;
pub mod forward;
pub mod gated_delta_layers;
pub mod loading;

#[cfg(feature = "direct-mlx")]
use attention::full_attention_validation;
#[cfg(feature = "direct-mlx")]
pub use attention::{
    decoder_layer_attention, differentiable_attention, full_attention, one_row_exact_attention,
    output_gate_engine,
};
#[cfg(feature = "direct-mlx")]
pub use drafting::{
    draft_tree_verification, drafted_row_boundaries, exact_tree_attention_groups,
    lazy_tree_attention_mask, tree_attention_measurement, tree_layer_attention,
};
#[cfg(feature = "direct-mlx")]
pub use forward::{
    empty_state_forward, prefill_forward, routed_expert_selection,
    sorted_expert_shared_combination_switch, target_forward_graph,
};
#[cfg(feature = "direct-mlx")]
pub use gated_delta_layers::gated_delta;
#[cfg(feature = "direct-mlx")]
pub use loading::{
    base, bound_weight_dtype_flow, disk_embedding_rows, embedding_row_reads, layer_additions,
    live_memory_observation, loading_geometry, loading_pipeline, mlx_layout_projection,
    probe_token_ids, register_ordered_projections, serving_model, shared_model_methods,
};

#[cfg(feature = "direct-mlx")]
pub use base::Qwen3_5ModelBase;
#[cfg(feature = "direct-mlx")]
pub use decoder_layer_attention::Qwen3_5DecoderLayerAttentionOutput;
#[cfg(feature = "direct-mlx")]
pub use serving_model::Qwen3_5VisionTowerOwner;
