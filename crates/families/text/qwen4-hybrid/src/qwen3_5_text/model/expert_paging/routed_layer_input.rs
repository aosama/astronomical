//! One expert layer's routed input, passed by reference through every way of
//! serving the layer, so each serving path names it once instead of
//! restating the same eight arguments.

use mlx_bridge::MlxArray;

use crate::qwen3_5_core::model::attention::mixer_out_engine::PrePreparedAneInputTiles;
use crate::qwen3_5_text::expert_streaming::expert_pager::Qwen3_5ExpertPager;
use crate::qwen3_5_text::model::feed_forward_weights::Qwen3_5MoEFeedForwardWeights;

/// Everything the serving paths read about one layer's routed forward. It
/// borrows from the forward that built it, which keeps it free to copy.
#[derive(Clone, Copy)]
pub(in crate::qwen3_5_text::model) struct RoutedLayerInput<'forward> {
    pub(in crate::qwen3_5_text::model) expert_pager: &'forward Qwen3_5ExpertPager,
    pub(in crate::qwen3_5_text::model) layer_index: usize,
    pub(in crate::qwen3_5_text::model) token_count: i32,
    pub(in crate::qwen3_5_text::model) selected_indices: &'forward MlxArray,
    pub(in crate::qwen3_5_text::model) selected_scores: &'forward MlxArray,
    pub(in crate::qwen3_5_text::model) mixture_of_experts_weights:
        &'forward Qwen3_5MoEFeedForwardWeights,
    pub(in crate::qwen3_5_text::model) hidden_states: &'forward MlxArray,
    pub(in crate::qwen3_5_text::model) should_use_compiled_elementwise_graphs: bool,
    pub(in crate::qwen3_5_text::model) pre_prepared_ane_tiles:
        Option<&'forward PrePreparedAneInputTiles>,
}
