//! One expert layer's routed input, passed by reference through every way of
//! serving the layer, so each serving path names it once instead of
//! restating the same eight arguments.

use mlx_bridge::MlxArray;

use crate::expert_streaming::expert_pager::Qwen3_5ExpertPager;
use crate::model::feed_forward_weights::Qwen3_5MoEFeedForwardWeights;

/// Everything the serving paths read about one layer's routed forward. It
/// borrows from the forward that built it, which keeps it free to copy.
#[derive(Clone, Copy)]
pub(in crate::model) struct RoutedLayerInput<'forward> {
    pub(in crate::model) expert_pager: &'forward Qwen3_5ExpertPager,
    pub(in crate::model) layer_index: usize,
    pub(in crate::model) token_count: i32,
    pub(in crate::model) selected_indices: &'forward MlxArray,
    pub(in crate::model) selected_scores: &'forward MlxArray,
    pub(in crate::model) mixture_of_experts_weights: &'forward Qwen3_5MoEFeedForwardWeights,
    pub(in crate::model) hidden_states: &'forward MlxArray,
    pub(in crate::model) should_use_compiled_elementwise_graphs: bool,
}
