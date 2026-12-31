//! Thin re-export of `text_generation::speculative::draft_tree_size`.

pub use text_generation::speculative::draft_tree_size::{
    COMPACT_DENSE_HIDDEN_SIZE_THRESHOLD, COMPACT_DENSE_NODE_BUDGET, DraftTreeTargetShape,
    MIXTURE_OF_EXPERTS_CHILDREN_PER_NODE, MIXTURE_OF_EXPERTS_NODE_BUDGET,
    draft_tree_options_for_target, query_heads_per_key_value_head,
};
