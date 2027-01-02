//! The DFlash and DFlash2 block drafters (z-lab, MIT), translated from
//! z-lab's MLX reference `dflash/model_mlx.py`; see
//! `third-party/THIRD_PARTY_NOTICES`.
//!
//! One pass drafts a whole block: the last committed token followed by mask
//! slots goes through a few layers that attend to fused target hidden rows,
//! and the target's own head scores every slot. The draft tree then searches
//! each slot's best candidates for the branches most likely to be kept.
//! DFlash2 adds convolutions inside every layer and a candidate selector that
//! scores how well one candidate follows another (`draft_lattice`); a DFlash
//! drafter's tree ranks each slot by the head alone
//! (`head_only_draft_lattice`).

#[cfg_attr(not(feature = "direct-mlx"), allow(dead_code))]
pub mod block_attention_mask;
#[cfg(feature = "direct-mlx")]
pub mod candidate_selector;
#[cfg(feature = "direct-mlx")]
pub mod draft_lattice;
pub mod draft_tree;
#[cfg(feature = "direct-mlx")]
mod drafter_attention;
pub mod drafter_checkpoint_format;
pub mod drafter_configuration;
mod drafter_configuration_fields;
#[cfg(feature = "direct-mlx")]
pub mod drafter_context_state;
#[cfg(feature = "direct-mlx")]
pub mod drafter_forward;
#[cfg(feature = "direct-mlx")]
pub mod drafter_linear;
#[cfg(feature = "direct-mlx")]
pub mod drafter_serving_packing;
#[cfg(feature = "direct-mlx")]
pub mod drafter_weights;
#[cfg(feature = "direct-mlx")]
mod drafter_weights_prepare;
pub mod dynamic_context_shortlist;
#[cfg(feature = "direct-mlx")]
pub mod grouped_dynamic_convolution;
#[cfg(feature = "direct-mlx")]
pub mod head_only_draft_lattice;
pub mod host_linear_chain_selector;
pub mod selector_codebook;
#[cfg(feature = "direct-mlx")]
pub mod semi_ar_forward;

#[cfg(test)]
mod drafter_checkpoint_format_tests;

#[cfg(feature = "direct-mlx")]
pub use candidate_selector::{PathChoice, ProposedPath, select_path};
#[cfg(feature = "direct-mlx")]
pub use draft_lattice::{SlotCandidates, draft_lattice, draft_lattice_from_candidates};
pub use draft_tree::{
    DraftLattice, DraftTree, DraftTreeOptions, KeyedNoise, RenewalRewardCostModel,
    TENSORFOLD_TREE_BLOCK_ROW_COUNT, best_first_draft_tree, served_longest_block_row_count,
    tree_block_row_count,
};
pub use drafter_checkpoint_format::{
    AffinePacking, DrafterCheckpointFormat, DrafterCheckpointFormatError, drafter_load_peak_bytes,
    read_drafter_checkpoint_format,
};
pub use drafter_configuration::{
    CandidateSelectorShape, DFlashDrafterConfiguration, DFlashDrafterConfigurationError,
    DrafterGeneration, DrafterLayerAttention, GroupedConvolutionShape, HEAD_ONLY_CANDIDATE_COUNT,
    MultiLaneTapIndexing, SelectorSoftcapMode,
};
#[cfg(feature = "direct-mlx")]
pub use drafter_context_state::{AttendedRows, DrafterContextStates};
#[cfg(feature = "direct-mlx")]
pub use drafter_forward::{
    DFlashDraftTarget, drafted_hidden_rows, drafted_hidden_rows_for_host_token_ids,
    drafted_hidden_rows_with_composed_convolution,
};
#[cfg(feature = "direct-mlx")]
pub use drafter_serving_packing::drafter_tensors_at_serving_packing;
#[cfg(feature = "direct-mlx")]
pub use drafter_weights::{
    DFlashDrafterWeights, DFlashDrafterWeightsError, SelectorCodebook, bind_drafter_weights,
};
pub use dynamic_context_shortlist::{
    DEFAULT_DYNAMIC_CONTEXT_RING_CAPACITY, DEFAULT_PROMPT_DYNAMIC_BUDGET, DynamicContextShortlist,
    StaticShortlistLookup,
};
#[cfg(feature = "direct-mlx")]
pub use head_only_draft_lattice::{
    head_only_draft_lattice, head_only_draft_lattice_from_candidates,
};
pub use host_linear_chain_selector::{
    HostLinearChainInputs, select_host_best_first_tree, select_host_linear_chain,
    select_host_semi_ar_block,
};
#[cfg(feature = "direct-mlx")]
pub use host_linear_chain_selector::{
    select_host_best_first_tree_from_candidates, select_host_linear_chain_from_candidates,
    select_host_semi_ar_block_from_candidates,
};
pub use selector_codebook::HostQ8Codebook;
#[cfg(feature = "direct-mlx")]
pub use semi_ar_forward::{SemiArPassState, semi_ar_chained_hidden_rows};

#[cfg(test)]
pub(in crate::speculative_decoding) mod drafter_configuration_tests;
