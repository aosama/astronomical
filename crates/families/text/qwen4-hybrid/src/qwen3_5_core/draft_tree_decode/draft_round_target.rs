//! Qwen draft-round target trait and adapter into
//! `text_generation::speculative::draft_round_target::DraftRoundModel`.
//!
//! Shared round-tree value types are re-exported from `text-generation`. The
//! `DraftRoundTarget` trait stays here so `qwen-backbone` and external
//! callers keep their exact contract unchanged.

use engine_core::speculative_decoding::dflash_drafter::{
    DFlashDraftTarget, DynamicContextShortlist, SlotCandidates,
};
use engine_core::speculative_decoding::drafter_discovery::DrafterPairing;
use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;
use text_generation::speculative::draft_round_target::{
    DraftRoundModel, DraftShortlistDeviceState,
};
pub use text_generation::speculative::draft_round_target::{
    DraftTreePreparation, DrafterRoomDecision, EvaluatedTargetTokenChoices, GpuRepetitionPenalty,
    RoundTree, VerifiedRoundTree,
};
use text_generation::speculative::draft_tree_size::{
    DraftTreeTargetShape, query_heads_per_key_value_head,
};

use super::shortlist_candidates::score_qwen_shortlist_candidates_if_serving;
use crate::qwen3_5_core::model::draft_tree_verification::DraftTreeTarget;
use crate::qwen3_5_core::{PerformanceAttribution, RequestDecoderStateStack};

/// A model a session can decode in drafted rounds: a draft tree's target,
/// plus the steps the model does its own way.
pub trait DraftRoundTarget: DraftTreeTarget + Sized {
    /// State carried from verification to `commit_round_tree`.
    type RoundCommit;

    /// Whether this target captures single-stream (`hidden_size`) taps from a
    /// multi-lane (Flash-Next / Qwen 4) forward for a hosted DFlash drafter.
    fn supports_multi_lane_single_stream_taps(&self) -> bool {
        false
    }

    /// True when the active request's decoder state cannot verify branching
    /// draft trees and must constrain proposed trees to a linear chain.
    fn requires_linear_draft_chain(
        &self,
        _request_decoder_state: &RequestDecoderStateStack,
    ) -> bool {
        false
    }

    /// Verifies one round's tree as this model serves a forward.
    fn verify_round_tree(
        &self,
        round_tree: RoundTree<'_>,
        request_decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<VerifiedRoundTree<Self::RoundCommit>, TextExecutionError>;

    /// Commits `kept_rows` (anchor first) from a verified round into
    /// `request_decoder_state`.
    fn commit_round_tree(
        &self,
        request_decoder_state: &mut RequestDecoderStateStack,
        commit: Self::RoundCommit,
        kept_rows: &[usize],
    ) -> Result<(), TextExecutionError>;

    /// Declares the kernels a drafted round needs and converts what this
    /// model converts for it, or returns `None` when unsupported.
    fn prepare_for_draft_trees(
        &mut self,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Option<DraftTreePreparation>, TextExecutionError>;

    /// Frees `drafter_load_bytes` under the memory limit for a drafter about
    /// to load and reports whether room was secured.
    fn make_room_for_a_drafter(&mut self, _drafter_load_bytes: u64) -> DrafterRoomDecision {
        DrafterRoomDecision::Unsupported
    }
}

/// Unified adapter exposing either `&Target` (for round execution) or
/// `&mut Target` (for drafter loading) to `text_generation::speculative`.
pub(super) enum QwenDraftRoundModel<'target, Target> {
    Shared(&'target Target),
    Exclusive(&'target mut Target),
}

impl<Target> QwenDraftRoundModel<'_, Target> {
    fn target(&self) -> &Target {
        match self {
            Self::Shared(target) => target,
            Self::Exclusive(target) => target,
        }
    }
}

impl<Target: DraftRoundTarget> DraftRoundModel for QwenDraftRoundModel<'_, Target> {
    type RoundCommit = Target::RoundCommit;

    fn runtime(&self) -> &MlxRuntime {
        self.target().draft_tree_model_base().runtime()
    }

    fn as_dflash_draft_target(&self) -> &dyn DFlashDraftTarget {
        self.target().draft_tree_model_base()
    }

    fn target_pairing(&self) -> DrafterPairing {
        let target = self.target();
        let target_config = target.draft_tree_model_base().config();
        let target_residual_lane_count = target_config
            .qwen4_exp_architecture()
            .map_or(1, |architecture| architecture.residual_lane_count);
        DrafterPairing {
            target_layer_count: target_config.layer_count() as i32,
            target_hidden_size: target_config.hidden_size() as i32,
            target_vocabulary_size: target_config.vocabulary_size() as i32,
            target_residual_lane_count,
            supports_multi_lane_single_stream_taps: target.supports_multi_lane_single_stream_taps(),
            supports_final_norm_tap: false,
        }
    }

    fn target_tree_shape(&self, drafter_block_size: u32) -> DraftTreeTargetShape {
        let target_config = self.target().draft_tree_model_base().config();
        DraftTreeTargetShape {
            expert_count: target_config.expert_count(),
            hidden_size: target_config.hidden_size(),
            query_heads_per_key_value_head: query_heads_per_key_value_head(
                target_config.query_head_count(),
                target_config.key_value_head_count(),
            ),
            drafter_block_size,
        }
    }

    fn uses_multi_lane_capture_taps(&self) -> bool {
        self.target()
            .draft_tree_model_base()
            .config()
            .qwen4_exp_architecture()
            .is_some()
    }

    fn blocking_evaluation_count(&self) -> u64 {
        graph_host_step::evaluation_counts().blocking_evaluations
    }

    fn requires_linear_draft_chain(
        &self,
        request_decoder_state: &RequestDecoderStateStack,
    ) -> bool {
        self.target()
            .requires_linear_draft_chain(request_decoder_state)
    }

    fn score_shortlist_candidates(
        &self,
        dynamic_shortlist: Option<&DynamicContextShortlist>,
        device_memo_slot: &mut Option<Box<dyn DraftShortlistDeviceState>>,
        hidden_rows: &MlxArray,
        candidate_count: i32,
    ) -> Result<Option<SlotCandidates>, TextExecutionError> {
        score_qwen_shortlist_candidates_if_serving(
            self.target().draft_tree_model_base(),
            dynamic_shortlist,
            device_memo_slot,
            hidden_rows,
            candidate_count,
        )
    }

    fn verify_tree_pass(
        &self,
        tree: RoundTree<'_>,
        decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<VerifiedRoundTree<Self::RoundCommit>, TextExecutionError> {
        self.target().verify_round_tree(tree, decoder_state)
    }

    fn commit_tree_rows(
        &self,
        decoder_state: &mut RequestDecoderStateStack,
        round_commit: Self::RoundCommit,
        kept_row_indices: &[usize],
    ) -> Result<(), TextExecutionError> {
        self.target()
            .commit_round_tree(decoder_state, round_commit, kept_row_indices)
    }

    fn prepare_draft_tree_kernels(
        &mut self,
        attribution: &mut PerformanceAttribution,
    ) -> Result<Option<DraftTreePreparation>, TextExecutionError> {
        match self {
            Self::Exclusive(target) => target.prepare_for_draft_trees(attribution),
            Self::Shared(_) => Err(TextExecutionError::InvalidInput {
                description: "prepare_draft_tree_kernels requires exclusive target access",
            }),
        }
    }

    fn reclaim_memory_for_drafter(&mut self, required_bytes: u64) -> DrafterRoomDecision {
        match self {
            Self::Exclusive(target) => target.make_room_for_a_drafter(required_bytes),
            Self::Shared(_) => DrafterRoomDecision::Unsupported,
        }
    }
}
