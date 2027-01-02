//! Family-agnostic contract for a model decoded in drafted speculative rounds.

use std::any::Any;

use engine_core::speculative_decoding::dflash_drafter::{
    DFlashDraftTarget, DynamicContextShortlist, SlotCandidates,
};
use engine_core::speculative_decoding::drafter_discovery::DrafterPairing;
use engine_core::speculative_decoding::tree_rows::TreeRows;
use mlx_bridge::MlxArray;
use model_primitives::PerformanceAttribution;
use runtime_integration::MlxRuntime;

use super::draft_tree_size::DraftTreeTargetShape;
use super::speculation_session_admission::VerificationTokenChoice;
use crate::decoder_state::RequestDecoderStateStack;
use crate::execution_error::TextExecutionError;

/// Repetition-penalty parameters resolved on the GPU inside `vocabulary_top_k`
/// when no structured-generation grammar mask requires host raw-logit readback
/// (`#3645`).
#[derive(Clone, Copy)]
pub struct GpuRepetitionPenalty<'round> {
    pub repetition_penalty_thousandths: u16,
    pub penalized_token_ids: &'round [u32],
}

/// Inputs to [`DraftRoundModel::score_shortlist_candidates`].
pub struct ShortlistScoreRequest<'request> {
    pub dynamic_shortlist: Option<&'request DynamicContextShortlist>,
    pub device_memo_slot: &'request mut Option<Box<dyn DraftShortlistDeviceState>>,
    pub hidden_rows: &'request MlxArray,
    pub candidate_count: i32,
}

/// The tree one round verifies.
pub struct RoundTree<'round> {
    pub tree_rows: &'round TreeRows,
    /// Where the tree's anchor sits: every token before it is in the state.
    pub anchor_position: u32,
    /// The layers whose hidden rows the drafter reads next round.
    pub tap_layer_ids: &'round [i32],
    /// How the target chooses its token after every verified row, folded into
    /// the verify pass's single evaluation so picking needs no extra GPU wait.
    pub target_token_choice: VerificationTokenChoice,
    /// Request-scoped `splitmix64` sampling seed for fused GPU keyed Gumbel-max
    /// sampling (`#3645`).
    pub keyed_seed: u64,
    /// Optional device-side ancestor-aware repetition penalty (`#3645`).
    pub gpu_repetition_penalty: Option<GpuRepetitionPenalty<'round>>,
    /// When `true` (active structured generation grammar mask or unsupported
    /// top-k/tree-row width), keep `[1, rows, vocabulary]` float32 logits in
    /// the single GPU evaluation for sequential host verification.
    pub retain_raw_logits_for_constraints: bool,
}

impl<'round> RoundTree<'round> {
    /// Builds an unconstrained greedy (`HighestLogit`) verification request.
    #[must_use]
    pub const fn greedy(
        tree_rows: &'round TreeRows,
        anchor_position: u32,
        tap_layer_ids: &'round [i32],
    ) -> Self {
        Self {
            tree_rows,
            anchor_position,
            tap_layer_ids,
            target_token_choice: VerificationTokenChoice::HighestLogit,
            keyed_seed: 0,
            gpu_repetition_penalty: None,
            retain_raw_logits_for_constraints: false,
        }
    }
}

/// Already-evaluated sampling arrays produced inside the verify pass's single
/// GPU evaluation.
pub enum EvaluatedTargetTokenChoices {
    /// `[1, rows]` uint32 argmax token ids.
    HighestLogit { argmax_token_ids: MlxArray },
    /// `[1, rows]` uint32 final picked token ids from fused GPU top-k + top-p
    /// + optional ancestor repetition penalty + keyed Gumbel-max (`#3645`).
    PickedTokens { picked_token_ids: MlxArray },
    /// `[1, rows, top_k]` uint32 ids and float32 probabilities (fallback when
    /// `top_k > 64`).
    TopKTopP {
        distribution_token_ids: MlxArray,
        distribution_probabilities: MlxArray,
    },
    /// `[1, rows, vocabulary]` float32 logits retained for sequential
    /// structured-generation verification.
    RawLogits { per_row_logits: MlxArray },
}

/// What one verified draft round returns: the target taps for the drafter's
/// next round, already-evaluated sampling arrays for `pick`, and the opaque
/// state handle needed to commit the kept chain.
pub struct VerifiedRoundTree<Commit> {
    /// One `[1, rows, hidden]` tap array per requested target tap layer.
    pub hidden_state_taps: Vec<MlxArray>,
    pub target_token_choices: EvaluatedTargetTokenChoices,
    pub commit: Commit,
}

/// Outcome of asking a target model to make room for a loading drafter.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DrafterRoomDecision {
    /// This target cannot evict reclaimable weights; caller checks free space.
    Unsupported,
    /// Reclaimable weights were adjusted and the drafter fits under the limit.
    RoomSecured,
    /// Even after evicting reclaimable weights, the limit leaves insufficient room.
    InsufficientRoom {
        free_bytes: u64,
        required_bytes: u64,
    },
}

/// How a target prepared its weights and Metal kernels for draft-tree
/// verification.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DraftTreePreparation {
    /// Target projections converted into M5 register order (`0` on Apple GPUs
    /// without matrix units, where projections stay in MLX's own layout).
    pub converted_projection_count: usize,
    /// True when this GPU proved the M5 matrix-unit kernels and converted
    /// target projections, so the hosted drafter's linears should also convert
    /// into register order; false when both target and drafter serve in MLX's
    /// own quantized layout (issue #2649).
    pub uses_register_ordered_kernels: bool,
}

/// Opaque per-session device memo holding gathered dynamic shortlist head rows
/// without leaking family-specific rotation types into `text-generation`.
pub trait DraftShortlistDeviceState: Any {
    /// Bytes held on device by the memoized shortlist tensors.
    fn payload_byte_count(&self) -> u64;

    /// Mutable downcast handle for the owning target's shortlist implementation.
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// Family-agnostic contract implemented by any text model (directly or via a
/// thin family adapter) that supports speculative draft-tree rounds.
pub trait DraftRoundModel: Sized {
    /// State carried from verification to `commit_round_tree` so the target
    /// can either advance a tree pass or rewind a linear-chain verify pass.
    type RoundCommit;

    /// Graphics-processor runtime owning the target's buffers and graph.
    fn runtime(&self) -> &MlxRuntime;

    /// View of the target that lends token embeddings and output head logits
    /// to the hosted DFlash drafter.
    fn as_dflash_draft_target(&self) -> &dyn DFlashDraftTarget;

    /// Target pairing dimensions checked when discovering a compatible drafter.
    fn target_pairing(&self) -> DrafterPairing;

    /// Target architecture dimensions used to choose the draft-tree shape.
    fn target_tree_shape(&self, drafter_block_size: u32) -> DraftTreeTargetShape;

    /// True when target tap layer indices should be remapped for multi-lane
    /// residual architectures (such as Flash-Next / Qwen 4).
    fn uses_multi_lane_capture_taps(&self) -> bool {
        false
    }

    /// Current cumulative blocking GPU evaluation count for round stage timing.
    fn blocking_evaluation_count(&self) -> u64 {
        0
    }

    /// True when the active request's decoder state cannot verify branching
    /// draft trees and must constrain proposed trees to a linear chain.
    fn requires_linear_draft_chain(
        &self,
        _request_decoder_state: &RequestDecoderStateStack,
    ) -> bool {
        false
    }

    /// Optional two-tier shortlist scoring hook. Returning `None` falls back
    /// to scoring the full target output head via [`Self::as_dflash_draft_target`].
    fn score_shortlist_candidates(
        &self,
        _request: ShortlistScoreRequest<'_>,
    ) -> Result<Option<SlotCandidates>, TextExecutionError> {
        Ok(None)
    }

    /// Verifies one round's tree as this model serves a forward. The pass is
    /// evaluated here so routes resolve once and a refused pass can retry.
    fn verify_tree_pass(
        &self,
        tree: RoundTree<'_>,
        decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<VerifiedRoundTree<Self::RoundCommit>, TextExecutionError>;

    /// Commits `kept_row_indices` (anchor first) from a verified round into
    /// `decoder_state`.
    fn commit_tree_rows(
        &self,
        decoder_state: &mut RequestDecoderStateStack,
        round_commit: Self::RoundCommit,
        kept_row_indices: &[usize],
    ) -> Result<(), TextExecutionError>;

    /// Declares the kernels a drafted round needs and converts what this
    /// model converts for it, or returns `None` when this device cannot run
    /// the standard Metal tree kernels.
    fn prepare_draft_tree_kernels(
        &mut self,
        attribution: &mut PerformanceAttribution,
    ) -> Result<Option<DraftTreePreparation>, TextExecutionError>;

    /// Frees `required_bytes` under the memory limit for a drafter about to
    /// load and reports whether room was secured.
    fn reclaim_memory_for_drafter(&mut self, _required_bytes: u64) -> DrafterRoomDecision {
        DrafterRoomDecision::Unsupported
    }
}
