//! What a drafted round needs from the model it drafts for.

use mlx_bridge::MlxArray;
use text_generation::execution_error::TextExecutionError;

use super::speculation_session_admission::VerificationTokenChoice;
use crate::model::draft_tree_verification::DraftTreeTarget;
use crate::{PerformanceAttribution, RequestDecoderStateStack};
use engine_core::speculative_decoding::tree_rows::TreeRows;

/// Repetition-penalty parameters resolved on the GPU inside `vocabulary_top_k`
/// when no structured-generation grammar mask requires host raw-logit readback
/// (`#3645`).
#[derive(Clone, Copy)]
pub struct GpuRepetitionPenalty<'round> {
    pub repetition_penalty_thousandths: u16,
    pub penalized_token_ids: &'round [u32],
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

/// A model a session can decode in drafted rounds: a draft tree's target,
/// plus the steps the model does its own way.
pub trait DraftRoundTarget: DraftTreeTarget + Sized {
    /// State carried from verification to `commit_round_tree` so the target
    /// can either advance a tree pass or rewind a linear-chain verify pass.
    type RoundCommit;

    /// Whether this target captures single-stream (`hidden_size`) taps from a
    /// multi-lane (Flash-Next / Qwen 4) forward for a hosted DFlash drafter.
    fn supports_multi_lane_single_stream_taps(&self) -> bool {
        false
    }

    /// True when the active request's decoder state cannot verify branching
    /// draft trees (for example when Qwen 4's sparse `astro_decoder_state_cache`
    /// is offloaded to SSD) and must constrain proposed trees to a linear chain.
    fn requires_linear_draft_chain(
        &self,
        _request_decoder_state: &RequestDecoderStateStack,
    ) -> bool {
        false
    }

    /// Verifies one round's tree as this model serves a forward. The pass
    /// is evaluated here, because its routes are resolved in that evaluation
    /// and a refused pass has to be run again.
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
    /// model converts for it: the preparation mode and count of converted
    /// projections, or `None` when this device cannot run even the standard
    /// Metal tree kernels.
    fn prepare_for_draft_trees(
        &mut self,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Option<DraftTreePreparation>, TextExecutionError>;

    /// Frees `drafter_load_bytes` under the memory limit for a drafter
    /// about to load and reports whether room was secured. A model that holds
    /// every weight returns `Unsupported`, and its drafter is refused when the
    /// room is not already there; one that keeps streamed weights only while
    /// there is room gives some of them back and reports `RoomSecured` or
    /// `InsufficientRoom`.
    fn make_room_for_a_drafter(&mut self, _drafter_load_bytes: u64) -> DrafterRoomDecision {
        DrafterRoomDecision::Unsupported
    }
}
