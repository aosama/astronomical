//! Drafting reply tokens with the model's multi-token-prediction head
//! (Flash-Next's, or a dense pack's) and checking them on the target in one
//! forward.
//!
//! A plain reply token costs one target forward: every layer is built once
//! and its missing experts are read from storage. A round here builds every
//! layer once for several tokens: the head drafts the tokens after the one
//! the target last chose, one target forward runs that token and the drafts
//! together, and the reply keeps each draft for as long as it is the token
//! the target itself chooses at that position. The reply is therefore
//! exactly the target's own; a refused draft only costs the storage reads
//! its row caused.
//!
//! The head sees every reply token with the target's real rows: after a
//! round its rows are cut back to where the round began and the kept tokens
//! are run again with the rows the verify forward produced.

use mlx_bridge::MlxArray;
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_core::draft_tree_decode::sequential_constrained_verification::SequentialLogitConstraints;
use crate::qwen3_5_core::draft_tree_decode::speculation_session_admission::VerificationTokenChoice;
use crate::qwen3_5_text::{PerformanceAttribution, RequestDecoderStateStack};

use crate::qwen3_5_text::model::Qwen3_5Model;
use crate::qwen3_5_text::model::mtp_head::MtpHeadState;
pub(in crate::qwen3_5_text::model) use crate::qwen3_5_text::model::mtp_token_picks::{
    PendingTokenPicks, build_pending_token_picks, build_pending_token_picks_with_candidates,
};

/// How the target chooses the reply's token after each verified row: the
/// request's own sampling, so a drafted reply follows the same law as an
/// undrafted one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetTokenChoice {
    /// `None` takes the highest-scoring token.
    pub sampling: Option<TopKTopPSampling>,
    /// Keys every sampled position, so a position's choice does not depend
    /// on how many rows were verified with it.
    pub keyed_seed: u64,
}

/// Top-k, then top-p, then temperature, as the reply path samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TopKTopPSampling {
    pub temperature_thousandths: u16,
    pub top_k: u16,
    pub top_p_thousandths: u16,
}

impl TargetTokenChoice {
    /// The choice for the highest-scoring token.
    #[must_use]
    pub const fn highest_scoring() -> Self {
        Self {
            sampling: None,
            keyed_seed: 0,
        }
    }

    #[must_use]
    pub const fn to_verification_token_choice(self) -> VerificationTokenChoice {
        match self.sampling {
            None => VerificationTokenChoice::HighestLogit,
            Some(sampling) => VerificationTokenChoice::TopKTopP {
                temperature_thousandths: sampling.temperature_thousandths,
                top_k: sampling.top_k,
                top_p_thousandths: sampling.top_p_thousandths,
            },
        }
    }
}

/// The head's first guess for the next round and the state it continues
/// from, already kicked off asynchronously at the end of the previous round.
struct NextDraft {
    first_draft_picks: PendingTokenPicks,
    /// True when `first_draft_picks` already mapped columns to vocabulary IDs
    /// on the GPU (via `CoarseDraftLmHead`), so host `draft_vocabulary`
    /// remapping is skipped.
    uses_gpu_mapped_candidates: bool,
    /// `[1, 1, width]`: the head's state at that position, Flash-Next's
    /// lanes or a dense head's normalized hidden state.
    head_states: MlxArray,
}

/// One reply's drafting state.
pub struct MtpDraftingSession {
    head_state: MtpHeadState,
    next_draft: Option<NextDraft>,
    /// Drafts offered and drafts the target agreed with, for reporting.
    pub drafted_token_count: u64,
    pub accepted_draft_count: u64,
    pub round_count: u64,
}

/// Where one round starts.
#[derive(Clone, Copy, Debug)]
pub struct MtpRoundStart {
    /// The token the target last chose, which has not run through it yet.
    pub last_chosen_token_id: u32,
    /// That token's position.
    pub starting_position_tokens: u32,
    /// The most tokens the head drafts after it.
    pub maximum_draft_count: usize,
}

/// What one round adds to the reply.
pub struct MtpRoundOutcome {
    /// Accepted drafts followed by the target's next token (not yet run).
    pub reply_token_ids: Vec<u32>,
    pub drafted_token_count: usize,
    pub accepted_draft_count: usize,
}

/// Draft candidates produced by the MTP head before target verification,
/// allowing the caller to chain zero-GPU suffix extensions onto `draft_token_ids`.
pub struct PreparedMtpDraftRound {
    head_checkpoint_before_round: crate::qwen3_5_text::model::mtp_head::MtpHeadRoundCheckpoint,
    pub draft_token_ids: Vec<u32>,
    draft_duration: std::time::Duration,
}

impl Qwen3_5Model {
    /// Starts drafting for a reply: runs the head over `prompt_token_ids`
    /// with the target's rows for them (`prompt_rows`, `[1, tokens, width]`,
    /// before the final norm) so its attention has seen them.
    /// `first_reply_token_id` is the token the target chose after the last
    /// of them. The engine passes only the reply's first token, so the
    /// head's attention starts at the reply rather than at the prompt.
    pub fn begin_mtp_drafting(
        &self,
        prompt_token_ids: &[u32],
        prompt_rows: &MlxArray,
        first_reply_token_id: u32,
        target_token_choice: TargetTokenChoice,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MtpDraftingSession, TextExecutionError> {
        if prompt_token_ids.is_empty() {
            return Err(TextExecutionError::InvalidInput {
                description: "drafting starts after a prompt of at least one token",
            });
        }
        let mut session = MtpDraftingSession {
            head_state: MtpHeadState::empty(self.chunking.full_attention_key_value_growth_tokens)?,
            next_draft: None,
            drafted_token_count: 0,
            accepted_draft_count: 0,
            round_count: 0,
        };
        // Each prompt token's row pairs with the token after it.
        let mut following_token_ids = prompt_token_ids[1..].to_vec();
        following_token_ids.push(first_reply_token_id);
        self.run_head_over_kept_tokens(
            &mut session,
            &following_token_ids,
            prompt_rows,
            target_token_choice,
            performance_attribution,
        )?;
        Ok(session)
    }

    /// Drafts the MTP head's candidate tokens and checkpoints head state so
    /// the caller may optionally chain suffix tokens before target verification.
    pub fn draft_mtp_round_candidates(
        &self,
        session: &mut MtpDraftingSession,
        round_start: MtpRoundStart,
        target_token_choice: TargetTokenChoice,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<PreparedMtpDraftRound, TextExecutionError> {
        let head_checkpoint_before_round = session.head_state.checkpoint_for_round()?;
        let round_started_at = std::time::Instant::now();
        let draft_token_ids = self.draft_reply_tokens(
            session,
            round_start,
            target_token_choice,
            performance_attribution,
        )?;
        Ok(PreparedMtpDraftRound {
            head_checkpoint_before_round,
            draft_token_ids,
            draft_duration: round_started_at.elapsed(),
        })
    }

    /// Verifies a prepared (and optionally suffix-extended) MTP round on the
    /// target, honoring optional sequential logit constraints, and advances the
    /// MTP head asynchronously on the kept tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_prepared_mtp_round(
        &self,
        session: &mut MtpDraftingSession,
        round_start: MtpRoundStart,
        prepared_round: PreparedMtpDraftRound,
        request_decoder_state: &mut RequestDecoderStateStack,
        target_token_choice: TargetTokenChoice,
        logit_constraints: Option<&SequentialLogitConstraints>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MtpRoundOutcome, TextExecutionError> {
        self.verify_and_advance_mtp_round(
            session,
            prepared_round.head_checkpoint_before_round,
            round_start,
            &prepared_round.draft_token_ids,
            prepared_round.draft_duration,
            request_decoder_state,
            target_token_choice,
            logit_constraints,
            performance_attribution,
        )
    }

    /// One round: draft the tokens after the last chosen one, verify them
    /// on the target, and keep what the target agrees with.
    pub fn advance_mtp_drafting_round(
        &self,
        session: &mut MtpDraftingSession,
        round_start: MtpRoundStart,
        request_decoder_state: &mut RequestDecoderStateStack,
        target_token_choice: TargetTokenChoice,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MtpRoundOutcome, TextExecutionError> {
        let prepared = self.draft_mtp_round_candidates(
            session,
            round_start,
            target_token_choice,
            performance_attribution,
        )?;
        self.verify_prepared_mtp_round(
            session,
            round_start,
            prepared,
            request_decoder_state,
            target_token_choice,
            None,
            performance_attribution,
        )
    }

    /// Verifies externally proposed draft tokens (for example from a
    /// context-copy suffix proposer) without running the MTP head for drafting,
    /// while still updating the MTP head asynchronously on the kept tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn advance_external_draft_round(
        &self,
        session: &mut MtpDraftingSession,
        round_start: MtpRoundStart,
        proposed_draft_token_ids: &[u32],
        request_decoder_state: &mut RequestDecoderStateStack,
        target_token_choice: TargetTokenChoice,
        logit_constraints: Option<&SequentialLogitConstraints>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MtpRoundOutcome, TextExecutionError> {
        if proposed_draft_token_ids.is_empty() {
            return Err(TextExecutionError::InvalidInput {
                description: "an external draft round proposes at least one token",
            });
        }
        let head_checkpoint_before_round = session.head_state.checkpoint_for_round()?;
        // Any precomputed next_draft from the previous round is replaced after
        // verification folds the newly kept tokens into the head.
        session.next_draft = None;
        self.verify_and_advance_mtp_round(
            session,
            head_checkpoint_before_round,
            round_start,
            proposed_draft_token_ids,
            std::time::Duration::ZERO,
            request_decoder_state,
            target_token_choice,
            logit_constraints,
            performance_attribution,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_and_advance_mtp_round(
        &self,
        session: &mut MtpDraftingSession,
        head_checkpoint_before_round: crate::qwen3_5_text::model::mtp_head::MtpHeadRoundCheckpoint,
        round_start: MtpRoundStart,
        draft_token_ids: &[u32],
        draft_duration: std::time::Duration,
        request_decoder_state: &mut RequestDecoderStateStack,
        target_token_choice: TargetTokenChoice,
        logit_constraints: Option<&SequentialLogitConstraints>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MtpRoundOutcome, TextExecutionError> {
        let mut verified_token_ids = Vec::with_capacity(draft_token_ids.len() + 1);
        verified_token_ids.push(round_start.last_chosen_token_id);
        verified_token_ids.extend_from_slice(draft_token_ids);
        let verify_started_at = std::time::Instant::now();
        let (reply_token_ids, accepted_draft_count, kept_target_rows) =
            if let Some(constraints) = logit_constraints.filter(|c| c.is_active()) {
                self.verify_and_rewind_constrained_mtp_rows(
                    &verified_token_ids,
                    draft_token_ids,
                    round_start.last_chosen_token_id,
                    round_start.starting_position_tokens,
                    target_token_choice,
                    constraints,
                    request_decoder_state,
                    performance_attribution,
                )?
            } else {
                self.verify_and_rewind_unconstrained_mtp_rows(
                    &verified_token_ids,
                    draft_token_ids,
                    round_start,
                    target_token_choice,
                    request_decoder_state,
                    performance_attribution,
                )?
            };
        let verified_at = std::time::Instant::now();
        session.round_count += 1;
        session.drafted_token_count += draft_token_ids.len() as u64;
        session.accepted_draft_count += accepted_draft_count as u64;
        // The head's own draft rows give way to the kept tokens with the
        // target's rows.
        session.head_state.restore_to_round_checkpoint(
            head_checkpoint_before_round,
            self.config
                .qwen4_exp_architecture()
                .map_or(1, |architecture| architecture.indexer_compress_ratio as i32),
        )?;
        self.run_head_over_kept_tokens(
            session,
            &reply_token_ids,
            &kept_target_rows,
            target_token_choice,
            performance_attribution,
        )?;
        self.reply_measurement.stage_tally.record_draft_round(
            crate::qwen3_5_text::model::reply_stage_tally::DraftRoundStages {
                draft: draft_duration,
                verify: verified_at - verify_started_at,
                pick: std::time::Duration::ZERO,
                keep: verified_at.elapsed(),
            },
        );
        Ok(MtpRoundOutcome {
            reply_token_ids,
            drafted_token_count: draft_token_ids.len(),
            accepted_draft_count,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_and_rewind_unconstrained_mtp_rows(
        &self,
        verified_token_ids: &[u32],
        draft_token_ids: &[u32],
        round_start: MtpRoundStart,
        target_token_choice: TargetTokenChoice,
        request_decoder_state: &mut RequestDecoderStateStack,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(Vec<u32>, usize, MlxArray), TextExecutionError> {
        let verification = self.verify_drafted_rows_for_token_choice(
            verified_token_ids,
            round_start.starting_position_tokens,
            target_token_choice,
            request_decoder_state,
            performance_attribution,
        )?;
        let mut accepted_draft_count = 0;
        while accepted_draft_count < draft_token_ids.len()
            && verification.target_token_ids[accepted_draft_count]
                == draft_token_ids[accepted_draft_count]
        {
            accepted_draft_count += 1;
        }
        let reply_token_ids = verification.target_token_ids[..=accepted_draft_count].to_vec();
        let kept_row_count = accepted_draft_count + 1;
        let kept_target_rows = self.slice_kept_lane_rows(&verification.lanes, kept_row_count)?;
        self.keep_verified_rows_with_picks(verification, kept_row_count, request_decoder_state)?;
        Ok((reply_token_ids, accepted_draft_count, kept_target_rows))
    }

    /// The target's choice after every row of `per_row_logits`
    /// (`[1, rows, vocabulary]`), the first row being at
    /// `first_row_position`. A row's choice takes the position after its own.
    pub fn target_token_picks(
        &self,
        per_row_logits: &MlxArray,
        first_row_position: u32,
        target_token_choice: TargetTokenChoice,
    ) -> Result<Vec<u32>, TextExecutionError> {
        self.token_picks_over_rows(
            per_row_logits,
            first_row_position,
            target_token_choice,
            None,
        )
    }

    /// The head's drafts from its logits, chosen the way the target will
    /// choose at the same positions. When drafts score the draft
    /// vocabulary's rows, a logit's column is mapped to its token id before
    /// the keyed draw, so each token gets the noise keyed by its own id, as
    /// the target's token does.
    pub fn draft_token_picks(
        &self,
        head_logits: &MlxArray,
        first_row_position: u32,
        target_token_choice: TargetTokenChoice,
    ) -> Result<Vec<u32>, TextExecutionError> {
        self.token_picks_over_rows(
            head_logits,
            first_row_position,
            target_token_choice,
            self.serving_draft_vocabulary_token_ids(),
        )
    }

    /// Each row's choice; `column_token_ids` names the token each logit
    /// column stands for, `None` when column and token id are the same.
    fn token_picks_over_rows(
        &self,
        per_row_logits: &MlxArray,
        first_row_position: u32,
        target_token_choice: TargetTokenChoice,
        column_token_ids: Option<&[u32]>,
    ) -> Result<Vec<u32>, TextExecutionError> {
        let pending_picks =
            build_pending_token_picks(&self.runtime, per_row_logits, target_token_choice)?;
        self.evaluate_pending_picks(
            &pending_picks,
            first_row_position,
            target_token_choice,
            column_token_ids,
        )
    }

    fn evaluate_pending_picks(
        &self,
        pending_picks: &PendingTokenPicks,
        first_row_position: u32,
        target_token_choice: TargetTokenChoice,
        column_token_ids: Option<&[u32]>,
    ) -> Result<Vec<u32>, TextExecutionError> {
        let mut evaluation_arrays = Vec::with_capacity(2);
        pending_picks.append_evaluation_arrays(&mut evaluation_arrays);
        self.runtime.evaluate_arrays(&evaluation_arrays)?;
        pending_picks.resolve_evaluated(first_row_position, target_token_choice, column_token_ids)
    }

    /// Runs the head over tokens the reply keeps, each with the target's
    /// row at the position before it, and kicks off the next round's first
    /// draft picks asynchronously so the GPU overlaps head work with emission.
    fn run_head_over_kept_tokens(
        &self,
        session: &mut MtpDraftingSession,
        kept_token_ids: &[u32],
        preceding_target_rows: &MlxArray,
        target_token_choice: TargetTokenChoice,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(), TextExecutionError> {
        let head = self.mtp_head().ok_or(TextExecutionError::InvalidInput {
            description: "this checkpoint ships no multi-token-prediction head",
        })?;
        let token_indices = self.reply_token_indices(kept_token_ids)?;
        let head_input_rows = self.target_rows_for_head(head, preceding_target_rows)?;
        let head_output = self.forward_mtp_head(
            head,
            &token_indices,
            &head_input_rows,
            &mut session.head_state,
            performance_attribution,
        )?;
        let first_draft_picks = build_pending_token_picks_with_candidates(
            &self.runtime,
            &head_output.logits,
            head_output.candidate_token_ids.as_ref(),
            target_token_choice,
        )?;
        let uses_gpu_mapped_candidates = head_output.candidate_token_ids.is_some();
        // Submit the kept-token head forward and first draft's GPU picks
        // asynchronously so the GPU executes them while the host streams out
        // the round's accepted tokens.
        let mut async_roots = Vec::with_capacity(8);
        session
            .head_state
            .append_evaluation_arrays(&mut async_roots);
        async_roots.push(&head_output.states);
        first_draft_picks.append_evaluation_arrays(&mut async_roots);
        self.runtime.async_eval_arrays(&async_roots)?;
        session.next_draft = Some(NextDraft {
            first_draft_picks,
            uses_gpu_mapped_candidates,
            head_states: head_output.states,
        });
        Ok(())
    }

    /// `[1, tokens]` int32 indices of reply tokens, as the head reads them.
    fn reply_token_indices(&self, token_ids: &[u32]) -> Result<MlxArray, TextExecutionError> {
        let mut signed_token_ids = Vec::with_capacity(token_ids.len());
        for token_id in token_ids {
            signed_token_ids.push(*token_id as i32);
        }
        Ok(self
            .runtime
            .array_from_i32(&signed_token_ids, &[1, token_ids.len() as i32])?)
    }

    /// The head's drafts for this round. Each draft is chosen from the
    /// head's logits the way the target will choose at the same position:
    /// the highest-scoring token, or the request's sampling with the same
    /// keyed noise. Sharing the noise is what makes a sampled draft agree
    /// with the target whenever the two distributions are close; drafting
    /// the head's top token instead was kept only about half the time under
    /// sampling. Each further draft feeds the head its previous draft
    /// and its own state.
    fn draft_reply_tokens(
        &self,
        session: &mut MtpDraftingSession,
        round_start: MtpRoundStart,
        target_token_choice: TargetTokenChoice,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Vec<u32>, TextExecutionError> {
        let head = self.mtp_head().ok_or(TextExecutionError::InvalidInput {
            description: "this checkpoint ships no multi-token-prediction head",
        })?;
        let next_draft = session
            .next_draft
            .take()
            .ok_or(TextExecutionError::InvalidInput {
                description: "a drafting round needs the head's guess from the round before",
            })?;
        if round_start.maximum_draft_count == 0 {
            return Err(TextExecutionError::InvalidInput {
                description: "a drafting round drafts at least one token",
            });
        }
        let mut head_states = next_draft.head_states;
        let mut draft_token_ids = Vec::with_capacity(round_start.maximum_draft_count);
        let first_draft_token_id = self.resolve_draft_token_pick(
            &next_draft.first_draft_picks,
            round_start.starting_position_tokens,
            target_token_choice,
            next_draft.uses_gpu_mapped_candidates,
        )?;
        draft_token_ids.push(first_draft_token_id);
        while draft_token_ids.len() < round_start.maximum_draft_count {
            let previous_draft_token_id = *draft_token_ids.last().unwrap_or(&first_draft_token_id);
            let preceding_row_position =
                round_start.starting_position_tokens + draft_token_ids.len() as u32;
            let (draft_token_id, next_head_states) = self.draft_one_further_token(
                head,
                previous_draft_token_id,
                &head_states,
                preceding_row_position,
                &mut session.head_state,
                target_token_choice,
                performance_attribution,
            )?;
            draft_token_ids.push(draft_token_id);
            head_states = next_head_states;
        }
        Ok(draft_token_ids)
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_one_further_token(
        &self,
        head: &crate::qwen3_5_core::model_math::mtp_head_kind::MtpHead,
        previous_draft_token_id: u32,
        head_states: &MlxArray,
        preceding_row_position: u32,
        head_state: &mut MtpHeadState,
        target_token_choice: TargetTokenChoice,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(u32, MlxArray), TextExecutionError> {
        let draft_token_index = self
            .runtime
            .array_from_i32(&[previous_draft_token_id as i32], &[1, 1])?;
        let head_output = self.forward_mtp_head(
            head,
            &draft_token_index,
            head_states,
            head_state,
            performance_attribution,
        )?;
        // The draft stands where the target's choice after the row
        // before it will stand, so both read the same keyed noise.
        let draft_picks = build_pending_token_picks_with_candidates(
            &self.runtime,
            &head_output.logits,
            head_output.candidate_token_ids.as_ref(),
            target_token_choice,
        )?;
        let draft_token_id = self.resolve_draft_token_pick(
            &draft_picks,
            preceding_row_position,
            target_token_choice,
            head_output.candidate_token_ids.is_some(),
        )?;
        Ok((draft_token_id, head_output.states))
    }

    fn resolve_draft_token_pick(
        &self,
        pending_picks: &PendingTokenPicks,
        preceding_row_position: u32,
        target_token_choice: TargetTokenChoice,
        uses_gpu_mapped_candidates: bool,
    ) -> Result<u32, TextExecutionError> {
        let column_token_ids = (!uses_gpu_mapped_candidates)
            .then(|| self.serving_draft_vocabulary_token_ids())
            .flatten();
        Ok(self.evaluate_pending_picks(
            pending_picks,
            preceding_row_position,
            target_token_choice,
            column_token_ids,
        )?[0])
    }
}
