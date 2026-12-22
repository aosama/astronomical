//! Verifying a drafted block on a streamed target, and keeping only the
//! rows the target agrees with: a Flash-Next model's multi-token-prediction
//! drafts, or a block drafted for a plain Qwen 3.5 model.
//!
//! One forward runs the last chosen token and the drafts after it. Shared
//! experts are read from storage once for the whole block and every layer
//! is built once, which is where drafting saves time on a streamed model.
//! The forward leaves every row in the request's state, so it also captures
//! what a rewind needs: each linear-attention layer's state after every row
//! but the last, and the Flash-Next state before the forward. Keeping fewer
//! rows then moves the state back without running the target again. A plain
//! Qwen 3.5 model has no Flash-Next state, so its rewind is the
//! linear-attention state and the attention layers' offset alone.

use mlx_bridge::MlxArray;
use text_generation::decoder_state::family_decoder_state::FamilyDecoderState;
use text_generation::execution_error::TextExecutionError;
use text_generation::{
    AstroSsdPromptCacheBoundaryCheckpoint, AstroSsdPromptCacheBoundaryCheckpointCollector,
};

use crate::Qwen4ExpModelBaseExt as _;
use crate::qwen3_5_core::draft_tree_decode::draft_round_target::{
    EvaluatedTargetTokenChoices, RoundTree, VerifiedRoundTree,
};
use crate::qwen3_5_core::model::target_forward_graph::Qwen3_5TargetForwardGraph;
use crate::qwen3_5_core::model_math::forward_contract::decoder_state_arrays;
use crate::qwen3_5_text::{PagedRouteValidationOutcome, Qwen3_5MoEPagedExecutionMode};
use crate::qwen4_exp::drafted_rows_rewind::KeptDraftedRows;
use crate::qwen4_exp::request_state::Qwen4ExpRequestState;
use crate::{PerformanceAttribution, RequestDecoderStateStack};

use crate::qwen3_5_text::model::Qwen3_5Model;
use crate::qwen3_5_text::model::mtp_drafting::{
    PendingTokenPicks, TargetTokenChoice, build_pending_token_picks,
};
use crate::qwen3_5_text::model::tree_verification_forward::build_target_token_choice_arrays;

/// Rewind metadata captured alongside a drafted-row target verification so
/// rejected trailing rows can be unwound without re-running the target.
pub struct DraftedRowsRewindState {
    /// Entry `n - 1` holds the linear-attention state after the first `n` rows.
    row_boundaries: Vec<AstroSsdPromptCacheBoundaryCheckpoint>,
    family_state_before: Option<Box<dyn FamilyDecoderState>>,
    token_ids: Vec<u32>,
    starting_position_tokens: u32,
}

/// One verified block: what the target says after every row, and what
/// rewinding to fewer rows needs.
pub struct DraftedRowsVerification {
    /// `[1, rows, vocabulary]` float32: the target's logits after each row.
    pub per_row_logits: MlxArray,
    /// `[1, rows, lanes * hidden]`: the target's final lanes after each row,
    /// which the draft head continues from; a plain Qwen 3.5 model's one
    /// final hidden row, before the final normalization.
    pub lanes: MlxArray,
    rewind: DraftedRowsRewindState,
}

/// One verified block whose target token picks were folded into the verify
/// pass's single GPU evaluation so no second sync or materialized
/// `[1, rows, vocabulary]` logit tensor is needed.
pub struct VerifiedDraftedRowsWithPicks {
    pub target_token_ids: Vec<u32>,
    pub lanes: MlxArray,
    rewind: DraftedRowsRewindState,
}

/// What one forward of a drafted block produced, before it is known to keep.
struct ForwardedDraftedRows {
    per_row_logits: MlxArray,
    lanes: MlxArray,
    row_boundaries: Vec<AstroSsdPromptCacheBoundaryCheckpoint>,
}

struct ForwardedDraftedRowsWithPicks {
    pending_picks: PendingTokenPicks,
    lanes: MlxArray,
    row_boundaries: Vec<AstroSsdPromptCacheBoundaryCheckpoint>,
}

struct ForwardedLinearChainWithTaps {
    target_token_choices: EvaluatedTargetTokenChoices,
    hidden_state_taps: Vec<MlxArray>,
    row_boundaries: Vec<AstroSsdPromptCacheBoundaryCheckpoint>,
}

impl Qwen3_5Model {
    /// Forwards `token_ids` (the last chosen token, then the drafts) from
    /// `starting_position_tokens` and evaluates the result.
    ///
    /// The block is tried first with each partly held layer looking its
    /// routes up inside the graph, as a single reply token is
    /// (`in_graph_table_serving`): a block's rows seldom share experts, so
    /// stopping at the host once a layer cost a round more than it cost a
    /// token. A block a lookup refuses is forwarded again the exact way.
    pub fn verify_drafted_rows(
        &self,
        token_ids: &[u32],
        starting_position_tokens: u32,
        request_decoder_state: &mut RequestDecoderStateStack,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<DraftedRowsVerification, TextExecutionError> {
        if token_ids.len() < 2 {
            return Err(TextExecutionError::InvalidInput {
                description: "a drafted block verifies the last chosen token and at least one draft",
            });
        }
        let family_state_before = request_decoder_state.family_state_snapshot()?;
        let forwarded_rows = self.serve_reply_rows_resolving_expert_routes(
            token_ids.len(),
            request_decoder_state,
            |request_decoder_state| {
                self.forward_drafted_rows(
                    token_ids,
                    starting_position_tokens,
                    request_decoder_state,
                    performance_attribution,
                )
            },
        )?;
        Ok(DraftedRowsVerification {
            per_row_logits: forwarded_rows.per_row_logits,
            lanes: forwarded_rows.lanes,
            rewind: DraftedRowsRewindState {
                row_boundaries: forwarded_rows.row_boundaries,
                family_state_before,
                token_ids: token_ids.to_vec(),
                starting_position_tokens,
            },
        })
    }

    /// Forwards `token_ids` and evaluates the target's token picks for
    /// `target_token_choice` inside the verify pass's single GPU evaluation.
    pub fn verify_drafted_rows_for_token_choice(
        &self,
        token_ids: &[u32],
        starting_position_tokens: u32,
        target_token_choice: TargetTokenChoice,
        request_decoder_state: &mut RequestDecoderStateStack,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<VerifiedDraftedRowsWithPicks, TextExecutionError> {
        if token_ids.len() < 2 {
            return Err(TextExecutionError::InvalidInput {
                description: "a drafted block verifies the last chosen token and at least one draft",
            });
        }
        let family_state_before = request_decoder_state.family_state_snapshot()?;
        let forwarded = self.serve_reply_rows_resolving_expert_routes(
            token_ids.len(),
            request_decoder_state,
            |request_decoder_state| {
                self.forward_drafted_rows_with_token_choice(
                    token_ids,
                    starting_position_tokens,
                    target_token_choice,
                    request_decoder_state,
                    performance_attribution,
                )
            },
        )?;
        let target_token_ids = forwarded.pending_picks.resolve_evaluated(
            starting_position_tokens,
            target_token_choice,
            None,
        )?;
        Ok(VerifiedDraftedRowsWithPicks {
            target_token_ids,
            lanes: forwarded.lanes,
            rewind: DraftedRowsRewindState {
                row_boundaries: forwarded.row_boundaries,
                family_state_before,
                token_ids: token_ids.to_vec(),
                starting_position_tokens,
            },
        })
    }

    /// Verifies a linear-chain DFlash round through the causal multi-row
    /// forward (supporting Flash-Next's 4-lane hyper-connections, PLE n-gram
    /// table, and sparse attention indexer), capturing the drafter's
    /// single-stream taps and target token picks in the same single GPU
    /// evaluation.
    pub(in crate::qwen3_5_text::model) fn verify_linear_chain_round_with_taps(
        &self,
        round_tree: RoundTree<'_>,
        request_decoder_state: &mut RequestDecoderStateStack,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<VerifiedRoundTree<DraftedRowsRewindState>, TextExecutionError> {
        let token_ids = &round_tree.tree_rows.token_ids;
        if !round_tree.tree_rows.is_linear_chain() || token_ids.is_empty() {
            return Err(TextExecutionError::InvalidInput {
                description: "Flash-Next DFlash verification requires a non-empty linear chain",
            });
        }
        let family_state_before = request_decoder_state.family_state_snapshot()?;
        let forwarded = self.serve_reply_rows_resolving_expert_routes(
            token_ids.len(),
            request_decoder_state,
            |request_decoder_state| {
                self.forward_linear_chain_with_taps(
                    token_ids,
                    round_tree.anchor_position,
                    round_tree.tap_layer_ids,
                    round_tree.target_token_choice,
                    round_tree.retain_raw_logits_for_constraints,
                    request_decoder_state,
                    performance_attribution,
                )
            },
        )?;
        Ok(VerifiedRoundTree {
            hidden_state_taps: forwarded.hidden_state_taps,
            target_token_choices: forwarded.target_token_choices,
            commit: DraftedRowsRewindState {
                row_boundaries: forwarded.row_boundaries,
                family_state_before,
                token_ids: token_ids.clone(),
                starting_position_tokens: round_tree.anchor_position,
            },
        })
    }

    /// One forward of the block and its one evaluation. `None` when an
    /// in-graph lookup refused a layer, so the block's outputs are wrong.
    fn forward_drafted_rows(
        &self,
        token_ids: &[u32],
        starting_position_tokens: u32,
        request_decoder_state: &mut RequestDecoderStateStack,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Option<ForwardedDraftedRows>, TextExecutionError> {
        let (lanes, per_row_logits, row_boundary_collector) = self
            .build_drafted_rows_graph_and_logits(
                token_ids,
                starting_position_tokens,
                request_decoder_state,
                performance_attribution,
            )?;
        let Some(row_boundaries) = self.evaluate_drafted_rows_graph(
            request_decoder_state,
            row_boundary_collector,
            &lanes,
            &[&per_row_logits],
            performance_attribution,
        )?
        else {
            return Ok(None);
        };
        Ok(Some(ForwardedDraftedRows {
            per_row_logits,
            lanes,
            row_boundaries,
        }))
    }

    /// One forward of the block whose target picks join the same single
    /// evaluation, avoiding a separate pick wait and full-vocab logit retention.
    fn forward_drafted_rows_with_token_choice(
        &self,
        token_ids: &[u32],
        starting_position_tokens: u32,
        target_token_choice: TargetTokenChoice,
        request_decoder_state: &mut RequestDecoderStateStack,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Option<ForwardedDraftedRowsWithPicks>, TextExecutionError> {
        let (lanes, per_row_logits, row_boundary_collector) = self
            .build_drafted_rows_graph_and_logits(
                token_ids,
                starting_position_tokens,
                request_decoder_state,
                performance_attribution,
            )?;
        let pending_picks =
            build_pending_token_picks(&self.runtime, &per_row_logits, target_token_choice)?;
        let mut extra_roots = Vec::with_capacity(2);
        pending_picks.append_evaluation_arrays(&mut extra_roots);
        let row_boundaries = self.evaluate_drafted_rows_graph(
            request_decoder_state,
            row_boundary_collector,
            &lanes,
            &extra_roots,
            performance_attribution,
        )?;
        Ok(
            row_boundaries.map(|row_boundaries| ForwardedDraftedRowsWithPicks {
                pending_picks,
                lanes,
                row_boundaries,
            }),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_linear_chain_with_taps(
        &self,
        token_ids: &[u32],
        starting_position_tokens: u32,
        tap_layer_ids: &[i32],
        target_token_choice: crate::qwen3_5_core::draft_tree_decode::speculation_session_admission::VerificationTokenChoice,
        retain_raw_logits_for_constraints: bool,
        request_decoder_state: &mut RequestDecoderStateStack,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Option<ForwardedLinearChainWithTaps>, TextExecutionError> {
        self.begin_draft_tap_capture(tap_layer_ids, token_ids.len());
        let (lanes, per_row_logits, row_boundary_collector) = self
            .build_drafted_rows_graph_and_logits(
                token_ids,
                starting_position_tokens,
                request_decoder_state,
                performance_attribution,
            )?;
        let Some((_, hidden_state_taps)) = self.take_draft_taps()? else {
            return Err(TextExecutionError::InvalidInput {
                description: "a requested DFlash target hidden-state tap was never captured",
            });
        };
        let target_token_choices = build_target_token_choice_arrays(
            &self.runtime,
            &per_row_logits,
            target_token_choice,
            retain_raw_logits_for_constraints,
        )?;
        let mut extra_roots = Vec::with_capacity(2 + hidden_state_taps.len());
        crate::qwen3_5_text::model::tree_verification_forward::append_target_token_choice_evaluation_arrays(
            &target_token_choices,
            &mut extra_roots,
        );
        extra_roots.extend(hidden_state_taps.iter());
        let row_boundaries = self.evaluate_drafted_rows_graph(
            request_decoder_state,
            row_boundary_collector,
            &lanes,
            &extra_roots,
            performance_attribution,
        )?;
        Ok(
            row_boundaries.map(|row_boundaries| ForwardedLinearChainWithTaps {
                target_token_choices,
                hidden_state_taps,
                row_boundaries,
            }),
        )
    }

    fn evaluate_drafted_rows_graph(
        &self,
        request_decoder_state: &mut RequestDecoderStateStack,
        row_boundary_collector: Option<AstroSsdPromptCacheBoundaryCheckpointCollector>,
        lanes: &MlxArray,
        extra_roots: &[&MlxArray],
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Option<Vec<AstroSsdPromptCacheBoundaryCheckpoint>>, TextExecutionError> {
        // The outputs and lanes join the state's evaluation: a second
        // evaluation would be a second wait every round, and the last
        // layer's lookup, which only they depend on, has to run before the
        // forward is judged.
        let mut evaluation_arrays = decoder_state_arrays(request_decoder_state)?;
        if let Some(collector) = row_boundary_collector.as_ref() {
            evaluation_arrays.extend(collector.evaluation_arrays());
        }
        evaluation_arrays.extend_from_slice(extra_roots);
        evaluation_arrays.push(lanes);
        let validation_outcome = self
            .evaluate_arrays_resolving_paged_routes(&evaluation_arrays, performance_attribution)?;
        drop(evaluation_arrays);
        if validation_outcome == PagedRouteValidationOutcome::MissedExperts {
            return Ok(None);
        }
        match row_boundary_collector {
            Some(collector) => Ok(Some(collector.complete()?)),
            None => Ok(Some(Vec::new())),
        }
    }

    fn build_drafted_rows_graph_and_logits(
        &self,
        token_ids: &[u32],
        starting_position_tokens: u32,
        request_decoder_state: &mut RequestDecoderStateStack,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<
        (
            MlxArray,
            MlxArray,
            Option<AstroSsdPromptCacheBoundaryCheckpointCollector>,
        ),
        TextExecutionError,
    > {
        // A 1-row plain fallback needs no rewind boundary checkpoints because
        // `keep_drafted_rows_rewind` keeps all `1` forwarded rows.
        let mut row_boundary_collector = if token_ids.len() > 1 {
            Some(self.drafted_row_boundary_collector(token_ids.len())?)
        } else {
            None
        };
        set_qwen4_retain_drafted_inputs(request_decoder_state, token_ids.len() > 1);
        // The rows are reply tokens, whatever their number.
        self.paged_forward_missing_route_collector
            .set_serves_reply_rows(true);
        let target_forward_graph = self.build_target_forward_graph(
            token_ids,
            starting_position_tokens,
            request_decoder_state,
            row_boundary_collector.as_mut(),
            Qwen3_5MoEPagedExecutionMode::ProductionDefault,
            performance_attribution,
        );
        self.paged_forward_missing_route_collector
            .set_serves_reply_rows(false);
        set_qwen4_retain_drafted_inputs(request_decoder_state, false);
        let target_forward_output = target_forward_graph?;
        let lanes = target_forward_output
            .pre_final_normalization_hidden_states()
            .retain()?;
        let per_row_logits = self.drafted_row_logits(&lanes)?;
        Ok((lanes, per_row_logits, row_boundary_collector))
    }

    /// Leaves the request's state as if only the first `kept_row_count` rows
    /// of the verified block had been forwarded.
    pub fn keep_drafted_rows(
        &self,
        verification: DraftedRowsVerification,
        kept_row_count: usize,
        request_decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<(), TextExecutionError> {
        self.keep_drafted_rows_rewind(verification.rewind, kept_row_count, request_decoder_state)
    }

    /// Leaves the request's state as if only the first `kept_row_count` rows
    /// of a fused-pick verified block had been forwarded.
    pub fn keep_verified_rows_with_picks(
        &self,
        verification: VerifiedDraftedRowsWithPicks,
        kept_row_count: usize,
        request_decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<(), TextExecutionError> {
        self.keep_drafted_rows_rewind(verification.rewind, kept_row_count, request_decoder_state)
    }

    /// Verifies a drafted MTP chain sequentially under active structured
    /// generation or repetition-penalty constraints and rewinds state to the
    /// matched prefix.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen3_5_text::model) fn verify_and_rewind_constrained_mtp_rows(
        &self,
        verified_token_ids: &[u32],
        draft_token_ids: &[u32],
        anchor_token_id: u32,
        starting_position_tokens: u32,
        target_token_choice: TargetTokenChoice,
        logit_constraints: &crate::qwen3_5_core::draft_tree_decode::sequential_constrained_verification::SequentialLogitConstraints,
        request_decoder_state: &mut RequestDecoderStateStack,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(Vec<u32>, usize, MlxArray), TextExecutionError> {
        let verification = self.verify_drafted_rows(
            verified_token_ids,
            starting_position_tokens,
            request_decoder_state,
            performance_attribution,
        )?;
        let tree_rows = engine_core::speculative_decoding::tree_rows::TreeRows::from_linear_chain(
            anchor_token_id,
            draft_token_ids,
        );
        let mut constraints = logit_constraints.clone();
        let kept = constraints.verify_tree_rows_from_mlx_logits(
            &self.runtime,
            &tree_rows,
            starting_position_tokens as i32,
            &verification.per_row_logits,
            target_token_choice.to_verification_token_choice(),
            target_token_choice.keyed_seed,
        )?;
        let accepted_draft_count = kept.rows.len().saturating_sub(1);
        let mut reply_token_ids = Vec::with_capacity(accepted_draft_count + 1);
        reply_token_ids.extend_from_slice(&draft_token_ids[..accepted_draft_count]);
        reply_token_ids.push(kept.next_token_id);
        let kept_row_count = accepted_draft_count + 1;
        let kept_target_rows = self.slice_kept_lane_rows(&verification.lanes, kept_row_count)?;
        self.keep_drafted_rows(verification, kept_row_count, request_decoder_state)?;
        Ok((reply_token_ids, accepted_draft_count, kept_target_rows))
    }

    pub(in crate::qwen3_5_text::model) fn slice_kept_lane_rows(
        &self,
        lanes: &MlxArray,
        kept_row_count: usize,
    ) -> Result<MlxArray, TextExecutionError> {
        Ok(self.runtime.slice(
            lanes,
            &[0, 0, 0],
            &[1, kept_row_count as i32, lanes.shape()[2]],
            &[1, 1, 1],
        )?)
    }

    pub(in crate::qwen3_5_text::model) fn keep_drafted_rows_rewind(
        &self,
        rewind: DraftedRowsRewindState,
        kept_row_count: usize,
        request_decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<(), TextExecutionError> {
        let forwarded_row_count = rewind.token_ids.len();
        if kept_row_count == 0 || kept_row_count > forwarded_row_count {
            return Err(TextExecutionError::InvalidInput {
                description: "a drafted block keeps at least its first row and at most all of them",
            });
        }
        if kept_row_count == forwarded_row_count {
            clear_qwen4_retained_drafted_inputs(request_decoder_state);
            return Ok(());
        }
        let DraftedRowsRewindState {
            mut row_boundaries,
            family_state_before,
            token_ids,
            starting_position_tokens,
        } = rewind;
        let kept_token_offset = i32::try_from(starting_position_tokens as usize + kept_row_count)
            .map_err(|_| TextExecutionError::InvalidInput {
            description: "the kept rows end beyond the MLX integer range",
        })?;
        let kept_row_boundary =
            row_boundaries
                .get_mut(kept_row_count - 1)
                .ok_or(TextExecutionError::InvalidInput {
                    description: "the verified block captured no boundary for its kept rows",
                })?;
        request_decoder_state.rewind_to_kept_row_boundary(
            &mut kept_row_boundary.recurrent_snapshot_tensors,
            kept_token_offset,
        )?;
        if self.config.qwen4_exp_architecture().is_none() {
            return Ok(());
        }
        self.rewind_flash_next_state_to_kept_rows(
            family_state_before.as_deref(),
            &token_ids[..kept_row_count],
            forwarded_row_count,
            request_decoder_state,
        )
    }

    /// `[1, rows, vocabulary]` float32 logits after every row: through the
    /// lane mixer for Flash-Next, through the final norm and head otherwise.
    pub(crate) fn drafted_row_logits(
        &self,
        final_rows: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        match self.config.qwen4_exp_architecture() {
            Some(_) => self
                .flash_next()
                .lane_mixed_vocabulary_logits_for_every_row(final_rows),
            None => self.normalized_vocabulary_logits_for_every_row(final_rows),
        }
    }

    fn rewind_flash_next_state_to_kept_rows(
        &self,
        family_state_before: Option<&dyn FamilyDecoderState>,
        kept_token_ids: &[u32],
        forwarded_row_count: usize,
        request_decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<(), TextExecutionError> {
        let missing_state = TextExecutionError::InvalidInput {
            description: "a verified Flash-Next block has the Flash-Next state on both sides",
        };
        let (Some(architecture), Some(ngram_table)) = (
            self.config.qwen4_exp_architecture(),
            crate::qwen4_exp::accelerators::FlashNextModelAcceleratorsExt::ngram_table(&self.base),
        ) else {
            return Err(missing_state);
        };
        let Some(state_before) = family_state_before
            .and_then(|family_state| family_state.as_any().downcast_ref::<Qwen4ExpRequestState>())
        else {
            return Err(missing_state);
        };
        let kept_ngram_context = ngram_table
            .hash_tables()
            .next_context(&state_before.ngram_context, kept_token_ids);
        let Some(state_after) = request_decoder_state.family_state_mut::<Qwen4ExpRequestState>()
        else {
            return Err(missing_state);
        };
        state_after.rewind_to_kept_drafted_rows(
            &self.runtime,
            state_before,
            kept_ngram_context,
            KeptDraftedRows {
                forwarded_row_count: forwarded_row_count as i32,
                kept_row_count: kept_token_ids.len() as i32,
                tokens_per_indexer_block: architecture.indexer_compress_ratio as i32,
            },
        )
    }
}

fn set_qwen4_retain_drafted_inputs(
    request_decoder_state: &mut RequestDecoderStateStack,
    retain: bool,
) {
    if let Some(qwen4_state) = request_decoder_state.family_state_mut::<Qwen4ExpRequestState>() {
        qwen4_state.retain_drafted_inputs_for_rewind = retain;
    }
}

fn clear_qwen4_retained_drafted_inputs(request_decoder_state: &mut RequestDecoderStateStack) {
    if let Some(qwen4_state) = request_decoder_state.family_state_mut::<Qwen4ExpRequestState>() {
        qwen4_state.last_drafted_convolution_input = None;
        for indexer in qwen4_state.indexer_by_layer.iter_mut().flatten() {
            indexer.last_drafted_tail_window = None;
        }
    }
}
