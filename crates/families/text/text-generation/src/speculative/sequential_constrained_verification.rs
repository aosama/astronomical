//! Sequential prefix masking and repetition-penalty verification for
//! speculative decoding rounds (#3173).
//!
//! When a request uses structured generation (`StructuredTokenConstraint`) or a
//! non-neutral repetition penalty (`repetition_penalty_thousandths != 1_000`),
//! each position's legal mask and seen-token set depend on every token
//! accepted earlier in the same round. Walking ONLY the matched chain starting
//! from row 0 (the anchor) and stopping at the first mismatch preserves 100%
//! exact parity with plain one-token decode while avoiding grammar-mask work on
//! rejected branches or trailing rows.

use engine_core::speculative_decoding::keyed_sampling::keyed_sample;
use engine_core::speculative_decoding::tree_rows::{KeptChain, TreeRows};
use engine_core::speculative_decoding::verification_decision::TargetDistribution;
use engine_core::structured_generation::StructuredTokenConstraint;
use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;

use super::draft_round_target::{EvaluatedTargetTokenChoices, GpuRepetitionPenalty};
pub use super::host_logit_sampling::{
    apply_host_logit_bias, apply_host_repetition_penalty, pick_host_token_from_logits,
};
use super::speculation_session_admission::VerificationTokenChoice;
use crate::ThinkingBudgetState;
use crate::execution_error::TextExecutionError;

/// Aligns node confidences along the actually verified path (`kept.rows[1..]`
/// accepted, followed by the highest-confidence rejected child of the last kept
/// row, if any) so Beta calibration on branching trees credits/penalizes the
/// exact nodes that matched or missed.
pub fn matched_path_step_confidences(
    tree_rows: &TreeRows,
    kept: &KeptChain,
    all_node_confidences: &[f32],
) -> Vec<f32> {
    if all_node_confidences.is_empty() {
        return Vec::new();
    }
    let mut aligned = Vec::with_capacity(kept.rows.len());
    for &accepted_row in kept.rows.iter().skip(1) {
        if let Some(&confidence) = accepted_row
            .checked_sub(1)
            .and_then(|node_index| all_node_confidences.get(node_index))
        {
            aligned.push(confidence);
        }
    }
    if let Some(&last_kept_row) = kept.rows.last() {
        let mut best_rejected_confidence: Option<f32> = None;
        for (candidate_row, parent_row) in tree_rows
            .parent_rows
            .iter()
            .enumerate()
            .take(tree_rows.row_count())
            .skip(last_kept_row + 1)
        {
            if *parent_row == Some(last_kept_row)
                && let Some(&confidence) = all_node_confidences.get(candidate_row - 1)
                && best_rejected_confidence.is_none_or(|best| confidence > best)
            {
                best_rejected_confidence = Some(confidence);
            }
        }
        if let Some(rejected_confidence) = best_rejected_confidence {
            aligned.push(rejected_confidence);
        }
    }
    aligned
}

/// Decides whether a draft-tree round must retain full raw logits on the host
/// or can route its repetition penalty directly to the GPU sampling kernel
/// (`#3645`).
#[must_use]
pub(super) fn resolve_verification_penalty_routing<'constraints>(
    logit_constraints: Option<&'constraints SequentialLogitConstraints>,
    tree_row_count: usize,
    target_token_choice: VerificationTokenChoice,
) -> (bool, Option<GpuRepetitionPenalty<'constraints>>) {
    let retain_raw_logits = logit_constraints.is_some_and(|constraints| {
        constraints.requires_host_raw_logits(tree_row_count, target_token_choice)
    });
    let gpu_penalty = (!retain_raw_logits)
        .then_some(logit_constraints)
        .flatten()
        .filter(|constraints| constraints.repetition_penalty_thousandths != 1_000)
        .map(|constraints| GpuRepetitionPenalty {
            repetition_penalty_thousandths: constraints.repetition_penalty_thousandths,
            penalized_token_ids: &constraints.penalized_token_ids,
        });
    (retain_raw_logits, gpu_penalty)
}

/// Resolves the kept chain from already-evaluated verification outputs, using
/// sequential logit masking/penalization when `RawLogits` was retained and the
/// zero-sync fast path otherwise.
#[allow(clippy::too_many_arguments)]
pub fn resolve_verified_kept_chain(
    runtime: &MlxRuntime,
    tree_rows: &TreeRows,
    anchor_position: i32,
    target_token_choices: &EvaluatedTargetTokenChoices,
    target_token_choice: VerificationTokenChoice,
    logit_constraints: Option<&SequentialLogitConstraints>,
    keyed_seed: u64,
) -> Result<KeptChain, TextExecutionError> {
    if let EvaluatedTargetTokenChoices::RawLogits { per_row_logits } = target_token_choices {
        let mut constraints =
            logit_constraints
                .cloned()
                .ok_or(TextExecutionError::InvalidInput {
                    description: "raw logits were retained without active sequential constraints",
                })?;
        return constraints.verify_tree_rows_from_mlx_logits(
            runtime,
            tree_rows,
            anchor_position,
            per_row_logits,
            target_token_choice,
            keyed_seed,
        );
    }
    let row_positions = tree_rows.positions(anchor_position);
    let picks = target_picks_from_evaluated(target_token_choices, &row_positions, keyed_seed)?;
    Ok(tree_rows.kept_chain(&picks))
}

fn target_picks_from_evaluated(
    target_token_choices: &EvaluatedTargetTokenChoices,
    row_positions: &[i32],
    keyed_seed: u64,
) -> Result<Vec<u32>, TextExecutionError> {
    let (distribution_token_ids, distribution_probabilities) = match target_token_choices {
        EvaluatedTargetTokenChoices::HighestLogit { argmax_token_ids } => {
            return Ok(argmax_token_ids.to_vec_u32()?);
        }
        EvaluatedTargetTokenChoices::PickedTokens { picked_token_ids } => {
            return Ok(picked_token_ids.to_vec_u32()?);
        }
        EvaluatedTargetTokenChoices::TopKTopP {
            distribution_token_ids,
            distribution_probabilities,
        } => (distribution_token_ids, distribution_probabilities),
        EvaluatedTargetTokenChoices::RawLogits { .. } => {
            return Err(TextExecutionError::InvalidInput {
                description: "raw logits must be resolved sequentially with constraints",
            });
        }
    };
    let kept_ids = distribution_token_ids.to_vec_u32()?;
    let kept_probabilities = distribution_probabilities.to_vec_f32()?;
    let kept_per_row = kept_ids.len() / row_positions.len();
    let mut picks = Vec::with_capacity(row_positions.len());
    for (row_index, row_position) in row_positions.iter().enumerate() {
        let row_range = row_index * kept_per_row..(row_index + 1) * kept_per_row;
        let distribution = TargetDistribution {
            token_ids: &kept_ids[row_range.clone()],
            probabilities: &kept_probabilities[row_range],
        };
        let pick = keyed_sample(keyed_seed, *row_position as u64 + 1, &distribution).ok_or(
            TextExecutionError::InvalidInput {
                description: "a verified row's sampling distribution kept no token",
            },
        )?;
        picks.push(pick);
    }
    Ok(picks)
}

/// Request-scoped mutable logit constraint state cloned at the start of one
/// constrained speculative round and advanced strictly along matched rows.
#[derive(Clone, Debug)]
pub struct SequentialLogitConstraints {
    pub repetition_penalty_thousandths: u16,
    pub penalized_token_ids: Vec<u32>,
    pub structured_generation: Option<StructuredTokenConstraint>,
    pub thinking_budget_state: ThinkingBudgetState,
}

impl SequentialLogitConstraints {
    /// True when either a non-neutral repetition penalty or a structured
    /// generation constraint is active.
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.repetition_penalty_thousandths != 1_000 || self.structured_generation.is_some()
    }

    /// True when this round must retain full `[1, rows, V]` raw logits for
    /// host sequential verification (`#3645`): active structured grammar masks,
    /// `tree_row_count > 32`, or `top_k == 0` / `top_k > 64` with repetition
    /// penalty. Pure repetition penalties within `rows <= 32` and `1 <= top_k <= 64`
    /// run on GPU.
    #[must_use]
    pub const fn requires_host_raw_logits(
        &self,
        tree_row_count: usize,
        choice: VerificationTokenChoice,
    ) -> bool {
        if self.structured_generation.is_some() {
            return true;
        }
        if self.repetition_penalty_thousandths == 1_000 {
            return false;
        }
        if tree_row_count > model_primitives::gpu_token_sampling::MAXIMUM_GPU_PENALIZED_TREE_ROWS {
            return true;
        }
        matches!(
            choice,
            VerificationTokenChoice::TopKTopP { top_k, .. }
                if top_k == 0
                    || (top_k as i32) > model_primitives::gpu_token_sampling::MAXIMUM_TOP_K
        )
    }

    /// Advances penalty history, thinking budget, and structured grammar state
    /// for one row token along the matched prefix.
    fn observe_row_token(&mut self, token_id: u32) -> Result<(), TextExecutionError> {
        if self.repetition_penalty_thousandths != 1_000
            && let Err(insertion_index) = self.penalized_token_ids.binary_search(&token_id)
        {
            self.penalized_token_ids.insert(insertion_index, token_id);
        }
        let was_already_visible = !self.thinking_budget_state.is_inside_thinking();
        let is_reasoning_token = self
            .thinking_budget_state
            .observe_committed_token(token_id)
            .map_err(|_| TextExecutionError::InvalidInput {
                description: "invalid thinking-budget transition during speculative verification",
            })?;
        if was_already_visible
            && !is_reasoning_token
            && let Some(structured_generation) = self.structured_generation.as_mut()
        {
            structured_generation.accept_visible_token(token_id);
        }
        Ok(())
    }

    /// Transforms one row's raw float32 logits in place (repetition penalty
    /// first, then structured mask when outside thinking) and picks the next
    /// token under `choice`.
    fn pick_constrained_next_token(
        &mut self,
        row_logits: &mut [f32],
        choice: VerificationTokenChoice,
        keyed_seed: u64,
        next_token_position: u64,
    ) -> Result<u32, TextExecutionError> {
        apply_host_repetition_penalty(
            row_logits,
            &self.penalized_token_ids,
            self.repetition_penalty_thousandths,
        )?;
        let outside_thinking = !self.thinking_budget_state.is_inside_thinking()
            && !self.thinking_budget_state.is_forcing_transition();
        if outside_thinking && let Some(structured_generation) = self.structured_generation.as_mut()
        {
            let logit_biases = structured_generation.logit_bias_values();
            apply_host_logit_bias(row_logits, &logit_biases);
        }
        pick_host_token_from_logits(row_logits, choice, keyed_seed, next_token_position)
    }

    /// Verifies `tree_rows` sequentially against already-evaluated `[1, rows, vocab]`
    /// GPU logits, slicing and reading back ONLY rows on the matched chain.
    pub fn verify_tree_rows_from_mlx_logits(
        &mut self,
        runtime: &MlxRuntime,
        tree_rows: &TreeRows,
        anchor_position: i32,
        per_row_logits: &MlxArray,
        choice: VerificationTokenChoice,
        keyed_seed: u64,
    ) -> Result<KeptChain, TextExecutionError> {
        let shape = per_row_logits.shape();
        if shape.len() != 3 || shape[0] != 1 || shape[1] < tree_rows.row_count() as i32 {
            return Err(TextExecutionError::InvalidInput {
                description: "constrained verification requires [1, rows, vocabulary] logits",
            });
        }
        let vocabulary_size = shape[2];
        self.verify_tree_rows_with_loader(tree_rows, anchor_position, choice, keyed_seed, |row| {
            let row_i32 = row as i32;
            let row_slice = runtime.slice(
                per_row_logits,
                &[0, row_i32, 0],
                &[1, row_i32 + 1, vocabulary_size],
                &[1, 1, 1],
            )?;
            Ok(row_slice.to_vec_f32()?)
        })
    }

    /// Pure-host sequential verification over pre-extracted per-row logits,
    /// used by unit tests to prove bit-exact parity without a GPU.
    pub fn verify_tree_rows_from_host_logits(
        &mut self,
        tree_rows: &TreeRows,
        anchor_position: i32,
        per_row_logits: &[Vec<f32>],
        choice: VerificationTokenChoice,
        keyed_seed: u64,
    ) -> Result<KeptChain, TextExecutionError> {
        self.verify_tree_rows_with_loader(tree_rows, anchor_position, choice, keyed_seed, |row| {
            per_row_logits
                .get(row)
                .cloned()
                .ok_or(TextExecutionError::InvalidInput {
                    description: "missing host logit row during constrained verification",
                })
        })
    }

    fn verify_tree_rows_with_loader(
        &mut self,
        tree_rows: &TreeRows,
        anchor_position: i32,
        choice: VerificationTokenChoice,
        keyed_seed: u64,
        mut load_row_logits: impl FnMut(usize) -> Result<Vec<f32>, TextExecutionError>,
    ) -> Result<KeptChain, TextExecutionError> {
        if tree_rows.row_count() == 0 {
            return Err(TextExecutionError::InvalidInput {
                description: "constrained verification requires at least the anchor row",
            });
        }
        let row_positions = tree_rows.positions(anchor_position);
        let mut kept_rows = Vec::with_capacity(tree_rows.row_count());
        let mut current_row = 0usize;
        kept_rows.push(current_row);
        loop {
            self.observe_row_token(tree_rows.token_ids[current_row])?;
            let mut row_logits = load_row_logits(current_row)?;
            let next_token_position = row_positions[current_row] as u64 + 1;
            let next_token_id = self.pick_constrained_next_token(
                &mut row_logits,
                choice,
                keyed_seed,
                next_token_position,
            )?;
            if self.thinking_budget_state.is_forcing_transition() {
                return Ok(KeptChain {
                    rows: kept_rows,
                    next_token_id,
                });
            }
            let Some(matching_child_row) =
                find_matching_child_row(tree_rows, current_row, next_token_id)
            else {
                return Ok(KeptChain {
                    rows: kept_rows,
                    next_token_id,
                });
            };
            kept_rows.push(matching_child_row);
            current_row = matching_child_row;
        }
    }
}

fn find_matching_child_row(
    tree_rows: &TreeRows,
    parent_row: usize,
    picked_token_id: u32,
) -> Option<usize> {
    ((parent_row + 1)..tree_rows.row_count()).find(|&candidate_row| {
        tree_rows.parent_rows[candidate_row] == Some(parent_row)
            && tree_rows.token_ids[candidate_row] == picked_token_id
    })
}
