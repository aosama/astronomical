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
use text_generation::ThinkingBudgetState;
use text_generation::execution_error::TextExecutionError;

use super::draft_round_target::{EvaluatedTargetTokenChoices, GpuRepetitionPenalty};
use super::speculation_session_admission::VerificationTokenChoice;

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

/// Applies HF/MLX repetition penalty in float32, matching
/// `gpu_token_sampling::apply_repetition_penalty` bit-for-bit.
pub fn apply_host_repetition_penalty(
    row_logits: &mut [f32],
    penalized_token_ids: &[u32],
    repetition_penalty_thousandths: u16,
) -> Result<(), TextExecutionError> {
    if repetition_penalty_thousandths == 1_000 || penalized_token_ids.is_empty() {
        return Ok(());
    }
    if !(1_000..=2_000).contains(&repetition_penalty_thousandths) {
        return Err(TextExecutionError::InvalidInput {
            description: "repetition penalty lies outside the validated [1.0, 2.0] range",
        });
    }
    let penalty = f32::from(repetition_penalty_thousandths) / 1_000.0;
    let inverse_penalty = 1.0f32 / penalty;
    for &token_id in penalized_token_ids {
        if let Some(logit) = row_logits.get_mut(token_id as usize) {
            let scale = if *logit > 0.0 {
                inverse_penalty
            } else {
                penalty
            };
            *logit *= scale;
        }
    }
    Ok(())
}

/// Adds structured-generation logit biases (`0.0` for legal tokens, `-inf` for
/// illegal tokens), matching `gpu_token_sampling::add_token_logit_bias`. Any
/// trailing padded logits beyond `logit_biases.len()` are masked to `-inf`.
pub fn apply_host_logit_bias(row_logits: &mut [f32], logit_biases: &[f32]) {
    let shared_len = row_logits.len().min(logit_biases.len());
    for token_index in 0..shared_len {
        row_logits[token_index] += logit_biases[token_index];
    }
    for trailing_logit in &mut row_logits[shared_len..] {
        *trailing_logit = f32::NEG_INFINITY;
    }
}

/// Picks one token from a single transformed float32 logit row using the exact
/// same law as `build_target_token_choice_arrays` + `keyed_sample`.
pub fn pick_host_token_from_logits(
    row_logits: &[f32],
    choice: VerificationTokenChoice,
    keyed_seed: u64,
    next_token_position: u64,
) -> Result<u32, TextExecutionError> {
    if row_logits.is_empty() {
        return Err(TextExecutionError::InvalidInput {
            description: "cannot sample from an empty logit row",
        });
    }
    match choice {
        VerificationTokenChoice::HighestLogit => Ok(argmax_token_id(row_logits)),
        VerificationTokenChoice::TopKTopP {
            temperature_thousandths,
            top_k,
            top_p_thousandths,
        } => sample_host_top_k_top_p(
            row_logits,
            temperature_thousandths,
            top_k,
            top_p_thousandths,
            keyed_seed,
            next_token_position,
        ),
    }
}

fn argmax_token_id(row_logits: &[f32]) -> u32 {
    let mut best_token_id = 0u32;
    let mut best_logit = f32::NEG_INFINITY;
    for (token_index, &logit) in row_logits.iter().enumerate() {
        if logit > best_logit {
            best_logit = logit;
            best_token_id = token_index as u32;
        }
    }
    best_token_id
}

fn sample_host_top_k_top_p(
    row_logits: &[f32],
    temperature_thousandths: u16,
    top_k: u16,
    top_p_thousandths: u16,
    keyed_seed: u64,
    next_token_position: u64,
) -> Result<u32, TextExecutionError> {
    if temperature_thousandths == 0 || top_k == 0 || top_p_thousandths > 1_000 {
        return Err(TextExecutionError::InvalidInput {
            description: "top-k top-p sampling requires positive temperature/top-k and top-p <= 1.0",
        });
    }
    let kept_count = usize::from(top_k).min(row_logits.len());
    let (max_logit, sum_exp) = full_vocabulary_softmax_normalizer(row_logits);
    if !max_logit.is_finite() || sum_exp <= 0.0 {
        return Ok(argmax_token_id(row_logits));
    }
    let mut top_candidates = select_top_k_candidates(row_logits, kept_count);
    top_candidates.sort_by(descending_logit_then_token_id);
    apply_host_top_p_truncation(&mut top_candidates, max_logit, sum_exp, top_p_thousandths);
    let (token_ids, probabilities) = tempered_probabilities(
        &top_candidates,
        f32::from(temperature_thousandths) / 1_000.0,
    );
    let distribution = TargetDistribution {
        token_ids: &token_ids,
        probabilities: &probabilities,
    };
    keyed_sample(keyed_seed, next_token_position, &distribution).ok_or(
        TextExecutionError::InvalidInput {
            description: "constrained host sampling distribution kept no token",
        },
    )
}

fn full_vocabulary_softmax_normalizer(row_logits: &[f32]) -> (f32, f64) {
    let mut max_logit = f32::NEG_INFINITY;
    for &logit in row_logits {
        if logit > max_logit {
            max_logit = logit;
        }
    }
    if !max_logit.is_finite() {
        return (max_logit, 0.0);
    }
    let mut sum_exp = 0.0f64;
    for &logit in row_logits {
        if logit.is_finite() {
            sum_exp += f64::from(logit - max_logit).exp();
        }
    }
    (max_logit, sum_exp)
}

fn select_top_k_candidates(row_logits: &[f32], kept_count: usize) -> Vec<(f32, u32)> {
    let mut top_candidates: Vec<(f32, u32)> = Vec::with_capacity(kept_count);
    for (token_index, &raw_logit) in row_logits.iter().enumerate() {
        let sanitized_logit = if raw_logit.is_nan() {
            f32::NEG_INFINITY
        } else {
            raw_logit
        };
        let candidate = (sanitized_logit, token_index as u32);
        if top_candidates.len() < kept_count {
            top_candidates.push(candidate);
            if top_candidates.len() == kept_count {
                top_candidates.sort_by(descending_logit_then_token_id);
            }
            continue;
        }
        let worst = top_candidates[kept_count - 1];
        if candidate.0 > worst.0 {
            let insert_pos = top_candidates
                .binary_search_by(|existing| descending_logit_then_token_id(existing, &candidate))
                .unwrap_or_else(|index| index);
            if insert_pos < kept_count {
                top_candidates.pop();
                top_candidates.insert(insert_pos, candidate);
            }
        }
    }
    top_candidates
}

fn descending_logit_then_token_id(left: &(f32, u32), right: &(f32, u32)) -> std::cmp::Ordering {
    right
        .0
        .total_cmp(&left.0)
        .then_with(|| left.1.cmp(&right.1))
}

fn apply_host_top_p_truncation(
    sorted_candidates: &mut Vec<(f32, u32)>,
    max_logit: f32,
    sum_exp: f64,
    top_p_thousandths: u16,
) {
    if top_p_thousandths == 0 || top_p_thousandths >= 1_000 || sorted_candidates.is_empty() {
        return;
    }
    let top_p = f64::from(top_p_thousandths) / 1_000.0;
    let mut exclusive_cumulative_mass = 0.0f64;
    let mut kept_len = 0usize;
    for &(logit, _) in sorted_candidates.iter() {
        if kept_len > 0 && exclusive_cumulative_mass >= top_p {
            break;
        }
        kept_len += 1;
        if logit.is_finite() {
            exclusive_cumulative_mass += f64::from(logit - max_logit).exp() / sum_exp;
        }
    }
    sorted_candidates.truncate(kept_len.max(1));
}

fn tempered_probabilities(candidates: &[(f32, u32)], temperature: f32) -> (Vec<u32>, Vec<f32>) {
    let inv_temperature = temperature.recip();
    let max_scaled = candidates
        .iter()
        .map(|&(logit, _)| logit * inv_temperature)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut token_ids = Vec::with_capacity(candidates.len());
    let mut weights = Vec::with_capacity(candidates.len());
    let mut weight_sum = 0.0f64;
    for &(logit, token_id) in candidates {
        let weight = if logit.is_finite() {
            f64::from(logit * inv_temperature - max_scaled).exp()
        } else {
            0.0
        };
        token_ids.push(token_id);
        weights.push(weight);
        weight_sum += weight;
    }
    let probabilities = if weight_sum > 0.0 {
        weights
            .into_iter()
            .map(|weight| (weight / weight_sum) as f32)
            .collect()
    } else {
        let mut fallback = vec![0.0f32; candidates.len()];
        if let Some(first) = fallback.first_mut() {
            *first = 1.0;
        }
        fallback
    };
    (token_ids, probabilities)
}
