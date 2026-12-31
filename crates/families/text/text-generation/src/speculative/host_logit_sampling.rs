//! Pure-host logit penalization, grammar bias application, and top-k/top-p
//! keyed sampling helpers matching the GPU verification kernels bit-for-bit.

use engine_core::speculative_decoding::keyed_sampling::keyed_sample;
use engine_core::speculative_decoding::verification_decision::TargetDistribution;

use super::speculation_session_admission::VerificationTokenChoice;
use crate::execution_error::TextExecutionError;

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
