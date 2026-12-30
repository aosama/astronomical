//! Family-neutral GPU token sampling.
//!
//! One MLX graph — softmax, optional top-k, optional nucleus, temperature, and
//! `categorical` — is shared so a family cannot resolve a sampling policy and then
//! silently argmax. The ops match the already-proven Qwen3.5 pipeline rather than a
//! host-side sampler.

use runtime_integration::MlxRuntime;

use mlx_bridge::MlxArray;

mod keyed_top_k_sample;
mod sampling_distribution;
mod token_sampling_error;
mod top_p_mask;
mod vocabulary_top_k;
#[cfg(test)]
#[path = "gpu_token_sampling/vocabulary_top_k_tests.rs"]
mod vocabulary_top_k_tests;
pub use keyed_top_k_sample::{
    AncestorRepetitionPenalty, KeyedTopKSampleRequest, MAXIMUM_GPU_PENALIZED_TREE_ROWS,
    build_seen_token_bitset, compute_row_ancestor_masks, vocabulary_top_k_keyed_sample,
};
pub use sampling_distribution::sampling_distribution_rows;
pub use token_sampling_error::TokenSamplingError;
pub use top_p_mask::apply_top_p_mask;
pub use vocabulary_top_k::{
    MAXIMUM_TOP_K, VocabularyTopKWithLogsumexp, merge_shortlist_chunks_top_k,
    shortlist_logits_top_k_with_dynamic_merge, vocabulary_top_k, vocabulary_top_k_with_values,
    vocabulary_top_k_with_values_and_logsumexp,
};

/// Builds one lazy sampled token using a fully GPU-resident top-k + top-p pipeline.
///
/// `logits` must have shape `[1, 1, vocabulary]`. `top_k = None` means no k-truncation:
/// with `top_p >= 1.0` this is temperature scaling plus `categorical` over the
/// full row (temperature 1.0, top_p 1.0, omitted top_k).
pub fn build_sampled_token(
    runtime: &MlxRuntime,
    logits: &MlxArray,
    temperature_thousandths: u16,
    top_p_thousandths: u16,
    top_k: Option<u16>,
    random_state: &mut MlxArray,
) -> Result<MlxArray, TokenSamplingError> {
    let vocabulary_size =
        validate_sampled_logits(logits, temperature_thousandths, top_p_thousandths)?;
    sampled_tokens_for_logits(
        runtime,
        logits,
        vocabulary_size,
        temperature_thousandths,
        top_p_thousandths,
        top_k,
        random_state,
    )
}

/// Builds one lazy sampled token per logit row using the same GPU top-k +
/// top-p pipeline as the single-row sampler.
///
/// `logits` must have shape `[1, row_count, vocabulary]`; the result has shape
/// `[1, row_count]` with one independent categorical draw per row. Speculative
/// verification samples every block position in one graph through this entry,
/// so a tempered verification round costs one random-key split instead of one
/// per position.
pub fn build_sampled_token_rows(
    runtime: &MlxRuntime,
    logits: &MlxArray,
    temperature_thousandths: u16,
    top_p_thousandths: u16,
    top_k: u16,
    random_state: &mut MlxArray,
) -> Result<MlxArray, TokenSamplingError> {
    let row_count = logits
        .shape()
        .get(1)
        .copied()
        .ok_or_else(|| sampling_failure("sampled rows require a rank-3 logits tensor"))?;
    if row_count < 1 {
        return Err(sampling_failure(
            "sampled rows must contain at least one logit row",
        ));
    }
    let vocabulary_size =
        validate_sampled_logits(logits, temperature_thousandths, top_p_thousandths)?;
    sampled_tokens_for_logits(
        runtime,
        logits,
        vocabulary_size,
        temperature_thousandths,
        top_p_thousandths,
        Some(top_k),
        random_state,
    )
}

/// Test-visible rows sampler entry so GPU contract tests can prove the
/// per-row tempered marginals without production visibility.
pub fn build_sampled_token_rows_for_tests(
    runtime: &MlxRuntime,
    logits: &MlxArray,
    temperature_thousandths: u16,
    top_p_thousandths: u16,
    top_k: u16,
    random_state: &mut MlxArray,
) -> Result<MlxArray, TokenSamplingError> {
    build_sampled_token_rows(
        runtime,
        logits,
        temperature_thousandths,
        top_p_thousandths,
        top_k,
        random_state,
    )
}

/// The shared sampling core: constrain (top-k and top-p, either optional),
/// temperature-scale, and draw one categorical sample per row.
fn sampled_tokens_for_logits(
    runtime: &MlxRuntime,
    logits: &MlxArray,
    vocabulary_size: i32,
    temperature_thousandths: u16,
    top_p_thousandths: u16,
    top_k: Option<u16>,
    random_state: &mut MlxArray,
) -> Result<MlxArray, TokenSamplingError> {
    let constrained_logits = match top_k {
        Some(top_k) => Some(masked_logits_after_top_k_and_top_p(
            runtime,
            logits,
            vocabulary_size,
            top_k,
            top_p_thousandths,
        )?),
        None if top_p_thousandths > 0 && top_p_thousandths < 1_000 => Some(apply_top_p_mask(
            runtime,
            &softmax_last_axis(runtime, logits)?,
            logits,
            top_p_thousandths,
        )?),
        None => None,
    };
    sample_categorical_after_temperature(
        runtime,
        constrained_logits.as_ref().unwrap_or(logits),
        temperature_thousandths,
        random_state,
    )
}

fn validate_sampled_logits(
    logits: &MlxArray,
    temperature_thousandths: u16,
    top_p_thousandths: u16,
) -> Result<i32, TokenSamplingError> {
    let logit_shape = logits.shape();
    if logit_shape.len() != 3 || logit_shape[0] != 1 || logit_shape[1] < 1 || logit_shape[2] <= 0 {
        return Err(sampling_failure(
            "sampled logits must have shape [1, rows, vocabulary] with at least one row and a positive vocabulary",
        ));
    }
    if temperature_thousandths == 0 {
        return Err(sampling_failure("sampled temperature must be positive"));
    }
    if top_p_thousandths > 1_000 {
        return Err(sampling_failure("sampled top-p must not exceed 1.0"));
    }
    Ok(logit_shape[2])
}

pub fn masked_logits_after_top_k_and_top_p(
    runtime: &MlxRuntime,
    logits: &MlxArray,
    vocabulary_size: i32,
    top_k: u16,
    top_p_thousandths: u16,
) -> Result<MlxArray, TokenSamplingError> {
    masked_logits_rows_after_top_k_and_top_p(
        runtime,
        logits,
        vocabulary_size,
        top_k,
        top_p_thousandths,
    )
}

fn masked_logits_rows_after_top_k_and_top_p(
    runtime: &MlxRuntime,
    logits: &MlxArray,
    vocabulary_size: i32,
    top_k: u16,
    top_p_thousandths: u16,
) -> Result<MlxArray, TokenSamplingError> {
    if top_k == 0 {
        return Err(sampling_failure("sampled top-k must be positive"));
    }
    let row_count = logits
        .shape()
        .get(1)
        .copied()
        .ok_or_else(|| sampling_failure("masked logits rows require a rank-3 logits tensor"))?;
    let top_k_i32 = i32::from(top_k).min(vocabulary_size);
    let probabilities = softmax_last_axis(runtime, logits)?;
    let negative_logits = runtime.negative(logits).map_err(sampling_runtime_error)?;
    let partitioned_indices = runtime
        .argpartition_axis(&negative_logits, top_k_i32 - 1, -1)
        .map_err(sampling_runtime_error)?;
    let selected_indices = runtime
        .slice(
            &partitioned_indices,
            &[0, 0, 0],
            &[1, row_count, top_k_i32],
            &[1, 1, 1],
        )
        .map_err(sampling_runtime_error)?;
    let selected_logits = runtime
        .take_along_axis(logits, &selected_indices, -1)
        .map_err(sampling_runtime_error)?;
    let selected_probabilities = runtime
        .take_along_axis(&probabilities, &selected_indices, -1)
        .map_err(sampling_runtime_error)?;
    let masked_selected_logits = apply_top_p_mask(
        runtime,
        &selected_probabilities,
        &selected_logits,
        top_p_thousandths,
    )?;
    let negative_infinity = runtime
        .array_from_f32(&[f32::NEG_INFINITY], &[])
        .map_err(sampling_runtime_error)?;
    let full_masked_logits = runtime
        .broadcast_to(&negative_infinity, &[1, row_count, vocabulary_size])
        .map_err(sampling_runtime_error)?;
    runtime
        .put_along_axis(
            &full_masked_logits,
            &selected_indices,
            &masked_selected_logits,
            -1,
        )
        .map_err(sampling_runtime_error)
}

/// Draws one Bernoulli acceptance coin per proposed token from its `min(1, p/q)`
/// acceptance probability using one random-key split.
///
/// `acceptance_probabilities` must have shape `[1, 1, draft_count]` with values in
/// `[0, 1]`. The returned `[1, draft_count]` array holds one per position, where
/// one means the drafted token is accepted. This preserves the sampling
/// distribution of the target because the acceptance coin is drawn from exactly
/// `min(1, p/q)` per position.
pub fn sample_acceptance_coins(
    runtime: &MlxRuntime,
    acceptance_probabilities: &MlxArray,
    random_state: &mut MlxArray,
    draft_count: usize,
) -> Result<MlxArray, TokenSamplingError> {
    let coin_shape = acceptance_probabilities.shape();
    if coin_shape
        != [
            1,
            1,
            i32::try_from(draft_count)
                .map_err(|_| sampling_failure("the draft count exceeds the MLX shape range"))?,
        ]
    {
        return Err(sampling_failure(
            "acceptance probabilities must have shape [1, 1, draft_count]",
        ));
    }
    let accept_column = reshape_to_coin_column(runtime, acceptance_probabilities, draft_count)?;
    let reject_column = {
        let one = runtime
            .array_from_f32(&[1.0], &[])
            .map_err(sampling_runtime_error)?;
        runtime
            .subtract(&one, &accept_column)
            .map_err(sampling_runtime_error)?
    };
    // MLX `categorical` samples with weights ∝ exp(logits), so the coin cases
    // must enter as true log-probabilities. With r in [0, 1], `ln(r)` equals
    // `log1p(r - 1)`: probability zero maps to -inf (never accepts) and one to
    // zero (always accepts).
    let one = runtime
        .array_from_f32(&[1.0], &[])
        .map_err(sampling_runtime_error)?;
    let accept_minus_one = runtime
        .subtract(&accept_column, &one)
        .map_err(sampling_runtime_error)?;
    let accept_case_logits = runtime
        .log1p(&accept_minus_one)
        .map_err(sampling_runtime_error)?;
    let reject_minus_one = runtime
        .subtract(&reject_column, &one)
        .map_err(sampling_runtime_error)?;
    let reject_case_logits = runtime
        .log1p(&reject_minus_one)
        .map_err(sampling_runtime_error)?;
    // Column order mirrors the coin contract: sampled index 0 means the
    // rejection case, index 1 means the drafted token is accepted.
    let coin_logits = runtime
        .concatenate_axis(&[&reject_case_logits, &accept_case_logits], -1)
        .map_err(sampling_runtime_error)?;
    let (next_random_state, coin_key) = runtime
        .split_random_key(random_state)
        .map_err(sampling_runtime_error)?;
    let coins = runtime
        .categorical_sample_with_key(&coin_logits, -1, &coin_key)
        .map_err(sampling_runtime_error)?;
    *random_state = next_random_state;
    Ok(coins)
}

fn reshape_to_coin_column(
    runtime: &MlxRuntime,
    acceptance_probabilities: &MlxArray,
    draft_count: usize,
) -> Result<MlxArray, TokenSamplingError> {
    let draft_count_i32 = i32::try_from(draft_count)
        .map_err(|_| sampling_failure("the draft count exceeds the MLX shape range"))?;
    runtime
        .reshape(acceptance_probabilities, &[1, draft_count_i32, 1])
        .map_err(sampling_runtime_error)
}

/// Samples one token index from relative probabilities over one vocabulary row.
///
/// This is the residual correction on rejected speculative acceptance: the
/// emitted token is drawn from mass proportional to `max(0, p − q)`, which
/// preserves the target distribution exactly. Zero entries cannot be emitted;
/// the caller must guarantee the residual row has positive mass.
pub fn sample_from_relative_probabilities(
    runtime: &MlxRuntime,
    relative_probabilities: &MlxArray,
    random_state: &mut MlxArray,
) -> Result<MlxArray, TokenSamplingError> {
    let probabilities_shape = relative_probabilities.shape();
    if probabilities_shape.len() != 3 || probabilities_shape[0] != 1 || probabilities_shape[1] != 1
    {
        return Err(sampling_failure(
            "residual probabilities must have shape [1, 1, vocabulary]",
        ));
    }
    let zero = runtime
        .array_from_f32(&[0.0], &[])
        .map_err(sampling_runtime_error)?;
    let positive_mask = runtime
        .greater(relative_probabilities, &zero)
        .map_err(sampling_runtime_error)?;
    // Weight ∝ exp(logits), so the residual rows must enter as true log
    // probabilities: with a single-token probability r in (0, 1], `ln(r)`
    // equals `log1p(r - 1)`, and zero mass maps to -inf so it can never emit.
    let one = runtime
        .array_from_f32(&[1.0], &[])
        .map_err(sampling_runtime_error)?;
    let relative_minus_one = runtime
        .subtract(relative_probabilities, &one)
        .map_err(sampling_runtime_error)?;
    let relative_log_probabilities = runtime
        .log1p(&relative_minus_one)
        .map_err(sampling_runtime_error)?;
    let negative_infinity_broadcast = runtime
        .broadcast_to(
            &runtime
                .array_from_f32(&[f32::NEG_INFINITY], &[])
                .map_err(sampling_runtime_error)?,
            &probabilities_shape,
        )
        .map_err(sampling_runtime_error)?;
    let residual_logits = runtime
        .where_select(
            &positive_mask,
            &relative_log_probabilities,
            &negative_infinity_broadcast,
        )
        .map_err(sampling_runtime_error)?;
    let (next_random_state, sample_key) = runtime
        .split_random_key(random_state)
        .map_err(sampling_runtime_error)?;
    let sampled_token = runtime
        .categorical_sample_with_key(&residual_logits, -1, &sample_key)
        .map_err(sampling_runtime_error)?;
    *random_state = next_random_state;
    Ok(sampled_token)
}

pub fn sample_categorical_after_temperature(
    runtime: &MlxRuntime,
    logits: &MlxArray,
    temperature_thousandths: u16,
    random_state: &mut MlxArray,
) -> Result<MlxArray, TokenSamplingError> {
    let temperature = f32::from(temperature_thousandths) / 1_000.0;
    let scaled_logits = runtime
        .multiply_scalar(logits, temperature.recip())
        .map_err(sampling_runtime_error)?;
    let (next_random_state, sample_key) = runtime
        .split_random_key(random_state)
        .map_err(sampling_runtime_error)?;
    let sampled_token = runtime
        .categorical_sample_with_key(&scaled_logits, -1, &sample_key)
        .map_err(sampling_runtime_error)?;
    *random_state = next_random_state;
    Ok(sampled_token)
}

fn softmax_last_axis(
    runtime: &MlxRuntime,
    logits: &MlxArray,
) -> Result<MlxArray, TokenSamplingError> {
    runtime
        .softmax_axis(logits, -1)
        .map_err(sampling_runtime_error)
}

/// Test-only re-export wrapper so the direct-MLX tests can pin the acceptance
/// coin distribution without widening the production sampling surface.
#[cfg(feature = "direct-mlx")]
pub fn sample_acceptance_coins_for_tests(
    runtime: &MlxRuntime,
    acceptance_probabilities: &MlxArray,
    random_state: &mut MlxArray,
    draft_count: usize,
) -> Result<MlxArray, TokenSamplingError> {
    sample_acceptance_coins(runtime, acceptance_probabilities, random_state, draft_count)
}

/// Test-only re-export wrapper for the residual-correction sampler.
#[cfg(feature = "direct-mlx")]
pub fn sample_from_relative_probabilities_for_tests(
    runtime: &MlxRuntime,
    relative_probabilities: &MlxArray,
    random_state: &mut MlxArray,
) -> Result<MlxArray, TokenSamplingError> {
    sample_from_relative_probabilities(runtime, relative_probabilities, random_state)
}

fn sampling_runtime_error(runtime_error: impl std::fmt::Display) -> TokenSamplingError {
    sampling_failure(runtime_error.to_string())
}

fn sampling_failure(reason: impl Into<String>) -> TokenSamplingError {
    TokenSamplingError {
        reason: reason.into(),
    }
}

pub fn add_token_logit_bias(
    runtime: &MlxRuntime,
    logits: &MlxArray,
    logit_bias_values: &[f32],
) -> Result<MlxArray, TokenSamplingError> {
    let vocabulary_size = i32::try_from(logit_bias_values.len()).map_err(|_| {
        sampling_failure("structured-generation vocabulary exceeds the MLX shape range")
    })?;
    let bias = runtime
        .array_from_f32(logit_bias_values, &[1, 1, vocabulary_size])
        .map_err(sampling_runtime_error)?;
    runtime.add(logits, &bias).map_err(sampling_runtime_error)
}

/// Applies the repetition penalty to one raw logits row before temperature,
/// top-k, and top-p, matching the HF reference processor ordering.
///
/// Every token id in `penalized_token_ids` (sorted, unique) has its logit
/// divided by the penalty when positive and multiplied by it when negative.
/// A neutral penalty of 1,000 thousandths or an empty history returns `None`
/// without issuing any GPU dispatch, so models without a penalty keep their
/// exact sampling graph and seeded determinism.
pub fn apply_repetition_penalty(
    runtime: &MlxRuntime,
    logits: &MlxArray,
    penalized_token_ids: &[u32],
    repetition_penalty_thousandths: u16,
) -> Result<Option<MlxArray>, TokenSamplingError> {
    if repetition_penalty_thousandths == 1_000 || penalized_token_ids.is_empty() {
        return Ok(None);
    }
    if repetition_penalty_thousandths < 1_000 {
        return Err(sampling_failure(
            "repetition penalty below 1.0 would reward repetition instead of dampening it",
        ));
    }
    if repetition_penalty_thousandths > 2_000 {
        return Err(sampling_failure(
            "repetition penalty above 2.0 exceeds the validated configuration range",
        ));
    }
    let seen_token_count = i32::try_from(penalized_token_ids.len())
        .map_err(|_| sampling_failure("penalized token history exceeds the MLX shape range"))?;
    let mut seen_indices_i32 = Vec::with_capacity(penalized_token_ids.len());
    for token_id in penalized_token_ids {
        let seen_index_i32 = i32::try_from(*token_id)
            .map_err(|_| sampling_failure("penalized token id exceeds the MLX index range"))?;
        seen_indices_i32.push(seen_index_i32);
    }
    let seen_indices = runtime
        .array_from_i32(&seen_indices_i32, &[1, 1, seen_token_count])
        .map_err(sampling_runtime_error)?;
    let gathered_logits = runtime
        .take_along_axis(logits, &seen_indices, -1)
        .map_err(sampling_runtime_error)?;

    // One scale per seen token: positive logits scale by 1/penalty, negative
    // ones by the penalty itself, so a single multiply applies the transform.
    let repetition_penalty = f32::from(repetition_penalty_thousandths) / 1_000.0;
    let zero_scalar = runtime
        .array_from_f32(&[0.0], &[])
        .map_err(sampling_runtime_error)?;
    let zero_broadcast = runtime
        .broadcast_to(&zero_scalar, &[1, 1, seen_token_count])
        .map_err(sampling_runtime_error)?;
    let positive_logit_mask = runtime
        .greater(&gathered_logits, &zero_broadcast)
        .map_err(sampling_runtime_error)?;
    let inverse_penalty_scalar = runtime
        .array_from_f32(&[1.0 / repetition_penalty], &[])
        .map_err(sampling_runtime_error)?;
    let inverse_penalty_broadcast = runtime
        .broadcast_to(&inverse_penalty_scalar, &[1, 1, seen_token_count])
        .map_err(sampling_runtime_error)?;
    let penalty_scalar = runtime
        .array_from_f32(&[repetition_penalty], &[])
        .map_err(sampling_runtime_error)?;
    let penalty_broadcast = runtime
        .broadcast_to(&penalty_scalar, &[1, 1, seen_token_count])
        .map_err(sampling_runtime_error)?;
    let seen_logit_scale = runtime
        .where_select(
            &positive_logit_mask,
            &inverse_penalty_broadcast,
            &penalty_broadcast,
        )
        .map_err(sampling_runtime_error)?;
    let transformed_seen_logits = runtime
        .multiply(&gathered_logits, &seen_logit_scale)
        .map_err(sampling_runtime_error)?;
    runtime
        .put_along_axis(logits, &seen_indices, &transformed_seen_logits, -1)
        .map_err(sampling_runtime_error)
        .map(Some)
}
