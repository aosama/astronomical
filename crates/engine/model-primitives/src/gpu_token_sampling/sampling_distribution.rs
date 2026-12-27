//! The distribution the sampler draws each row from, for callers that need
//! the probabilities rather than a draw: speculative verification compares a
//! drafter's proposals against exactly this law, so a drafted reply is
//! distributed as an undrafted one. Keep it in step with the sampler.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::MlxRuntime;

use super::vocabulary_top_k::{MAXIMUM_TOP_K, vocabulary_top_k_with_values_and_logsumexp};
use super::{
    apply_top_p_mask, sampling_failure, sampling_runtime_error, softmax_last_axis,
    validate_sampled_logits,
};
use crate::gpu_token_sampling::TokenSamplingError;

/// The distribution the sampler draws each row from, restricted to the
/// row's `top_k` most likely tokens: ([1, rows, top_k] uint32 ids,
/// [1, rows, top_k] float32 probabilities). The sampler's law is a top-k and
/// top-p mask on the untempered logits, then the temperature, then softmax
/// (`masked_logits_after_top_k_and_top_p`); its top-k mask gives every other
/// token probability zero, so this is the whole distribution. Speculative
/// verification compares drafts against exactly this law, so a drafted reply
/// is distributed as the undrafted one: keep the two in step.
///
/// For `top_k <= MAXIMUM_TOP_K` (1..=64, covering `top_k = 40` and `64`
/// priced in #2657, where MLX `argpartition` cost 1.17–1.20 ms at 7 rows and
/// 2.59–2.66 ms at 16 rows against 0.22–0.26 ms fused), computes the kept
/// tokens and their exact float32 full-vocabulary probabilities in one fused
/// zero-alloca Metal pass without allocating `[1, rows, vocabulary]` (#3177),
/// then applies top-p masking and temperature scaling on the `top_k`
/// candidates only. Still larger `top_k` values fall back to full-vocabulary
/// softmax + `argpartition`.
pub fn sampling_distribution_rows(
    runtime: &MlxRuntime,
    logits: &MlxArray,
    temperature_thousandths: u16,
    top_p_thousandths: u16,
    top_k: u16,
) -> Result<(MlxArray, MlxArray), TokenSamplingError> {
    let vocabulary_size =
        validate_sampled_logits(logits, temperature_thousandths, top_p_thousandths)?;
    if top_k == 0 {
        return Err(sampling_failure("sampled top-k must be positive"));
    }
    let kept = kept_top_k(runtime, logits, i32::from(top_k).min(vocabulary_size))?;
    let masked_logits = apply_top_p_mask(
        runtime,
        &kept.full_vocabulary_probabilities,
        &kept.logits,
        top_p_thousandths,
    )?;
    let temperature = f32::from(temperature_thousandths) / 1_000.0;
    let tempered_logits = runtime
        .multiply_scalar(&masked_logits, temperature.recip())
        .map_err(sampling_runtime_error)?;
    let probabilities = runtime
        .astype(
            &softmax_last_axis(runtime, &tempered_logits)?,
            MlxDtype::Float32,
        )
        .map_err(sampling_runtime_error)?;
    Ok((kept.token_ids, probabilities))
}

/// One row's `top_k` most likely tokens, chosen as the law chooses them.
struct KeptTopK {
    token_ids: MlxArray,
    logits: MlxArray,
    /// Their probabilities under the whole vocabulary's softmax.
    full_vocabulary_probabilities: MlxArray,
}

/// Each row's `kept_count` largest-logit ids, logits, and exact full-vocabulary
/// softmax probabilities. For `kept_count <= MAXIMUM_TOP_K`, uses the fused
/// single-pass top-k + online `logsumexp` kernel (`#3177`), avoiding both the
/// `[1, rows, vocabulary]` `softmax_last_axis` allocation/scan and `2x
/// take_along_axis`. Larger `top_k` values fall back to MLX's `argpartition`.
fn kept_top_k(
    runtime: &MlxRuntime,
    logits: &MlxArray,
    kept_count: i32,
) -> Result<KeptTopK, TokenSamplingError> {
    if kept_count <= MAXIMUM_TOP_K {
        return kept_top_k_fused(runtime, logits, kept_count);
    }
    kept_top_k_partitioned(runtime, logits, kept_count)
}

fn kept_top_k_fused(
    runtime: &MlxRuntime,
    logits: &MlxArray,
    kept_count: i32,
) -> Result<KeptTopK, TokenSamplingError> {
    let fused = vocabulary_top_k_with_values_and_logsumexp(runtime, logits, kept_count)?;
    let kept_logits = if logits.dtype() == MlxDtype::Float32 {
        fused.values
    } else {
        runtime
            .astype(&fused.values, logits.dtype())
            .map_err(sampling_runtime_error)?
    };
    Ok(KeptTopK {
        token_ids: fused.token_ids,
        logits: kept_logits,
        full_vocabulary_probabilities: fused.full_vocabulary_probabilities,
    })
}

fn kept_top_k_partitioned(
    runtime: &MlxRuntime,
    logits: &MlxArray,
    kept_count: i32,
) -> Result<KeptTopK, TokenSamplingError> {
    let probabilities = softmax_last_axis(runtime, logits)?;
    let row_count = logits.shape()[1];
    let partitioned = runtime
        .argpartition_axis(
            &runtime.negative(logits).map_err(sampling_runtime_error)?,
            kept_count - 1,
            -1,
        )
        .map_err(sampling_runtime_error)?;
    let token_ids = runtime
        .slice(
            &partitioned,
            &[0, 0, 0],
            &[1, row_count, kept_count],
            &[1, 1, 1],
        )
        .map_err(sampling_runtime_error)?;
    Ok(KeptTopK {
        logits: runtime
            .take_along_axis(logits, &token_ids, -1)
            .map_err(sampling_runtime_error)?,
        full_vocabulary_probabilities: runtime
            .take_along_axis(&probabilities, &token_ids, -1)
            .map_err(sampling_runtime_error)?,
        token_ids,
    })
}

#[cfg(test)]
#[path = "sampling_distribution_tests.rs"]
mod sampling_distribution_tests;
