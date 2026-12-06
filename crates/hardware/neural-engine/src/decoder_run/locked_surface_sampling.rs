//! Zero-copy next-token sampling directly from locked output-head IOSurfaces.
//!
//! A 248,320-token vocabulary occupies ~500 KB per token in fp16 across 16
//! output IOSurfaces. Reading directly from each locked surface eliminates the
//! per-token 500 KB fp16 copy and 1 MB f32 allocation; for stochastic sampling,
//! thresholding at `max_logit - TAIL_CUTOFF_LOGITS * temperature` keeps only
//! tokens with non-negligible softmax probability (`>= e^-18 ≈ 1.5e-8`) so CPU
//! sampling takes sub-millisecond time instead of evaluating 500,000 `exp()`
//! calls per token.

use super::run_error::DecoderRunError;
use super::token_sampling::{SeededDraws, TokenSamplingError};
use crate::core_ml::CoreMlGraphProgram;
use crate::documents::vocabulary_head::logits_slice_name;
use crate::weights::half_precision::f16_bits_to_f32;

/// Logit margin below the peak logit (in temperature-scaled units) beyond which
/// `exp(-18) ≈ 1.5e-8` contributes negligible probability mass even across a
/// quarter-million vocabulary.
const TAIL_CUTOFF_SCALE: f32 = 18.0;

/// Sampling settings for picking the next token from vocabulary logits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingParameters {
    /// `0.0` picks the highest logit deterministically; positive finite values
    /// scale logits before softmax.
    pub temperature: f32,
    /// Nucleus cumulative probability threshold in `(0.0, 1.0]`. `1.0` keeps all
    /// candidates above the numerical tail cutoff.
    pub top_p: f32,
    /// Optional cap on highest-logit candidates (`0` disables top-k filtering).
    pub top_k: usize,
}

impl SamplingParameters {
    #[must_use]
    pub const fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
        }
    }

    pub fn validate(self) -> Result<(), TokenSamplingError> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(TokenSamplingError::TemperatureNotPositive {
                temperature: self.temperature,
            });
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(TokenSamplingError::InvalidTopP { top_p: self.top_p });
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
struct CandidateLogit {
    token_id: u32,
    logit: f32,
}

/// Samples one token directly from the `slice_count` locked output surfaces of
/// `output_head` at column `column_index` (0 for single-token decode) without
/// copying the full vocabulary to host memory.
pub fn sample_from_output_head(
    output_head: &CoreMlGraphProgram,
    slice_count: usize,
    column_index: usize,
    parameters: SamplingParameters,
    draws: &mut SeededDraws,
) -> Result<u32, DecoderRunError> {
    parameters.validate()?;
    if slice_count == 0 {
        return Err(TokenSamplingError::NoLogits.into());
    }
    let mut locked_surfaces = Vec::with_capacity(slice_count);
    for slice_index in 0..slice_count {
        let output_name = logits_slice_name(slice_index);
        locked_surfaces.push(output_head.lock_output_surface(&output_name)?);
    }
    let (best_token_id, peak_logit) = find_peak_across_surfaces(&locked_surfaces, column_index)?;
    if parameters.temperature == 0.0 {
        return Ok(best_token_id);
    }
    let logit_threshold = peak_logit - TAIL_CUTOFF_SCALE * parameters.temperature;
    let candidates =
        collect_candidates_across_surfaces(&locked_surfaces, column_index, logit_threshold);
    Ok(sample_from_candidates(
        candidates,
        peak_logit,
        best_token_id,
        parameters,
        draws,
    ))
}

/// Samples one token from fp16 slices laid out in vocabulary order; shares the
/// exact peak/threshold/top-k/top-p math with [`sample_from_output_head`].
pub fn sample_from_fp16_slices(
    fp16_slices: &[&[u16]],
    parameters: SamplingParameters,
    draws: &mut SeededDraws,
) -> Result<u32, TokenSamplingError> {
    parameters.validate()?;
    let (best_token_id, peak_logit) = find_peak_across_fp16_slices(fp16_slices)?;
    if parameters.temperature == 0.0 {
        return Ok(best_token_id);
    }
    let logit_threshold = peak_logit - TAIL_CUTOFF_SCALE * parameters.temperature;
    let candidates = collect_candidates_across_fp16_slices(fp16_slices, logit_threshold);
    Ok(sample_from_candidates(
        candidates,
        peak_logit,
        best_token_id,
        parameters,
        draws,
    ))
}

fn find_peak_across_surfaces(
    locked_surfaces: &[crate::core_ml::LockedOutputSurface<'_>],
    column_index: usize,
) -> Result<(u32, f32), TokenSamplingError> {
    let mut best_token_id: Option<u32> = None;
    let mut peak_logit = f32::NEG_INFINITY;
    let mut token_offset = 0_usize;
    for surface in locked_surfaces {
        let slice_length = surface.channel_count();
        for local_index in 0..slice_length {
            let token_index = token_offset + local_index;
            let logit = f16_bits_to_f32(surface.fp16_element(local_index, column_index));
            if !logit.is_finite() {
                return Err(TokenSamplingError::LogitNotFinite { token_index });
            }
            if best_token_id.is_none() || logit > peak_logit {
                peak_logit = logit;
                best_token_id = Some(token_index as u32);
            }
        }
        token_offset += slice_length;
    }
    match best_token_id {
        Some(token_id) => Ok((token_id, peak_logit)),
        None => Err(TokenSamplingError::NoLogits),
    }
}

fn collect_candidates_across_surfaces(
    locked_surfaces: &[crate::core_ml::LockedOutputSurface<'_>],
    column_index: usize,
    logit_threshold: f32,
) -> Vec<CandidateLogit> {
    let mut candidates = Vec::with_capacity(64);
    let mut token_offset = 0_usize;
    for surface in locked_surfaces {
        let slice_length = surface.channel_count();
        for local_index in 0..slice_length {
            let logit = f16_bits_to_f32(surface.fp16_element(local_index, column_index));
            if logit >= logit_threshold {
                candidates.push(CandidateLogit {
                    token_id: (token_offset + local_index) as u32,
                    logit,
                });
            }
        }
        token_offset += slice_length;
    }
    candidates
}

fn find_peak_across_fp16_slices(fp16_slices: &[&[u16]]) -> Result<(u32, f32), TokenSamplingError> {
    let mut best_token_id: Option<u32> = None;
    let mut peak_logit = f32::NEG_INFINITY;
    let mut token_offset = 0_usize;
    for slice in fp16_slices {
        for (local_index, &fp16_bits) in slice.iter().enumerate() {
            let token_index = token_offset + local_index;
            let logit = f16_bits_to_f32(fp16_bits);
            if !logit.is_finite() {
                return Err(TokenSamplingError::LogitNotFinite { token_index });
            }
            if best_token_id.is_none() || logit > peak_logit {
                peak_logit = logit;
                best_token_id = Some(token_index as u32);
            }
        }
        token_offset += slice.len();
    }
    match best_token_id {
        Some(token_id) => Ok((token_id, peak_logit)),
        None => Err(TokenSamplingError::NoLogits),
    }
}

fn collect_candidates_across_fp16_slices(
    fp16_slices: &[&[u16]],
    logit_threshold: f32,
) -> Vec<CandidateLogit> {
    let mut candidates = Vec::with_capacity(64);
    let mut token_offset = 0_usize;
    for slice in fp16_slices {
        for (local_index, &fp16_bits) in slice.iter().enumerate() {
            let logit = f16_bits_to_f32(fp16_bits);
            if logit >= logit_threshold {
                candidates.push(CandidateLogit {
                    token_id: (token_offset + local_index) as u32,
                    logit,
                });
            }
        }
        token_offset += slice.len();
    }
    candidates
}

fn compare_candidates_descending(
    left: &CandidateLogit,
    right: &CandidateLogit,
) -> std::cmp::Ordering {
    right
        .logit
        .total_cmp(&left.logit)
        .then_with(|| left.token_id.cmp(&right.token_id))
}

fn sample_from_candidates(
    mut candidates: Vec<CandidateLogit>,
    peak_logit: f32,
    fallback_token_id: u32,
    parameters: SamplingParameters,
    draws: &mut SeededDraws,
) -> u32 {
    if candidates.is_empty() {
        return fallback_token_id;
    }
    let needs_sort = parameters.top_k > 0 || parameters.top_p < 1.0;
    if needs_sort {
        candidates.sort_by(compare_candidates_descending);
        if parameters.top_k > 0 && candidates.len() > parameters.top_k {
            candidates.truncate(parameters.top_k);
        }
    }
    let inverse_temperature = 1.0 / f64::from(parameters.temperature);
    let peak_f64 = f64::from(peak_logit);
    let mut weights = Vec::with_capacity(candidates.len());
    let mut total_weight = 0.0_f64;
    for candidate in &candidates {
        let weight = ((f64::from(candidate.logit) - peak_f64) * inverse_temperature).exp();
        weights.push(weight);
        total_weight += weight;
    }
    let kept_count = nucleus_kept_count(&weights, total_weight, f64::from(parameters.top_p));
    let mut kept_total_weight = 0.0_f64;
    for &weight in &weights[..kept_count] {
        kept_total_weight += weight;
    }
    let drawn_weight = draws.next_unit_interval() * kept_total_weight;
    let mut cumulative_weight = 0.0_f64;
    for (candidate, &weight) in candidates[..kept_count].iter().zip(&weights[..kept_count]) {
        cumulative_weight += weight;
        if drawn_weight < cumulative_weight {
            return candidate.token_id;
        }
    }
    candidates[kept_count - 1].token_id
}

fn nucleus_kept_count(weights: &[f64], total_weight: f64, top_p: f64) -> usize {
    if top_p >= 1.0 || weights.len() <= 1 {
        return weights.len();
    }
    let cutoff_weight = top_p * total_weight;
    let mut cumulative_weight = 0.0_f64;
    for (candidate_index, &weight) in weights.iter().enumerate() {
        cumulative_weight += weight;
        if cumulative_weight >= cutoff_weight {
            return candidate_index + 1;
        }
    }
    weights.len()
}

#[cfg(test)]
#[path = "locked_surface_sampling_tests.rs"]
mod tests;
