//! Picking the next token on the CPU from the output head's logits: a
//! softmax at a temperature and one draw from it.
//!
//! The draw comes from a small seeded generator, so a run can be repeated
//! token for token. Probabilities are summed in f64: the vocabulary has a
//! quarter of a million entries, most of them near zero.

/// Why no token could be picked.
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum TokenSamplingError {
    #[error("there are no logits to pick a token from")]
    NoLogits,
    #[error("temperature {temperature} is not a positive finite number")]
    TemperatureNotPositive { temperature: f32 },
    #[error("top_p {top_p} must be finite and within (0.0, 1.0]")]
    InvalidTopP { top_p: f32 },
    #[error("logit {token_index} is not finite")]
    LogitNotFinite { token_index: usize },
}

/// SplitMix64: one 64-bit state, good enough to draw tokens and trivially
/// repeatable from its seed.
#[derive(Clone, Debug)]
pub struct SeededDraws {
    state: u64,
}

impl SeededDraws {
    #[must_use]
    pub fn from_seed(seed: u64) -> Self {
        Self { state: seed }
    }

    /// The next draw, uniform in `[0, 1)`.
    pub fn next_unit_interval(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut mixed = self.state;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        mixed ^= mixed >> 31;
        // The top 53 bits fill an f64's mantissa exactly.
        (mixed >> 11) as f64 / (1_u64 << 53) as f64
    }
}

/// The token with the largest logit, the first of equals.
pub fn most_likely_token(logits: &[f32]) -> Result<u32, TokenSamplingError> {
    if logits.is_empty() {
        return Err(TokenSamplingError::NoLogits);
    }
    let mut best_token_index = 0;
    for (token_index, logit) in logits.iter().enumerate() {
        if !logit.is_finite() {
            return Err(TokenSamplingError::LogitNotFinite { token_index });
        }
        if *logit > logits[best_token_index] {
            best_token_index = token_index;
        }
    }
    Ok(best_token_index as u32)
}

/// One draw from `softmax(logits / temperature)`. Every logit has to be
/// finite: a lexicon masked with negative infinity is refused, not sampled.
pub fn sampled_token(
    logits: &[f32],
    temperature: f32,
    draws: &mut SeededDraws,
) -> Result<u32, TokenSamplingError> {
    if !(temperature.is_finite() && temperature > 0.0) {
        return Err(TokenSamplingError::TemperatureNotPositive { temperature });
    }
    let most_likely = most_likely_token(logits)? as usize;
    let largest_logit = f64::from(logits[most_likely]);
    let inverse_temperature = 1.0 / f64::from(temperature);
    // Weights relative to the largest logit, so the largest is exactly 1 and
    // nothing overflows.
    let mut total_weight = 0.0_f64;
    for logit in logits {
        total_weight += ((f64::from(*logit) - largest_logit) * inverse_temperature).exp();
    }
    let drawn_weight = draws.next_unit_interval() * total_weight;
    let mut cumulative_weight = 0.0_f64;
    for (token_index, logit) in logits.iter().enumerate() {
        cumulative_weight += ((f64::from(*logit) - largest_logit) * inverse_temperature).exp();
        if drawn_weight < cumulative_weight {
            return Ok(token_index as u32);
        }
    }
    // Rounding left the draw past the last partial sum: the most likely
    // token stands in for it.
    Ok(most_likely as u32)
}

#[cfg(test)]
#[path = "token_sampling_tests.rs"]
mod tests;
