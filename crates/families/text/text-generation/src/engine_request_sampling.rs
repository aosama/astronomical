//! Rollback-safe plain-token sampling preparation so a decode forward can
//! fuse logit transforms, structured masking, and token sampling into the
//! forward pass's single blocking GPU evaluation (issue #2570).

use mlx_bridge::MlxArray;

use crate::engine_errors::{fatal_engine_error, fatal_runtime_error};
use crate::model::TextServingModel;
use crate::request::sampler;
use crate::{
    InferenceEngineError, PerformanceAttribution, PerformanceOperation, TextSamplingStrategy,
};

const NEUTRAL_REPETITION_PENALTY_THOUSANDTHS: u16 = 1_000;

/// One plain reply token's lazy sampling outputs, held together so the forward
/// evaluator materializes both the sampled token and the stepped PRNG key in
/// the forward's single GPU synchronization.
pub struct SampledPlainToken {
    pub generated_token: MlxArray,
    pub next_random_state: Option<MlxArray>,
}

/// Immutable per-step sampling inputs captured before a decode forward begins.
///
/// Keeping these outside `&mut TextEngineRequest` lets an optimistic or
/// in-graph forward retry cleanly from the exact same PRNG state and
/// precomputed structured-generation bias without mutating request state until
/// the forward succeeds.
pub struct PreparedPlainTokenSampling {
    sampling_strategy: TextSamplingStrategy,
    repetition_penalty_thousandths: u16,
    penalized_token_ids: Vec<u32>,
    structured_logit_bias_values: Option<Vec<f32>>,
    initial_random_state: Option<MlxArray>,
}

impl PreparedPlainTokenSampling {
    pub(crate) fn new(
        sampling_strategy: TextSamplingStrategy,
        repetition_penalty_thousandths: u16,
        penalized_token_ids: &[u32],
        structured_logit_bias_values: Option<Vec<f32>>,
        random_state: Option<&MlxArray>,
    ) -> Result<Self, InferenceEngineError> {
        let initial_random_state = random_state
            .map(|state| state.retain().map_err(fatal_runtime_error))
            .transpose()?;
        let penalized_token_ids =
            if repetition_penalty_thousandths == NEUTRAL_REPETITION_PENALTY_THOUSANDTHS {
                Vec::new()
            } else {
                penalized_token_ids.to_vec()
            };
        Ok(Self {
            sampling_strategy,
            repetition_penalty_thousandths,
            penalized_token_ids,
            structured_logit_bias_values,
            initial_random_state,
        })
    }

    /// Builds lazy sampling graph outputs on top of `logits` without mutating
    /// `self`, so a speculative retry reproduces the exact same PRNG split.
    pub fn sample_from_logits(
        &self,
        model: &impl TextServingModel,
        logits: &MlxArray,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<SampledPlainToken, InferenceEngineError> {
        let mut attempt_random_state = self
            .initial_random_state
            .as_ref()
            .map(|state| state.retain().map_err(fatal_runtime_error))
            .transpose()?;
        // The penalty transforms raw logits before the structured mask and the
        // sampling strategy, matching the HF reference ordering; a neutral
        // penalty returns None and keeps the sampling graph unchanged.
        let penalized_logits = performance_attribution.measure_operation(
            PerformanceOperation::RepetitionPenaltyLogitTransform,
            |_performance_attribution| {
                crate::gpu_token_sampling::apply_repetition_penalty(
                    model.runtime(),
                    logits,
                    &self.penalized_token_ids,
                    self.repetition_penalty_thousandths,
                )
            },
        )?;
        let logits = penalized_logits.as_ref().unwrap_or(logits);
        let masked_logits = match self.structured_logit_bias_values.as_deref() {
            Some(logit_bias_values) => Some(crate::gpu_token_sampling::add_token_logit_bias(
                model.runtime(),
                logits,
                logit_bias_values,
            )?),
            None => None,
        };
        let logits = masked_logits.as_ref().unwrap_or(logits);
        let generated_token = performance_attribution.measure_operation(
            PerformanceOperation::TokenSamplingGraphConstruction,
            |_performance_attribution| {
                sample_generated_token(
                    model,
                    logits,
                    self.sampling_strategy,
                    &mut attempt_random_state,
                )
            },
        )?;
        Ok(SampledPlainToken {
            generated_token,
            next_random_state: attempt_random_state,
        })
    }
}

/// Samples the next token under the request's sampling strategy.
fn sample_generated_token(
    model: &impl TextServingModel,
    logits: &MlxArray,
    sampling_strategy: TextSamplingStrategy,
    sampling_random_state: &mut Option<MlxArray>,
) -> Result<MlxArray, InferenceEngineError> {
    match sampling_strategy {
        TextSamplingStrategy::HighestLogit => model
            .select_highest_logit_token(logits)
            .map_err(fatal_runtime_error),
        TextSamplingStrategy::TopKTopP {
            temperature_thousandths,
            top_k,
            top_p_thousandths,
            ..
        } => sampler::build_sampled_token_for_model(
            model,
            logits,
            temperature_thousandths,
            top_p_thousandths,
            top_k,
            sampling_random_state
                .as_mut()
                .ok_or_else(|| fatal_engine_error("sampled request lost its random state"))?,
        ),
    }
}

#[cfg(all(test, feature = "direct-mlx"))]
#[path = "engine_request_sampling_tests.rs"]
mod engine_request_sampling_tests;
