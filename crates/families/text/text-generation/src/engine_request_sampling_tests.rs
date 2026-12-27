//! Direct-MLX unit contracts for [`PreparedPlainTokenSampling`]: rollback-safe
//! speculative retries from identical PRNG state, repetition-penalty and
//! structured-bias ordering, greedy boundary handling, and missing-state
//! refusal.

use mlx_bridge::{MlxArray, MlxCompiledElementwiseGraphs, MlxDtype};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use crate::astro_decoder_state_cache::AstroDecoderStateCacheLayout;
use crate::engine_request_sampling::PreparedPlainTokenSampling;
use crate::execution_error::TextExecutionError;
use crate::model::TextServingModel;
use crate::{PerformanceAttribution, TextSamplingStrategy};

struct SamplingTestModel {
    runtime: MlxRuntime,
    vocabulary_size: u32,
    decoder_state_layout: AstroDecoderStateCacheLayout,
    compiled_elementwise_graphs: MlxCompiledElementwiseGraphs,
}

impl SamplingTestModel {
    fn new(vocabulary_size: u32) -> Self {
        let runtime = MlxRuntime::initialize(
            MlxMemoryLimits::new(512 * 1024 * 1024, 256 * 1024 * 1024)
                .expect("valid test memory limits"),
        )
        .expect("direct MLX runtime should initialize");
        Self {
            runtime,
            vocabulary_size,
            decoder_state_layout: AstroDecoderStateCacheLayout::new(Vec::new())
                .expect("empty decoder state layout is valid"),
            compiled_elementwise_graphs: MlxCompiledElementwiseGraphs::new()
                .expect("compiled elementwise graphs build"),
        }
    }
}

impl TextServingModel for SamplingTestModel {
    fn runtime(&self) -> &MlxRuntime {
        &self.runtime
    }

    fn vocabulary_size(&self) -> u32 {
        self.vocabulary_size
    }

    fn maximum_position_count(&self) -> u32 {
        1_024
    }

    fn astro_decoder_state_cache_layout(&self) -> &AstroDecoderStateCacheLayout {
        &self.decoder_state_layout
    }

    fn select_highest_logit_token(
        &self,
        final_position_logits: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        let highest_token = self.runtime.argmax_axis(final_position_logits, -1)?;
        Ok(self.runtime.astype(&highest_token, MlxDtype::UInt32)?)
    }

    fn vision_tower_resident_payload_bytes(&self) -> u64 {
        0
    }

    fn compiled_elementwise_graphs(&self) -> &MlxCompiledElementwiseGraphs {
        &self.compiled_elementwise_graphs
    }

    fn release_vision_tower_after_image_request(&mut self) {}
}

#[test]
#[file_serial]
fn should_replay_identical_sampled_token_and_prng_state_across_speculative_retries() {
    let model = SamplingTestModel::new(8);
    let logits = model
        .runtime()
        .array_from_f32(&[0.2, 1.4, 1.35, 1.3, 0.9, 1.25, 0.4, 1.1], &[1, 1, 8])
        .expect("logits upload");
    let initial_prng_key = model
        .runtime()
        .random_key(202_605)
        .expect("random key builds");
    let sampling_strategy = TextSamplingStrategy::TopKTopP {
        temperature_thousandths: 800,
        top_p_thousandths: 900,
        top_k: 4,
        seed: Some(202_605),
    };
    let prepared_sampling = PreparedPlainTokenSampling::new(
        sampling_strategy,
        1_000,
        &[1, 2],
        None,
        Some(&initial_prng_key),
    )
    .expect("prepared sampling builds");
    let mut attribution = PerformanceAttribution::disabled();

    let first_attempt = prepared_sampling
        .sample_from_logits(&model, &logits, &mut attribution)
        .expect("first speculative attempt builds");
    let retry_attempt = prepared_sampling
        .sample_from_logits(&model, &logits, &mut attribution)
        .expect("exact retry attempt builds");

    let first_next_key = first_attempt
        .next_random_state
        .as_ref()
        .expect("sampled strategy produces stepped PRNG key");
    let retry_next_key = retry_attempt
        .next_random_state
        .as_ref()
        .expect("retry strategy produces stepped PRNG key");
    assert_eq!(
        first_attempt
            .generated_token
            .to_vec_u32()
            .expect("first token"),
        retry_attempt
            .generated_token
            .to_vec_u32()
            .expect("retry token"),
        "speculative retry must reproduce the exact sampled token"
    );
    assert_eq!(
        first_next_key.to_vec_u32().expect("first next key"),
        retry_next_key.to_vec_u32().expect("retry next key"),
        "speculative retry must reproduce the exact stepped PRNG state"
    );
}

#[test]
#[file_serial]
fn should_apply_repetition_penalty_before_structured_logit_bias_in_prepared_sampling() {
    let model = SamplingTestModel::new(4);
    let logits = model
        .runtime()
        .array_from_f32(&[4.0, 3.0, 2.0, 1.0], &[1, 1, 4])
        .expect("logits upload");
    // Mask out token 0 via structured bias (-inf) and penalize token 1 (3.0 / 2.0 = 1.5 < 2.0),
    // leaving token 2 as the unique highest-scoring legal token.
    let structured_logit_bias = vec![f32::NEG_INFINITY, 0.0, 0.0, 0.0];
    let prepared_sampling = PreparedPlainTokenSampling::new(
        TextSamplingStrategy::HighestLogit,
        2_000,
        &[1],
        Some(structured_logit_bias),
        None,
    )
    .expect("prepared constrained sampling builds");
    let mut attribution = PerformanceAttribution::disabled();

    let sampled_token = prepared_sampling
        .sample_from_logits(&model, &logits, &mut attribution)
        .expect("constrained sampling graph builds");

    assert!(sampled_token.next_random_state.is_none());
    assert_eq!(
        sampled_token
            .generated_token
            .to_vec_u32()
            .expect("sampled token reads back"),
        vec![2]
    );
}

#[test]
#[file_serial]
fn should_select_argmax_with_neutral_penalty_and_reject_missing_sampled_random_state() {
    let model = SamplingTestModel::new(4);
    let logits = model
        .runtime()
        .array_from_f32(&[0.5, 4.2, 1.1, 3.9], &[1, 1, 4])
        .expect("logits upload");
    let mut attribution = PerformanceAttribution::disabled();

    let neutral_greedy = PreparedPlainTokenSampling::new(
        TextSamplingStrategy::HighestLogit,
        1_000,
        &[1],
        None,
        None,
    )
    .expect("neutral greedy builds");
    let greedy_output = neutral_greedy
        .sample_from_logits(&model, &logits, &mut attribution)
        .expect("neutral greedy graph builds");
    assert!(greedy_output.next_random_state.is_none());
    assert_eq!(
        greedy_output
            .generated_token
            .to_vec_u32()
            .expect("argmax reads back"),
        vec![1],
        "neutral repetition penalty (1000) must leave token 1 unpenalized"
    );

    let missing_prng = PreparedPlainTokenSampling::new(
        TextSamplingStrategy::TopKTopP {
            temperature_thousandths: 700,
            top_p_thousandths: 950,
            top_k: 4,
            seed: Some(42),
        },
        1_000,
        &[],
        None,
        None,
    )
    .expect("prepared sampling constructs");
    let missing_state_error = missing_prng
        .sample_from_logits(&model, &logits, &mut attribution)
        .err()
        .expect("sampled strategy without PRNG key must fail cleanly");
    assert!(
        missing_state_error
            .to_string()
            .contains("lost its random state"),
        "unexpected error: {missing_state_error}"
    );
}
