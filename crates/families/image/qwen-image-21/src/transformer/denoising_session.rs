//! Multi-step denoising session owning `astro_image_prefix_key_value_cache`,
//! once-per-render `PreparedSessionInvariants`, and optional First-Block Residual
//! Caching (`FirstBlockResidualCacheState`) (#3536).

use mlx_bridge::MlxArray;
use model_primitives::performance_attribution::{PerformanceAttribution, PerformanceOperation};
use runtime_integration::MlxRuntime;

use crate::QwenImage21EngineError;
use crate::astro_image_prefix_key_value_cache::AstroImagePrefixKeyValueCacheMode;

use super::QwenImage21Transformer;
use super::blocks::{
    BlockAttentionMode, BlockChainContext, forward_chained_block, modulate_initial_layer_norm,
};
use super::first_block_cache::{
    FirstBlockCacheTelemetry, FirstBlockResidualCacheConfig, FirstBlockResidualCacheState,
    PendingAnchorArrays,
};
use super::preparation::{
    PreparedSessionInvariants, PreparedStep, forward_output_head_from_modulated,
    prepare_joint_step, prepare_reuse_step,
};

/// Stored per-block `(prefix_keys, prefix_values)` `[B, 32, prefix_len, 128]`
/// populated on step 0 (`Extract`) and consumed on steps `1..N` (`Reuse`).
pub struct AstroImagePrefixKeyValueCache {
    per_block_prefix_kv: Vec<(MlxArray, MlxArray)>,
}

impl AstroImagePrefixKeyValueCache {
    #[must_use]
    pub fn block_count(&self) -> usize {
        self.per_block_prefix_kv.len()
    }
}

/// Active multi-step denoising context for one render request.
pub struct QwenImage21DenoisingSession {
    invariants: PreparedSessionInvariants,
    astro_image_prefix_key_value_cache: Option<AstroImagePrefixKeyValueCache>,
    first_block_cache: FirstBlockResidualCacheState,
    step_index: usize,
}

struct StepGraphResult {
    prediction: MlxArray,
    pending_anchor: Option<PendingAnchorArrays>,
    was_cached_trunk: bool,
}

struct BlockChainOutputs {
    final_modulated: MlxArray,
    extracted_cache: Option<AstroImagePrefixKeyValueCache>,
    pending_anchor: Option<PendingAnchorArrays>,
    was_cached_trunk: bool,
}

struct Block0HookInputs<'hook> {
    runtime: &'hook MlxRuntime,
    transformer: &'hook QwenImage21Transformer,
    initial_hidden: &'hook MlxArray,
    hidden_after_block0: &'hook MlxArray,
    modulated_after_block0: &'hook MlxArray,
    head_one_plus_scale: &'hook MlxArray,
    current_sigma: f32,
    can_probe: bool,
    should_capture_anchor: bool,
}

impl QwenImage21DenoisingSession {
    pub(super) fn new(
        invariants: PreparedSessionInvariants,
        cache_config: FirstBlockResidualCacheConfig,
        total_steps: usize,
    ) -> Self {
        Self {
            invariants,
            astro_image_prefix_key_value_cache: None,
            first_block_cache: FirstBlockResidualCacheState::new(cache_config, total_steps),
            step_index: 0,
        }
    }

    #[must_use]
    pub fn next_cache_mode(&self) -> AstroImagePrefixKeyValueCacheMode {
        if !self.invariants.can_use_prefix_cache {
            AstroImagePrefixKeyValueCacheMode::Prefill
        } else if self.astro_image_prefix_key_value_cache.is_none() {
            AstroImagePrefixKeyValueCacheMode::Extract
        } else {
            AstroImagePrefixKeyValueCacheMode::Reuse
        }
    }

    #[must_use]
    pub fn has_populated_prefix_cache(&self) -> bool {
        self.astro_image_prefix_key_value_cache.is_some()
    }

    #[must_use]
    pub fn first_block_cache_telemetry(&self) -> FirstBlockCacheTelemetry {
        self.first_block_cache.telemetry()
    }

    /// Builds one denoising step's prediction `(batch, target_tokens, 64)` and
    /// evaluates it on the GPU, populating or reusing `astro_image_prefix_key_value_cache`.
    pub fn forward_step(
        &mut self,
        runtime: &MlxRuntime,
        transformer: &QwenImage21Transformer,
        packed_latents: &MlxArray,
        timesteps: &[f32],
    ) -> Result<MlxArray, QwenImage21EngineError> {
        let mut attribution = PerformanceAttribution::disabled();
        self.forward_step_with_attribution(
            runtime,
            transformer,
            packed_latents,
            timesteps,
            &mut attribution,
        )
    }

    /// Runs one flow-matching Euler step (`latents + (sigma_next - sigma) * prediction`)
    /// inside the same final GPU submission as the transformer output head.
    pub fn advance_euler_step(
        &mut self,
        runtime: &MlxRuntime,
        transformer: &QwenImage21Transformer,
        packed_latents: &MlxArray,
        sigma: f32,
        sigma_next: f32,
    ) -> Result<MlxArray, QwenImage21EngineError> {
        let mut attribution = PerformanceAttribution::disabled();
        let did_extract = self.next_cache_mode() == AstroImagePrefixKeyValueCacheMode::Extract;
        let step_graph = self.build_step_prediction_graph(
            runtime,
            transformer,
            packed_latents,
            &[sigma],
            &mut attribution,
        )?;
        let delta = runtime.multiply_scalar(&step_graph.prediction, sigma_next - sigma)?;
        let updated_latents = runtime.add(packed_latents, &delta)?;
        self.finalize_step_evaluation(
            runtime,
            transformer,
            &updated_latents,
            did_extract,
            (step_graph.pending_anchor, step_graph.was_cached_trunk),
            &mut attribution,
        )?;
        Ok(updated_latents)
    }

    pub(super) fn forward_step_with_attribution(
        &mut self,
        runtime: &MlxRuntime,
        transformer: &QwenImage21Transformer,
        packed_latents: &MlxArray,
        timesteps: &[f32],
        attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, QwenImage21EngineError> {
        let did_extract = self.next_cache_mode() == AstroImagePrefixKeyValueCacheMode::Extract;
        let step_graph = self.build_step_prediction_graph(
            runtime,
            transformer,
            packed_latents,
            timesteps,
            attribution,
        )?;
        self.finalize_step_evaluation(
            runtime,
            transformer,
            &step_graph.prediction,
            did_extract,
            (step_graph.pending_anchor, step_graph.was_cached_trunk),
            attribution,
        )?;
        Ok(step_graph.prediction)
    }

    fn build_step_prediction_graph(
        &mut self,
        runtime: &MlxRuntime,
        transformer: &QwenImage21Transformer,
        packed_latents: &MlxArray,
        timesteps: &[f32],
        attribution: &mut PerformanceAttribution,
    ) -> Result<StepGraphResult, QwenImage21EngineError> {
        let mode = self.next_cache_mode();
        let is_reuse = mode == AstroImagePrefixKeyValueCacheMode::Reuse;
        let current_sigma = timesteps.first().copied().unwrap_or(0.0);
        let prepared_step = attribution.measure_operation(
            PerformanceOperation::ImageTransformerBlockGroupGraphConstruction,
            |_| {
                if is_reuse {
                    prepare_reuse_step(
                        runtime,
                        &transformer.weights,
                        &self.invariants,
                        packed_latents,
                        timesteps,
                    )
                } else {
                    prepare_joint_step(
                        runtime,
                        &transformer.weights,
                        &self.invariants,
                        packed_latents,
                        timesteps,
                    )
                }
            },
        )?;
        let chain_outputs = self.run_block_chain(
            runtime,
            transformer,
            &prepared_step,
            mode,
            current_sigma,
            attribution,
        )?;
        if let Some(cache) = chain_outputs.extracted_cache {
            self.astro_image_prefix_key_value_cache = Some(cache);
        }
        let prediction = attribution.measure_operation(
            PerformanceOperation::ImageTransformerBlockGroupGraphConstruction,
            |_| {
                forward_output_head_from_modulated(
                    runtime,
                    &transformer.weights,
                    &self.invariants,
                    &chain_outputs.final_modulated,
                    is_reuse,
                )
            },
        )?;
        Ok(StepGraphResult {
            prediction,
            pending_anchor: chain_outputs.pending_anchor,
            was_cached_trunk: chain_outputs.was_cached_trunk,
        })
    }

    fn run_block_chain(
        &mut self,
        runtime: &MlxRuntime,
        transformer: &QwenImage21Transformer,
        prepared_step: &PreparedStep,
        mode: AstroImagePrefixKeyValueCacheMode,
        current_sigma: f32,
        attribution: &mut PerformanceAttribution,
    ) -> Result<BlockChainOutputs, QwenImage21EngineError> {
        let chain_context =
            Self::build_chain_context(&self.invariants, transformer, prepared_step, mode);
        let (
            initial_hidden,
            mut hidden_states,
            mut modulated_input,
            can_probe,
            should_capture_anchor,
        ) =
            self.prepare_block_chain_entry(runtime, transformer, prepared_step, mode, attribution)?;
        let block_count = transformer.weights.blocks.len();
        let submission_interval = transformer.blocks_per_submission();
        let mut extracted_kv = (mode == AstroImagePrefixKeyValueCacheMode::Extract)
            .then(|| Vec::with_capacity(block_count));
        let mut saved_block0: Option<(MlxArray, MlxArray)> = None;

        for (block_index, block_weights) in transformer.weights.blocks.iter().enumerate() {
            let block_out = Self::execute_one_chained_block(
                runtime,
                block_weights,
                &self.invariants,
                self.astro_image_prefix_key_value_cache.as_ref(),
                mode,
                block_index,
                block_count,
                &hidden_states,
                &modulated_input,
                prepared_step,
                &chain_context,
                attribution,
            )?;
            if let (Some(cache_vec), Some(kv_pair)) =
                (extracted_kv.as_mut(), block_out.extracted_prefix_kv)
            {
                cache_vec.push(kv_pair);
            }
            hidden_states = block_out.hidden_states;
            modulated_input = block_out.next_modulated_input;

            if block_index == 0
                && let Some(final_modulated) = Self::evaluate_block0_cache_hook(
                    &mut self.first_block_cache,
                    Block0HookInputs {
                        runtime,
                        transformer,
                        initial_hidden: &initial_hidden,
                        hidden_after_block0: &hidden_states,
                        modulated_after_block0: &modulated_input,
                        head_one_plus_scale: &prepared_step.head_one_plus_scale,
                        current_sigma,
                        can_probe,
                        should_capture_anchor,
                    },
                    &mut saved_block0,
                )?
            {
                return Ok(BlockChainOutputs {
                    final_modulated,
                    extracted_cache: None,
                    pending_anchor: None,
                    was_cached_trunk: true,
                });
            }
            Self::evaluate_block_group_if_boundary(
                runtime,
                block_index,
                block_count,
                submission_interval,
                &hidden_states,
                &modulated_input,
                attribution,
            )?;
        }

        Self::finish_full_block_chain(
            runtime,
            modulated_input,
            &hidden_states,
            saved_block0,
            extracted_kv,
            current_sigma,
        )
    }

    fn prepare_block_chain_entry(
        &self,
        runtime: &MlxRuntime,
        transformer: &QwenImage21Transformer,
        prepared_step: &PreparedStep,
        mode: AstroImagePrefixKeyValueCacheMode,
        attribution: &mut PerformanceAttribution,
    ) -> Result<(MlxArray, MlxArray, MlxArray, bool, bool), QwenImage21EngineError> {
        let initial_hidden = prepared_step.hidden_states.retain()?;
        let hidden_states = prepared_step.hidden_states.retain()?;
        let modulated_input = attribution.measure_operation(
            PerformanceOperation::ImageTransformerBlockGroupGraphConstruction,
            |_| {
                modulate_initial_layer_norm(
                    runtime,
                    &transformer.kernels,
                    &hidden_states,
                    &prepared_step.attention_one_plus_scale,
                )
            },
        )?;
        let is_reuse_batch1 =
            mode == AstroImagePrefixKeyValueCacheMode::Reuse && self.invariants.batch == 1;
        let can_probe = is_reuse_batch1 && self.first_block_cache.can_probe_step(self.step_index);
        let should_capture_anchor = is_reuse_batch1
            && self
                .first_block_cache
                .should_capture_anchor(self.step_index);
        Ok((
            initial_hidden,
            hidden_states,
            modulated_input,
            can_probe,
            should_capture_anchor,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_one_chained_block(
        runtime: &MlxRuntime,
        block_weights: &super::blocks::QwenImage21BlockWeights,
        invariants: &PreparedSessionInvariants,
        prefix_cache: Option<&AstroImagePrefixKeyValueCache>,
        mode: AstroImagePrefixKeyValueCacheMode,
        block_index: usize,
        block_count: usize,
        hidden_states: &MlxArray,
        modulated_input: &MlxArray,
        prepared_step: &PreparedStep,
        chain_context: &BlockChainContext<'_>,
        attribution: &mut PerformanceAttribution,
    ) -> Result<super::blocks::ChainedBlockOutput, QwenImage21EngineError> {
        let next_scale = if block_index + 1 < block_count {
            &prepared_step.attention_one_plus_scale
        } else {
            &prepared_step.head_one_plus_scale
        };
        let attention_mode =
            Self::block_attention_mode(invariants, prefix_cache, mode, block_index);
        attribution.measure_operation(
            PerformanceOperation::ImageTransformerBlockGroupGraphConstruction,
            |_| {
                forward_chained_block(
                    runtime,
                    block_weights,
                    hidden_states,
                    modulated_input,
                    next_scale,
                    attention_mode,
                    chain_context,
                )
            },
        )
    }

    fn evaluate_block_group_if_boundary(
        runtime: &MlxRuntime,
        block_index: usize,
        block_count: usize,
        submission_interval: usize,
        hidden_states: &MlxArray,
        modulated_input: &MlxArray,
        attribution: &mut PerformanceAttribution,
    ) -> Result<(), QwenImage21EngineError> {
        let is_boundary = (block_index + 1).is_multiple_of(submission_interval);
        let is_last_block = block_index + 1 == block_count;
        if is_boundary && !is_last_block {
            attribution.measure_operation(
                PerformanceOperation::ImageTransformerBlockGroupSynchronizationWait,
                |_| runtime.evaluate_arrays(&[hidden_states, modulated_input]),
            )?;
        }
        Ok(())
    }

    fn finish_full_block_chain(
        runtime: &MlxRuntime,
        final_modulated: MlxArray,
        final_hidden: &MlxArray,
        saved_block0: Option<(MlxArray, MlxArray)>,
        extracted_kv: Option<Vec<(MlxArray, MlxArray)>>,
        current_sigma: f32,
    ) -> Result<BlockChainOutputs, QwenImage21EngineError> {
        let pending_anchor = match saved_block0 {
            Some((delta0, hidden1)) => Some(FirstBlockResidualCacheState::build_pending_anchor(
                runtime,
                delta0,
                &hidden1,
                final_hidden,
                current_sigma,
            )?),
            None => None,
        };
        let extracted_cache =
            extracted_kv.map(|per_block_prefix_kv| AstroImagePrefixKeyValueCache {
                per_block_prefix_kv,
            });
        Ok(BlockChainOutputs {
            final_modulated,
            extracted_cache,
            pending_anchor,
            was_cached_trunk: false,
        })
    }

    fn evaluate_block0_cache_hook(
        first_block_cache: &mut FirstBlockResidualCacheState,
        inputs: Block0HookInputs<'_>,
        saved_block0: &mut Option<(MlxArray, MlxArray)>,
    ) -> Result<Option<MlxArray>, QwenImage21EngineError> {
        if inputs.can_probe {
            let (maybe_approx_hidden32, block0_delta) = first_block_cache
                .probe_block0_and_try_reuse(
                    inputs.runtime,
                    inputs.initial_hidden,
                    inputs.hidden_after_block0,
                    inputs.modulated_after_block0,
                    inputs.current_sigma,
                )?;
            if let Some(approx_hidden_32) = maybe_approx_hidden32 {
                let approx_head_modulated = modulate_initial_layer_norm(
                    inputs.runtime,
                    &inputs.transformer.kernels,
                    &approx_hidden_32,
                    inputs.head_one_plus_scale,
                )?;
                return Ok(Some(approx_head_modulated));
            }
            if inputs.should_capture_anchor {
                *saved_block0 = Some((block0_delta, inputs.hidden_after_block0.retain()?));
            }
        } else if inputs.should_capture_anchor {
            let block0_delta = inputs
                .runtime
                .subtract(inputs.hidden_after_block0, inputs.initial_hidden)?;
            *saved_block0 = Some((block0_delta, inputs.hidden_after_block0.retain()?));
        }
        Ok(None)
    }

    fn build_chain_context<'step>(
        invariants: &'step PreparedSessionInvariants,
        transformer: &'step QwenImage21Transformer,
        prepared_step: &'step PreparedStep,
        mode: AstroImagePrefixKeyValueCacheMode,
    ) -> BlockChainContext<'step> {
        let (rope_cos_pairs, rope_sin_pairs) = match mode {
            AstroImagePrefixKeyValueCacheMode::Reuse => (
                invariants
                    .target_rope_cos_pairs
                    .as_ref()
                    .expect("Reuse mode requires target RoPE tables"),
                invariants
                    .target_rope_sin_pairs
                    .as_ref()
                    .expect("Reuse mode requires target RoPE tables"),
            ),
            AstroImagePrefixKeyValueCacheMode::Prefill
            | AstroImagePrefixKeyValueCacheMode::Extract => (
                &invariants.full_rope_cos_pairs,
                &invariants.full_rope_sin_pairs,
            ),
        };
        BlockChainContext {
            kernels: &transformer.kernels,
            attention_scale: invariants.attention_scale,
            rope_cos_pairs,
            rope_sin_pairs,
            attention_one_plus_scale: &prepared_step.attention_one_plus_scale,
            attention_gate: &prepared_step.attention_gate,
            feed_forward_one_plus_scale: &prepared_step.feed_forward_one_plus_scale,
            feed_forward_gate: &prepared_step.feed_forward_gate,
        }
    }

    fn block_attention_mode<'step>(
        invariants: &'step PreparedSessionInvariants,
        prefix_cache: Option<&'step AstroImagePrefixKeyValueCache>,
        mode: AstroImagePrefixKeyValueCacheMode,
        block_index: usize,
    ) -> BlockAttentionMode<'step> {
        match mode {
            AstroImagePrefixKeyValueCacheMode::Reuse => {
                let cache = prefix_cache.expect("Reuse mode requires a populated prefix cache");
                let (prefix_keys, prefix_values) = &cache.per_block_prefix_kv[block_index];
                BlockAttentionMode::ReusePrefix {
                    prefix_keys,
                    prefix_values,
                }
            }
            AstroImagePrefixKeyValueCacheMode::Extract => BlockAttentionMode::JointSequence {
                segments: &invariants.segments,
                segment_masks: &invariants.segment_masks,
                capture_prefix_len: Some(invariants.prefix_len),
            },
            AstroImagePrefixKeyValueCacheMode::Prefill => BlockAttentionMode::JointSequence {
                segments: &invariants.segments,
                segment_masks: &invariants.segment_masks,
                capture_prefix_len: None,
            },
        }
    }

    fn finalize_step_evaluation(
        &mut self,
        runtime: &MlxRuntime,
        transformer: &QwenImage21Transformer,
        primary_output: &MlxArray,
        include_extracted_prefix_cache: bool,
        (pending_anchor, was_cached_trunk): (Option<PendingAnchorArrays>, bool),
        attribution: &mut PerformanceAttribution,
    ) -> Result<(), QwenImage21EngineError> {
        let mut arrays = vec![primary_output];
        if include_extracted_prefix_cache
            && let Some(cache) = &self.astro_image_prefix_key_value_cache
        {
            for (prefix_k, prefix_v) in &cache.per_block_prefix_kv {
                arrays.push(prefix_k);
                arrays.push(prefix_v);
            }
        }
        if let Some(pending) = &pending_anchor {
            arrays.push(&pending.block0_delta);
            arrays.push(&pending.block0_mean_l1_scalar);
            arrays.push(&pending.trunk_residual);
        }
        attribution.measure_operation(
            PerformanceOperation::ImageTransformerBlockGroupSynchronizationWait,
            |_| runtime.evaluate_arrays(&arrays),
        )?;
        if !was_cached_trunk {
            self.first_block_cache.commit_full_step(pending_anchor)?;
        }
        transformer.record_cache_telemetry(self.first_block_cache.telemetry());
        self.step_index += 1;
        Ok(())
    }
}
