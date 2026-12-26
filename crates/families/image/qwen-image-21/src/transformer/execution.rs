//! The Qwen-Image-2.1 transformer owner: load once, forward with fused Metal
//! kernels, multi-block graph submission, and `astro_image_prefix_key_value_cache`
//! multi-step denoising sessions (#3536).

use std::fs::File;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use mlx_bridge::{MlxArray, MlxDtype};
use model_primitives::performance_attribution::{PerformanceAttribution, PerformanceOperation};
use runtime_integration::MlxRuntime;

use crate::QwenImage21EngineError;
use crate::rope::QwenImage21Rope;

use super::blocks::{
    BlockAttentionMode, BlockChainContext, LAYER_NORM_EPSILON, forward_single_block_standalone,
};
use super::denoising_session::QwenImage21DenoisingSession;
use super::first_block_cache::{FirstBlockCacheTelemetry, FirstBlockResidualCacheConfig};
use super::fused_kernels::QwenImage21DitKernels;
use super::preparation::{
    PreparedSessionInvariants, PreparedStep, QwenImage21TransformerRequest, prepare_joint_step,
    prepare_reuse_step, prepare_session_invariants,
};
use super::weights::QwenImage21TransformerWeights;

/// The reviewed artifact's block count (`num_layers`).
const BLOCK_COUNT: usize = 32;

/// Default number of DiT blocks submitted per MLX graph evaluation: submitting
/// all 32 blocks + output head as one graph eliminates 33 per-step host-GPU
/// pipeline drains while MLX's command-buffer byte budget streams sub-batches
/// back-to-back on the Metal queue without CPU stalls.
pub const DEFAULT_BLOCKS_PER_SUBMISSION: usize = BLOCK_COUNT;

pub struct QwenImage21Transformer {
    pub(super) weights: QwenImage21TransformerWeights,
    pub(super) rope: QwenImage21Rope,
    pub(super) kernels: QwenImage21DitKernels,
    pub(super) blocks_per_submission: AtomicUsize,
    first_block_cache_config: Mutex<FirstBlockResidualCacheConfig>,
    last_cache_telemetry: Arc<Mutex<FirstBlockCacheTelemetry>>,
}

impl QwenImage21Transformer {
    pub fn load(runtime: &MlxRuntime, weights_file: File) -> Result<Self, QwenImage21EngineError> {
        let mut attribution = PerformanceAttribution::disabled();
        Self::load_with_performance_attribution(runtime, weights_file, &mut attribution)
    }

    pub fn load_with_performance_attribution(
        runtime: &MlxRuntime,
        weights_file: File,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Self, QwenImage21EngineError> {
        let file_read_metrics = performance_attribution.positional_file_read_metrics();
        let tensors = performance_attribution.measure_operation(
            PerformanceOperation::ImageTransformerComponentMapping,
            |_| runtime.load_safetensors(weights_file, file_read_metrics),
        )?;
        let weights = performance_attribution.measure_operation(
            PerformanceOperation::ImageTransformerComponentLoading,
            |_| QwenImage21TransformerWeights::load(runtime, &tensors, BLOCK_COUNT),
        )?;
        let kernels = QwenImage21DitKernels::declare(runtime, LAYER_NORM_EPSILON)?;
        Ok(Self {
            weights,
            rope: QwenImage21Rope::default(),
            kernels,
            blocks_per_submission: AtomicUsize::new(DEFAULT_BLOCKS_PER_SUBMISSION),
            first_block_cache_config: Mutex::new(FirstBlockResidualCacheConfig::default_served()),
            last_cache_telemetry: Arc::new(Mutex::new(FirstBlockCacheTelemetry::default())),
        })
    }

    pub(super) fn record_cache_telemetry(&self, telemetry: FirstBlockCacheTelemetry) {
        *self
            .last_cache_telemetry
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = telemetry;
    }

    pub fn first_block_cache_telemetry_handle(&self) -> Arc<Mutex<FirstBlockCacheTelemetry>> {
        Arc::clone(&self.last_cache_telemetry)
    }

    #[must_use]
    pub fn with_first_block_cache_config(self, config: FirstBlockResidualCacheConfig) -> Self {
        self.set_first_block_cache_config(config);
        self
    }

    pub fn set_first_block_cache_config(&self, config: FirstBlockResidualCacheConfig) {
        *self
            .first_block_cache_config
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = config;
    }

    pub fn first_block_cache_config(&self) -> FirstBlockResidualCacheConfig {
        *self
            .first_block_cache_config
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Overrides the block-group evaluation cadence (for profiler comparisons).
    #[must_use]
    pub fn with_blocks_per_submission(self, blocks_per_submission: usize) -> Self {
        self.set_blocks_per_submission(blocks_per_submission);
        self
    }

    pub fn set_blocks_per_submission(&self, blocks_per_submission: usize) {
        self.blocks_per_submission
            .store(blocks_per_submission.max(1), Ordering::Relaxed);
    }

    pub(super) fn blocks_per_submission(&self) -> usize {
        self.blocks_per_submission.load(Ordering::Relaxed).max(1)
    }

    pub fn block_count(&self) -> usize {
        self.weights.block_count()
    }

    /// Precomputes step-invariant text projections, rotary tables, and masks for
    /// a multi-step denoising loop backed by `astro_image_prefix_key_value_cache`.
    pub fn start_denoising_session(
        &self,
        runtime: &MlxRuntime,
        text_embeddings: &MlxArray,
        vlm_image_mask: &[bool],
        img_shapes: &[(usize, usize)],
        activation_dtype: MlxDtype,
    ) -> Result<QwenImage21DenoisingSession, QwenImage21EngineError> {
        self.start_denoising_session_for_schedule(
            runtime,
            text_embeddings,
            vlm_image_mask,
            img_shapes,
            activation_dtype,
            1,
        )
    }

    /// Starts a multi-step denoising session configured for `total_steps` Euler steps.
    pub fn start_denoising_session_for_schedule(
        &self,
        runtime: &MlxRuntime,
        text_embeddings: &MlxArray,
        vlm_image_mask: &[bool],
        img_shapes: &[(usize, usize)],
        activation_dtype: MlxDtype,
        total_steps: usize,
    ) -> Result<QwenImage21DenoisingSession, QwenImage21EngineError> {
        let invariants = prepare_session_invariants(
            runtime,
            &self.weights,
            text_embeddings,
            vlm_image_mask,
            img_shapes,
            activation_dtype,
            &self.rope,
        )?;
        Ok(QwenImage21DenoisingSession::new(
            invariants,
            self.first_block_cache_config(),
            total_steps,
        ))
    }

    /// Runs one standalone denoising forward and returns the target-image slice
    /// `(batch, target_token_count, 64)`.
    pub fn forward(
        &self,
        runtime: &MlxRuntime,
        request: &QwenImage21TransformerRequest<'_>,
    ) -> Result<MlxArray, QwenImage21EngineError> {
        let mut attribution = PerformanceAttribution::disabled();
        self.forward_with_performance_attribution(runtime, request, &mut attribution)
    }

    pub fn forward_with_performance_attribution(
        &self,
        runtime: &MlxRuntime,
        request: &QwenImage21TransformerRequest<'_>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, QwenImage21EngineError> {
        let mut session = performance_attribution.measure_operation(
            PerformanceOperation::ImageTransformerBlockGroupGraphConstruction,
            |_| {
                self.start_denoising_session(
                    runtime,
                    request.text_embeddings,
                    request.vlm_image_mask,
                    request.img_shapes,
                    request.packed_latents.dtype(),
                )
            },
        )?;
        session.forward_step_with_attribution(
            runtime,
            self,
            request.packed_latents,
            request.timesteps,
            performance_attribution,
        )
    }

    /// Evaluates once-per-forward preparation tensors (and optional Step-0
    /// prefix KV for `use_reuse_mode = true`) so `mlx-performance-profiler` can
    /// time a single transformer block's unevaluated graph in isolation.
    pub fn prepare_single_block_profile(
        &self,
        runtime: &MlxRuntime,
        request: &QwenImage21TransformerRequest<'_>,
    ) -> Result<QwenImage21PreparedBlockProfile, QwenImage21EngineError> {
        self.prepare_single_block_profile_with_mode(runtime, request, false)
    }

    pub fn prepare_single_block_profile_with_mode(
        &self,
        runtime: &MlxRuntime,
        request: &QwenImage21TransformerRequest<'_>,
        use_reuse_mode: bool,
    ) -> Result<QwenImage21PreparedBlockProfile, QwenImage21EngineError> {
        let invariants = prepare_session_invariants(
            runtime,
            &self.weights,
            request.text_embeddings,
            request.vlm_image_mask,
            request.img_shapes,
            request.packed_latents.dtype(),
            &self.rope,
        )?;
        let (step, prefix_kv) = if use_reuse_mode && invariants.can_use_prefix_cache {
            let reuse_step = prepare_reuse_step(
                runtime,
                &self.weights,
                &invariants,
                request.packed_latents,
                request.timesteps,
            )?;
            let prefix_len = invariants.prefix_len as i32;
            let kv_shape = [invariants.batch as i32, 32, prefix_len, 128];
            let key_seed = runtime.random_key(3536)?;
            let prefix_k = runtime.random_normal(
                &kv_shape,
                request.packed_latents.dtype(),
                0.0,
                0.5,
                &key_seed,
            )?;
            let prefix_v = runtime.random_normal(
                &kv_shape,
                request.packed_latents.dtype(),
                0.0,
                0.5,
                &key_seed,
            )?;
            runtime.evaluate_arrays(&[&prefix_k, &prefix_v])?;
            (reuse_step, Some((prefix_k, prefix_v)))
        } else {
            (
                prepare_joint_step(
                    runtime,
                    &self.weights,
                    &invariants,
                    request.packed_latents,
                    request.timesteps,
                )?,
                None,
            )
        };
        runtime.evaluate_arrays(&[
            &step.hidden_states,
            &step.attention_one_plus_scale,
            &step.attention_gate,
            &step.feed_forward_one_plus_scale,
            &step.feed_forward_gate,
            &step.head_one_plus_scale,
        ])?;
        Ok(QwenImage21PreparedBlockProfile {
            invariants,
            step,
            prefix_kv,
        })
    }

    /// Builds one unevaluated block graph from [`Self::prepare_single_block_profile`]
    /// for kernel-level roofline inspection with `mlx-performance-profiler`.
    pub fn build_single_block_graph(
        &self,
        runtime: &MlxRuntime,
        prepared_profile: &QwenImage21PreparedBlockProfile,
        block_index: usize,
    ) -> Result<MlxArray, QwenImage21EngineError> {
        let block_weights = self.weights.blocks.get(block_index).ok_or_else(|| {
            QwenImage21EngineError::InvalidInput {
                description: format!(
                    "block index {block_index} exceeds transformer block count {}",
                    self.weights.blocks.len()
                ),
            }
        })?;
        let (rope_cos_pairs, rope_sin_pairs, mode) = match &prepared_profile.prefix_kv {
            Some((prefix_keys, prefix_values)) => (
                prepared_profile
                    .invariants
                    .target_rope_cos_pairs
                    .as_ref()
                    .expect("Reuse block profile requires target RoPE"),
                prepared_profile
                    .invariants
                    .target_rope_sin_pairs
                    .as_ref()
                    .expect("Reuse block profile requires target RoPE"),
                BlockAttentionMode::ReusePrefix {
                    prefix_keys,
                    prefix_values,
                },
            ),
            None => (
                &prepared_profile.invariants.full_rope_cos_pairs,
                &prepared_profile.invariants.full_rope_sin_pairs,
                BlockAttentionMode::JointSequence {
                    segments: &prepared_profile.invariants.segments,
                    segment_masks: &prepared_profile.invariants.segment_masks,
                    capture_prefix_len: None,
                },
            ),
        };
        let context = BlockChainContext {
            kernels: &self.kernels,
            attention_scale: prepared_profile.invariants.attention_scale,
            rope_cos_pairs,
            rope_sin_pairs,
            attention_one_plus_scale: &prepared_profile.step.attention_one_plus_scale,
            attention_gate: &prepared_profile.step.attention_gate,
            feed_forward_one_plus_scale: &prepared_profile.step.feed_forward_one_plus_scale,
            feed_forward_gate: &prepared_profile.step.feed_forward_gate,
        };
        forward_single_block_standalone(
            runtime,
            block_weights,
            &prepared_profile.step.hidden_states,
            mode,
            &context,
        )
    }
}

/// Pre-evaluated forward preparation inputs used to isolate one transformer
/// block in `mlx-performance-profiler`.
pub struct QwenImage21PreparedBlockProfile {
    invariants: PreparedSessionInvariants,
    step: PreparedStep,
    prefix_kv: Option<(MlxArray, MlxArray)>,
}
