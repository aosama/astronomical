//! The Qwen-Image-2.1 text encoder owner: load once, encode in one submitted
//! MLX graph over gathered prompt embeddings (#3536).

use std::fs::File;

use mlx_bridge::{MlxArray, MlxCompiledSwiGlu, MlxDtype};
use model_primitives::performance_attribution::{PerformanceAttribution, PerformanceOperation};
use runtime_integration::MlxRuntime;

use crate::QwenImage21EngineError;
use crate::mlx_math;

use super::blocks::{self, EncoderBlockContext};
use super::weights::{HEAD_WIDTH, LAYER_COUNT, QwenImage21TextEncoderWeights};

pub struct QwenImage21TextEncoder {
    weights: QwenImage21TextEncoderWeights,
    compiled_swiglu: MlxCompiledSwiGlu,
}

impl QwenImage21TextEncoder {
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
        let tensors = performance_attribution
            .measure_operation(PerformanceOperation::ImageTextComponentMapping, |_| {
                runtime.load_safetensors(weights_file, file_read_metrics)
            })?;
        let weights = performance_attribution
            .measure_operation(PerformanceOperation::ImageTextComponentLoading, |_| {
                QwenImage21TextEncoderWeights::load(&tensors, LAYER_COUNT)
            })?;
        let compiled_swiglu = MlxCompiledSwiGlu::new()?;
        Ok(Self {
            weights,
            compiled_swiglu,
        })
    }

    pub fn layer_count(&self) -> usize {
        self.weights.layers().len()
    }

    /// Encodes one prompt's token ids into hidden states `(1, tokens, 4096)` in BF16.
    pub fn encode(
        &self,
        runtime: &MlxRuntime,
        token_ids: &[u32],
    ) -> Result<MlxArray, QwenImage21EngineError> {
        let mut attribution = PerformanceAttribution::disabled();
        self.encode_with_performance_attribution(runtime, token_ids, &mut attribution)
    }

    pub fn encode_with_performance_attribution(
        &self,
        runtime: &MlxRuntime,
        token_ids: &[u32],
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, QwenImage21EngineError> {
        let context = EncoderBlockContext {
            attention_scale: mlx_math::attention_scale(HEAD_WIDTH)?,
            compiled_swiglu: &self.compiled_swiglu,
        };
        let last_layer_output = performance_attribution.measure_operation(
            PerformanceOperation::ImageQwenLayerGraphConstruction,
            |_| {
                let mut hidden_states = self.weights.embedding().forward(runtime, token_ids)?;
                for layer_weights in self.weights.layers() {
                    hidden_states =
                        blocks::forward_layer(runtime, layer_weights, &hidden_states, &context)?;
                }
                // The reference deliberately bypasses the final RMSNorm because the
                // denoising transformer was trained on pre-norm last-layer hidden states.
                Ok::<MlxArray, QwenImage21EngineError>(
                    runtime.astype(&hidden_states, MlxDtype::BFloat16)?,
                )
            },
        )?;
        performance_attribution.measure_operation(
            PerformanceOperation::ImageQwenLayerSynchronizationWait,
            |_| last_layer_output.evaluate(),
        )?;
        Ok(last_layer_output)
    }
}
