//! Owner-thread inference engine for the isolated `prism-ternary` family.

#[cfg(feature = "direct-mlx")]
use std::path::PathBuf;

use engine_core::inference_engine::{
    EngineGenerationStart, EngineLoadResult, GeneratedToken, GenerationFinalization,
    InferenceEngineError, MlxInferenceExecution,
};
use engine_core::memory::telemetry::MlxMemoryLimitAdjustment;
use engine_core::mlx_inference_engine::MlxInferenceEngine;
use ipc_protocol::RequestId;
use text_generation::TextInferenceRequest;

#[cfg(feature = "direct-mlx")]
use crate::artifact::PrismTernaryArtifactValidator;
#[cfg(feature = "direct-mlx")]
use crate::forward::PrismTernaryModel;
#[cfg(feature = "direct-mlx")]
use model_primitives::PerformanceAttribution;
#[cfg(feature = "direct-mlx")]
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
#[cfg(feature = "direct-mlx")]
use text_generation::RequestDecoderStateStack;

/// Engine handle held by `model-serving`.
pub type PrismTernaryTextEngine = MlxInferenceEngine<PrismTernaryInferenceExecution>;

#[cfg(feature = "direct-mlx")]
struct ActiveRequest {
    request_id: RequestId,
    pending_tokens: Vec<u32>,
    position_offset: u32,
    generated_count: u32,
    max_output_tokens: u32,
    decoder_state: RequestDecoderStateStack,
}

/// Synchronous MLX owner-thread execution state for `prism-ternary`.
pub struct PrismTernaryInferenceExecution {
    #[cfg(feature = "direct-mlx")]
    model_directory: PathBuf,
    #[cfg(feature = "direct-mlx")]
    active_memory_limit_bytes: usize,
    #[cfg(feature = "direct-mlx")]
    mlx_buffer_cache_limit_bytes: usize,
    #[cfg(feature = "direct-mlx")]
    max_output_tokens: u32,
    #[cfg(feature = "direct-mlx")]
    chunk_size_tokens: usize,
    #[cfg(feature = "direct-mlx")]
    model: Option<PrismTernaryModel>,
    #[cfg(feature = "direct-mlx")]
    active_request: Option<ActiveRequest>,
}

impl PrismTernaryInferenceExecution {
    #[cfg(feature = "direct-mlx")]
    #[must_use]
    pub fn new(
        model_directory: PathBuf,
        active_memory_limit_bytes: usize,
        mlx_buffer_cache_limit_bytes: usize,
        max_output_tokens: u32,
        chunk_size_tokens: usize,
    ) -> Self {
        Self {
            model_directory,
            active_memory_limit_bytes,
            mlx_buffer_cache_limit_bytes,
            max_output_tokens,
            chunk_size_tokens: chunk_size_tokens.max(1),
            model: None,
            active_request: None,
        }
    }

    #[cfg(not(feature = "direct-mlx"))]
    #[must_use]
    pub fn unavailable() -> Self {
        Self {}
    }
}

impl MlxInferenceExecution for PrismTernaryInferenceExecution {
    type Request = TextInferenceRequest;

    #[cfg(feature = "direct-mlx")]
    fn load(&mut self) -> Result<EngineLoadResult, InferenceEngineError> {
        let limits = MlxMemoryLimits::new(
            self.active_memory_limit_bytes,
            self.mlx_buffer_cache_limit_bytes,
        )
        .map_err(|err| InferenceEngineError::Fatal {
            reason: err.to_string(),
        })?;
        let runtime =
            MlxRuntime::initialize(limits).map_err(|err| InferenceEngineError::Fatal {
                reason: err.to_string(),
            })?;
        let mut artifact = PrismTernaryArtifactValidator::new()
            .validate(&self.model_directory, self.max_output_tokens)
            .map_err(|err| InferenceEngineError::Fatal {
                reason: err.public_failure_reason(),
            })?;
        let mut attribution = PerformanceAttribution::disabled();
        let should_bind_vision = artifact.supports_image_input();
        let model = PrismTernaryModel::load_from_artifact(
            runtime,
            &mut artifact,
            should_bind_vision,
            256,
            &mut attribution,
        )
        .map_err(|err| InferenceEngineError::Fatal {
            reason: err.to_string(),
        })?;
        self.model = Some(model);
        Ok(EngineLoadResult::new())
    }

    #[cfg(not(feature = "direct-mlx"))]
    fn load(&mut self) -> Result<EngineLoadResult, InferenceEngineError> {
        Err(InferenceEngineError::Fatal {
            reason: "prism-ternary was built without the direct-mlx feature".to_owned(),
        })
    }

    #[cfg(feature = "direct-mlx")]
    fn start_generation(
        &mut self,
        request: Self::Request,
    ) -> Result<EngineGenerationStart, InferenceEngineError> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| InferenceEngineError::Fatal {
                reason: "prism-ternary model is not loaded".to_owned(),
            })?;
        let decoder_state =
            model
                .empty_decoder_state(256)
                .map_err(|err| InferenceEngineError::Fatal {
                    reason: err.to_string(),
                })?;
        self.active_request = Some(ActiveRequest {
            request_id: request.request_id(),
            pending_tokens: request.input_token_ids().to_vec(),
            position_offset: 0,
            generated_count: 0,
            max_output_tokens: u32::from(request.max_output_tokens()),
            decoder_state,
        });
        Ok(EngineGenerationStart::new(0))
    }

    #[cfg(not(feature = "direct-mlx"))]
    fn start_generation(
        &mut self,
        _request: Self::Request,
    ) -> Result<EngineGenerationStart, InferenceEngineError> {
        Err(InferenceEngineError::Fatal {
            reason: "prism-ternary was built without the direct-mlx feature".to_owned(),
        })
    }

    #[cfg(feature = "direct-mlx")]
    fn decode_next_token(
        &mut self,
        request_id: RequestId,
    ) -> Result<GeneratedToken, InferenceEngineError> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| InferenceEngineError::Fatal {
                reason: "prism-ternary model is not loaded".to_owned(),
            })?;
        let active = self
            .active_request
            .as_mut()
            .filter(|req| req.request_id == request_id)
            .ok_or_else(|| InferenceEngineError::Fatal {
                reason: "prism-ternary request id is not active".to_owned(),
            })?;
        if active.pending_tokens.len() > 1 {
            let chunk_len = active.pending_tokens.len().min(self.chunk_size_tokens);
            let chunk: Vec<u32> = active.pending_tokens.drain(..chunk_len).collect();
            let _ = model
                .forward_chunk(&chunk, active.position_offset, &mut active.decoder_state)
                .map_err(|err| InferenceEngineError::Fatal {
                    reason: err.to_string(),
                })?;
            active.position_offset += chunk_len as u32;
            return Ok(GeneratedToken::PrefillProgress {
                processed_token_count: chunk_len as u32,
                elapsed_millis: 0,
                forward_prefill_chunk_elapsed_millis: 0,
                completed_prefill_chunk_tokens: chunk_len as u32,
                mlx_memory_telemetry: None,
                expert_residency_telemetry: None,
                expert_memory_mode: None,
                prompt_work_reuse: ipc_protocol::WorkerPromptWorkReuse::default(),
                astro_ssd_prompt_cache_diagnostics: None,
                neural_engine_chunk: None,
                prompt_layer_progress: None,
            });
        }
        let step_tokens: Vec<u32> = std::mem::take(&mut active.pending_tokens);
        let logits = model
            .forward_chunk(
                &step_tokens,
                active.position_offset,
                &mut active.decoder_state,
            )
            .map_err(|err| InferenceEngineError::Fatal {
                reason: err.to_string(),
            })?;
        active.position_offset += step_tokens.len() as u32;
        let next_token_id = model
            .runtime
            .argmax_axis(&logits, -1)
            .and_then(|array| array.to_vec_u32())
            .map_err(|err| InferenceEngineError::Fatal {
                reason: err.to_string(),
            })?
            .into_iter()
            .next()
            .unwrap_or(0);
        active.generated_count += 1;
        active.pending_tokens.push(next_token_id);
        let is_done = active.generated_count >= active.max_output_tokens;
        Ok(GeneratedToken::TokenId {
            token_id: next_token_id,
            is_reasoning_token: false,
            expert_memory_mode: None,
            mlx_memory_telemetry: None,
            first_decode_forward_elapsed_millis: None,
            generation_finalization: is_done
                .then(|| Box::new(GenerationFinalization::new(None, None, None))),
        })
    }

    #[cfg(not(feature = "direct-mlx"))]
    fn decode_next_token(
        &mut self,
        _request_id: RequestId,
    ) -> Result<GeneratedToken, InferenceEngineError> {
        Err(InferenceEngineError::Fatal {
            reason: "prism-ternary was built without the direct-mlx feature".to_owned(),
        })
    }

    #[cfg(feature = "direct-mlx")]
    fn inject_input_tokens(
        &mut self,
        request_id: RequestId,
        input_token_ids: Vec<u32>,
    ) -> Result<(), InferenceEngineError> {
        if let Some(active) = self
            .active_request
            .as_mut()
            .filter(|req| req.request_id == request_id)
        {
            active.pending_tokens.extend(input_token_ids);
        }
        Ok(())
    }

    #[cfg(not(feature = "direct-mlx"))]
    fn inject_input_tokens(
        &mut self,
        _request_id: RequestId,
        _input_token_ids: Vec<u32>,
    ) -> Result<(), InferenceEngineError> {
        Ok(())
    }

    #[cfg(feature = "direct-mlx")]
    fn cancel_generation(
        &mut self,
        request_id: RequestId,
    ) -> Result<GenerationFinalization, InferenceEngineError> {
        if self
            .active_request
            .as_ref()
            .is_some_and(|req| req.request_id == request_id)
        {
            self.active_request = None;
        }
        Ok(GenerationFinalization::new(None, None, None))
    }

    #[cfg(not(feature = "direct-mlx"))]
    fn cancel_generation(
        &mut self,
        _request_id: RequestId,
    ) -> Result<GenerationFinalization, InferenceEngineError> {
        Ok(GenerationFinalization::new(None, None, None))
    }

    #[cfg(feature = "direct-mlx")]
    fn update_mlx_memory_limit(
        &mut self,
        requested_mlx_memory_ceiling_bytes: u64,
    ) -> Result<MlxMemoryLimitAdjustment, InferenceEngineError> {
        self.active_memory_limit_bytes = requested_mlx_memory_ceiling_bytes as usize;
        Ok(MlxMemoryLimitAdjustment::resident(
            requested_mlx_memory_ceiling_bytes,
            self.mlx_buffer_cache_limit_bytes as u64,
            0,
            None,
        ))
    }

    #[cfg(not(feature = "direct-mlx"))]
    fn update_mlx_memory_limit(
        &mut self,
        requested_mlx_memory_ceiling_bytes: u64,
    ) -> Result<MlxMemoryLimitAdjustment, InferenceEngineError> {
        Ok(MlxMemoryLimitAdjustment::resident(
            requested_mlx_memory_ceiling_bytes,
            0,
            0,
            None,
        ))
    }
}
