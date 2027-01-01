//! Minimal owner-thread `MlxInferenceExecution` shell shared by isolated
//! resident text families (`qwen35-dense` and `prism-ternary`).

#[cfg(feature = "direct-mlx")]
use std::path::{Path, PathBuf};

use engine_core::inference_engine::{
    EngineGenerationStart, EngineLoadResult, GeneratedToken, GenerationFinalization,
    InferenceEngineError, MlxInferenceExecution,
};
use engine_core::memory::telemetry::MlxMemoryLimitAdjustment;
use ipc_protocol::RequestId;

#[cfg(feature = "direct-mlx")]
use crate::decoder_state::RequestDecoderStateStack;
#[cfg(feature = "direct-mlx")]
use crate::execution_error::TextExecutionError;
use crate::request::TextInferenceRequest;
#[cfg(feature = "direct-mlx")]
use mlx_bridge::MlxArray;
#[cfg(feature = "direct-mlx")]
use runtime_integration::{MlxMemoryLimits, MlxRuntime};

/// Family-specific hooks for [`DirectMlxInferenceExecution`].
#[cfg(feature = "direct-mlx")]
pub trait DirectMlxServingBackend: Send + 'static {
    type Model;
    const FAMILY_LABEL: &'static str;

    fn load_model(
        &self,
        runtime: MlxRuntime,
        model_directory: &Path,
        max_output_tokens: u32,
    ) -> Result<Self::Model, InferenceEngineError>;

    fn runtime(model: &Self::Model) -> &MlxRuntime;

    fn empty_decoder_state(
        model: &Self::Model,
        kv_growth_tokens: i32,
    ) -> Result<RequestDecoderStateStack, TextExecutionError>;

    fn forward_chunk(
        model: &Self::Model,
        token_ids: &[u32],
        position_offset: u32,
        decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<MlxArray, TextExecutionError>;
}

#[cfg(feature = "direct-mlx")]
struct ActiveDirectMlxRequest {
    request_id: RequestId,
    pending_tokens: Vec<u32>,
    position_offset: u32,
    generated_count: u32,
    max_output_tokens: u32,
    decoder_state: RequestDecoderStateStack,
}

/// Synchronous MLX owner-thread execution state parameterized by a family's
/// [`DirectMlxServingBackend`].
#[cfg(feature = "direct-mlx")]
pub struct DirectMlxInferenceExecution<B: DirectMlxServingBackend> {
    backend: B,
    model_directory: PathBuf,
    active_memory_limit_bytes: usize,
    mlx_buffer_cache_limit_bytes: usize,
    max_output_tokens: u32,
    chunk_size_tokens: usize,
    model: Option<B::Model>,
    active_request: Option<ActiveDirectMlxRequest>,
}

#[cfg(feature = "direct-mlx")]
impl<B: DirectMlxServingBackend> DirectMlxInferenceExecution<B> {
    #[must_use]
    pub fn new(
        backend: B,
        model_directory: PathBuf,
        active_memory_limit_bytes: usize,
        mlx_buffer_cache_limit_bytes: usize,
        max_output_tokens: u32,
        chunk_size_tokens: usize,
    ) -> Self {
        Self {
            backend,
            model_directory,
            active_memory_limit_bytes,
            mlx_buffer_cache_limit_bytes,
            max_output_tokens,
            chunk_size_tokens: chunk_size_tokens.max(1),
            model: None,
            active_request: None,
        }
    }
}

#[cfg(feature = "direct-mlx")]
impl<B: DirectMlxServingBackend> MlxInferenceExecution for DirectMlxInferenceExecution<B> {
    type Request = TextInferenceRequest;

    fn load(&mut self) -> Result<EngineLoadResult, InferenceEngineError> {
        let limits = MlxMemoryLimits::new(
            self.active_memory_limit_bytes,
            self.mlx_buffer_cache_limit_bytes,
        )
        .map_err(fatal_display)?;
        let runtime = MlxRuntime::initialize(limits).map_err(fatal_display)?;
        let model =
            self.backend
                .load_model(runtime, &self.model_directory, self.max_output_tokens)?;
        self.model = Some(model);
        Ok(EngineLoadResult::new())
    }

    fn start_generation(
        &mut self,
        request: Self::Request,
    ) -> Result<EngineGenerationStart, InferenceEngineError> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| InferenceEngineError::Fatal {
                reason: format!("{} model is not loaded", B::FAMILY_LABEL),
            })?;
        let decoder_state = B::empty_decoder_state(model, 256).map_err(fatal_display)?;
        self.active_request = Some(ActiveDirectMlxRequest {
            request_id: request.request_id(),
            pending_tokens: request.input_token_ids().to_vec(),
            position_offset: 0,
            generated_count: 0,
            max_output_tokens: u32::from(request.max_output_tokens()),
            decoder_state,
        });
        Ok(EngineGenerationStart::new(0))
    }

    fn decode_next_token(
        &mut self,
        request_id: RequestId,
    ) -> Result<GeneratedToken, InferenceEngineError> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| InferenceEngineError::Fatal {
                reason: format!("{} model is not loaded", B::FAMILY_LABEL),
            })?;
        let active = self
            .active_request
            .as_mut()
            .filter(|req| req.request_id == request_id)
            .ok_or_else(|| InferenceEngineError::Fatal {
                reason: format!("{} request id is not active", B::FAMILY_LABEL),
            })?;
        if active.pending_tokens.len() > 1 {
            let chunk_len = active.pending_tokens.len().min(self.chunk_size_tokens);
            let chunk: Vec<u32> = active.pending_tokens.drain(..chunk_len).collect();
            let _ = B::forward_chunk(
                model,
                &chunk,
                active.position_offset,
                &mut active.decoder_state,
            )
            .map_err(fatal_display)?;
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
        let logits = B::forward_chunk(
            model,
            &step_tokens,
            active.position_offset,
            &mut active.decoder_state,
        )
        .map_err(fatal_display)?;
        active.position_offset += step_tokens.len() as u32;
        let next_token_id = B::runtime(model)
            .argmax_axis(&logits, -1)
            .and_then(|array| array.to_vec_u32())
            .map_err(fatal_display)?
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

    fn update_mlx_memory_limit(
        &mut self,
        requested_mlx_memory_ceiling_bytes: u64,
    ) -> Result<MlxMemoryLimitAdjustment, InferenceEngineError> {
        self.active_memory_limit_bytes = requested_mlx_memory_ceiling_bytes as usize;
        Ok(MlxMemoryLimitAdjustment::resident(
            requested_mlx_memory_ceiling_bytes,
            0,
            0,
            None,
        ))
    }
}

/// Fallback execution state used when a family crate is compiled without the
/// `direct-mlx` feature. Always compiled so workspace feature unification
/// cannot hide it from macro callers built without `direct-mlx`.
pub struct UnavailableInferenceExecution {
    family_label: &'static str,
}

impl UnavailableInferenceExecution {
    #[must_use]
    pub const fn new(family_label: &'static str) -> Self {
        Self { family_label }
    }
}

impl MlxInferenceExecution for UnavailableInferenceExecution {
    type Request = TextInferenceRequest;

    fn load(&mut self) -> Result<EngineLoadResult, InferenceEngineError> {
        Err(InferenceEngineError::Fatal {
            reason: format!(
                "{} was built without the direct-mlx feature",
                self.family_label
            ),
        })
    }

    fn start_generation(
        &mut self,
        _request: Self::Request,
    ) -> Result<EngineGenerationStart, InferenceEngineError> {
        Err(InferenceEngineError::Fatal {
            reason: format!(
                "{} was built without the direct-mlx feature",
                self.family_label
            ),
        })
    }

    fn decode_next_token(
        &mut self,
        _request_id: RequestId,
    ) -> Result<GeneratedToken, InferenceEngineError> {
        Err(InferenceEngineError::Fatal {
            reason: format!(
                "{} was built without the direct-mlx feature",
                self.family_label
            ),
        })
    }

    fn inject_input_tokens(
        &mut self,
        _request_id: RequestId,
        _input_token_ids: Vec<u32>,
    ) -> Result<(), InferenceEngineError> {
        Ok(())
    }

    fn cancel_generation(
        &mut self,
        _request_id: RequestId,
    ) -> Result<GenerationFinalization, InferenceEngineError> {
        Ok(GenerationFinalization::new(None, None, None))
    }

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

#[cfg(feature = "direct-mlx")]
fn fatal_display(error: impl std::fmt::Display) -> InferenceEngineError {
    InferenceEngineError::Fatal {
        reason: error.to_string(),
    }
}

/// Starts a `direct-mlx` engine (or its unavailable stub) from common worker
/// startup parameters so family startup functions share one construction path.
#[cfg(feature = "direct-mlx")]
pub fn start_serving_engine<E, F>(
    chat_start: crate::TextChatStartCommon,
    build_direct_mlx: F,
) -> Result<engine_core::mlx_inference_engine::MlxInferenceEngine<E>, InferenceEngineError>
where
    E: MlxInferenceExecution<Request = TextInferenceRequest> + 'static,
    F: FnOnce(std::path::PathBuf, usize, usize, u32, usize) -> E + Send + 'static,
{
    let model_directory = chat_start.model_directory;
    let active_memory_limit_bytes = chat_start.active_memory_limit_bytes;
    let mlx_buffer_cache_limit_bytes = chat_start.mlx_buffer_cache_limit_bytes;
    let max_output_tokens = chat_start.maximum_output_tokens;
    let chunk_size_tokens = chat_start
        .chunking
        .prompt_processing_chunk_size_tokens
        .unwrap_or(512) as usize;
    engine_core::mlx_inference_engine::MlxInferenceEngine::new(move || {
        build_direct_mlx(
            model_directory,
            active_memory_limit_bytes,
            mlx_buffer_cache_limit_bytes,
            max_output_tokens,
            chunk_size_tokens,
        )
    })
}

pub fn start_unavailable_serving_engine(
    _chat_start: crate::TextChatStartCommon,
    family_label: &'static str,
) -> Result<
    engine_core::mlx_inference_engine::MlxInferenceEngine<UnavailableInferenceExecution>,
    InferenceEngineError,
> {
    engine_core::mlx_inference_engine::MlxInferenceEngine::new(move || {
        UnavailableInferenceExecution::new(family_label)
    })
}

/// Defines a family's `*ChatStart` alias, `*ChatStartup` struct,
/// `*StartupError` enum, and `start_*_chat` entry point.
#[macro_export]
macro_rules! define_chat_startup_shell {
    (
        $chat_start:ident, $startup:ident, $start_fn:ident,
        $processor:ty, $tok_err:ty, $engine:ty,
        $validator:path, $art_err:ty, $error:ident,
        $label:literal, $ctor:path,
        |$artifact:ident, $cs:ident| $proc_body:block
    ) => {
        pub type $chat_start = $crate::TextChatStartCommon;

        pub struct $startup {
            pub generation_processor: $processor,
            pub inference_engine: $engine,
        }

        #[derive(Debug, thiserror::Error)]
        pub enum $error {
            #[error("{label} artifact is invalid: {0}", label = $label)]
            Artifact(#[from] $art_err),
            #[error("{label} tokenizer cannot be used: {0}", label = $label)]
            Tokenizer(#[from] $tok_err),
            #[error("{label} model is missing tokenizer.json", label = $label)]
            MissingTokenizer,
            #[error("{label} owner thread could not start: {0}", label = $label)]
            Engine(#[from] engine_core::InferenceEngineError),
        }

        pub fn $start_fn($cs: $chat_start) -> Result<$startup, $error> {
            let $artifact =
                <$validator>::new().validate(&$cs.model_directory, $cs.maximum_output_tokens)?;
            let generation_processor = $proc_body?;
            #[cfg(feature = "direct-mlx")]
            let inference_engine = $crate::serving_shell::start_serving_engine($cs, $ctor)?;
            #[cfg(not(feature = "direct-mlx"))]
            let inference_engine =
                $crate::serving_shell::start_unavailable_serving_engine($cs, $label)?;
            Ok($startup {
                generation_processor,
                inference_engine,
            })
        }
    };
}

/// Defines the owner-thread engine type alias, backend trait implementation,
/// execution alias, and constructor for an isolated resident text family.
#[macro_export]
macro_rules! define_direct_mlx_engine {
    (
        engine = $engine_ty:ident,
        execution = $exec_ty:ident,
        backend = $backend_ty:ident,
        constructor = $ctor:ident,
        label = $label:literal,
        model = $model_ty:path,
        validator = $validator_ty:path,
        load_model = |$rt:ident, $art:ident, $dir:ident, $vis:ident, $attr:ident| $load_expr:expr
    ) => {
        pub type $engine_ty = engine_core::mlx_inference_engine::MlxInferenceEngine<$exec_ty>;

        #[cfg(feature = "direct-mlx")]
        pub struct $backend_ty;

        #[cfg(feature = "direct-mlx")]
        impl $crate::serving_shell::DirectMlxServingBackend for $backend_ty {
            type Model = $model_ty;
            const FAMILY_LABEL: &'static str = $label;

            fn load_model(
                &self,
                $rt: runtime_integration::MlxRuntime,
                $dir: &std::path::Path,
                max_output_tokens: u32,
            ) -> Result<Self::Model, engine_core::inference_engine::InferenceEngineError> {
                let mut $art = <$validator_ty>::new()
                    .validate($dir, max_output_tokens)
                    .map_err(|err| engine_core::inference_engine::InferenceEngineError::Fatal {
                        reason: err.public_failure_reason(),
                    })?;
                let mut $attr = model_primitives::PerformanceAttribution::disabled();
                let $vis = $art.supports_image_input();
                $load_expr.map_err(|err| {
                    engine_core::inference_engine::InferenceEngineError::Fatal {
                        reason: err.to_string(),
                    }
                })
            }

            fn runtime(model: &Self::Model) -> &runtime_integration::MlxRuntime {
                &model.runtime
            }

            fn empty_decoder_state(
                model: &Self::Model,
                kv_growth_tokens: i32,
            ) -> Result<$crate::RequestDecoderStateStack, $crate::execution_error::TextExecutionError>
            {
                model.empty_decoder_state(kv_growth_tokens)
            }

            fn forward_chunk(
                model: &Self::Model,
                token_ids: &[u32],
                position_offset: u32,
                decoder_state: &mut $crate::RequestDecoderStateStack,
            ) -> Result<mlx_bridge::MlxArray, $crate::execution_error::TextExecutionError> {
                model.forward_chunk(token_ids, position_offset, decoder_state)
            }
        }

        #[cfg(feature = "direct-mlx")]
        pub type $exec_ty = $crate::serving_shell::DirectMlxInferenceExecution<$backend_ty>;

        #[cfg(not(feature = "direct-mlx"))]
        pub type $exec_ty = $crate::serving_shell::UnavailableInferenceExecution;

        #[cfg(feature = "direct-mlx")]
        #[must_use]
        pub fn $ctor(
            model_directory: std::path::PathBuf,
            active_memory_limit_bytes: usize,
            mlx_buffer_cache_limit_bytes: usize,
            max_output_tokens: u32,
            chunk_size_tokens: usize,
        ) -> $exec_ty {
            $crate::serving_shell::DirectMlxInferenceExecution::new(
                $backend_ty,
                model_directory,
                active_memory_limit_bytes,
                mlx_buffer_cache_limit_bytes,
                max_output_tokens,
                chunk_size_tokens,
            )
        }

        #[cfg(not(feature = "direct-mlx"))]
        #[must_use]
        pub const fn $ctor() -> $exec_ty {
            $crate::serving_shell::UnavailableInferenceExecution::new($label)
        }
    };
}
