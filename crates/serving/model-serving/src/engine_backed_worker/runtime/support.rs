//! Active request state, timing helpers, and typed runtime failures for the engine-backed worker.

use std::time::Instant;

use ipc_protocol::{
    ChatGenerationCommand, ExpertMemoryMode, ProtocolError, RequestId,
    WorkerAstroSsdPromptCacheRequestDiagnostics, WorkerPromptWorkReuse,
};
use thiserror::Error;

use crate::InferenceEngineError;
pub use crate::engine_backed_worker::worker_engines::{ModelFactory, ModelFactoryRuntime};

pub(crate) enum ActiveWorkerRequest<RequestOutput> {
    Autoregressive(
        Box<
            crate::engine_backed_worker::generation::multi_slot::ActiveAutoregressiveSlots<
                RequestOutput,
            >,
        >,
    ),
    Image(ActiveImageGeneration),
    Speech(crate::engine_backed_worker::speech::ActiveSpeechGeneration),
    Transcription(crate::engine_backed_worker::transcription::ActiveTranscriptionRequest),
    DecisionTraining(ActiveTimedRequest),
}

/// Request identifier and start instant tracked by a stepped helper request
/// (decision training or transcription) across worker-loop turns.
pub(crate) struct ActiveTimedRequest {
    pub(crate) request_id: RequestId,
    started_at: Instant,
}

impl ActiveTimedRequest {
    pub(crate) fn starting_at(request_id: RequestId, started_at: Instant) -> Self {
        Self {
            request_id,
            started_at,
        }
    }

    pub(crate) fn elapsed_millis(&self) -> u64 {
        elapsed_millis_since(self.started_at)
    }
}

pub(crate) struct ActiveImageGeneration {
    pub(crate) request_id: RequestId,
    pub(crate) total_steps: u16,
    started_at: Instant,
    performance_attribution_enabled: bool,
}

impl ActiveImageGeneration {
    pub(crate) fn new(
        request_id: RequestId,
        total_steps: u16,
        performance_attribution_enabled: bool,
    ) -> Self {
        if performance_attribution_enabled {
            tracing::info!(
                operation = "image_generation",
                phase = "start",
                request_id = request_id.value(),
                "performance attribution operation started"
            );
        }
        Self {
            request_id,
            total_steps,
            started_at: Instant::now(),
            performance_attribution_enabled,
        }
    }

    pub(crate) fn elapsed_millis(&self) -> u64 {
        elapsed_millis_since(self.started_at)
    }
}

impl Drop for ActiveImageGeneration {
    fn drop(&mut self) {
        if self.performance_attribution_enabled {
            tracing::info!(
                operation = "image_generation",
                phase = "end",
                request_id = self.request_id.value(),
                elapsed_millis = self.elapsed_millis(),
                "performance attribution operation completed"
            );
        }
    }
}

/// Errors that prevent the inference worker from serving commands.
#[derive(Debug, Error)]
pub enum WorkerRuntimeError {
    #[error("worker inference engine initialization failed: {reason}")]
    InferenceEngineInitializationFailed { reason: String },
    #[error("worker inference engine generation failed: {reason}")]
    InferenceEngineGenerationFailed { reason: String },
    #[error("worker IPC operation failed")]
    Ipc(#[from] ProtocolError),
    #[error("model swap failed: {model_load_failure_reason}")]
    ModelSwapFailed { model_load_failure_reason: String },
    #[error("persistent astro SSD prompt cache clear failed: {reason}")]
    AstroSsdPromptCacheClearFailed { reason: String },
}

pub(crate) struct ActiveEngineGeneration<RequestOutput> {
    pub(crate) request_output: RequestOutput,
    pub(crate) generated_token_count: u16,
    pub(crate) reasoning_token_count: u16,
    /// Effective runtime decode ceiling (from prompt preparation).
    pub(crate) max_output_tokens: u16,
    /// Caller- or config-supplied output limit reported in progress events, or
    /// `None` when the request is unbounded.
    pub(crate) reported_maximum_output_tokens: Option<u16>,
    pub(crate) next_sequence_number: u16,
    pub(crate) next_tool_call_index: u16,
    pub(crate) prompt_token_count: u32,
    pub(crate) astro_ssd_prompt_cache_restored_token_count: u32,
    pub(crate) required_prompt_processing_token_count: u32,
    pub(crate) prompt_work_reuse: WorkerPromptWorkReuse,
    /// What drafting did for this reply, from the engine's finalization;
    /// reported just before completion.
    pub(crate) drafting_statistics: Option<ipc_protocol::RequestDraftingStatistics>,
    pub(crate) prefill_processed_tokens: u32,
    pub(crate) prefill_elapsed_millis: u64,
    /// `true` while a layer-at-a-time streamed prefill is between layers of
    /// one chunk; the multi-slot scheduler waits for the chunk boundary before
    /// interleaving another slot so shared layer-major state stays consistent.
    pub(crate) is_mid_layer_prefill_chunk: bool,
    pub(crate) generation_started_at: Option<Instant>,
    pub(crate) request_id: RequestId,
    pub(crate) engine_has_finalized_generation: bool,
    pub(crate) has_emitted_tool_call: bool,
    pub(crate) last_reported_expert_memory_mode: Option<ExpertMemoryMode>,
    pub(crate) astro_ssd_prompt_cache_diagnostics:
        Option<WorkerAstroSsdPromptCacheRequestDiagnostics>,
}

impl<RequestOutput> ActiveEngineGeneration<RequestOutput> {
    pub(crate) fn new(
        generation_command: &ChatGenerationCommand,
        effective_max_output_tokens: u16,
        prompt_token_count: u32,
        astro_ssd_prompt_cache_restored_token_count: u32,
        required_prompt_processing_token_count: u32,
        request_output: RequestOutput,
    ) -> Self {
        Self {
            request_output,
            generated_token_count: 0,
            reasoning_token_count: 0,
            max_output_tokens: effective_max_output_tokens,
            reported_maximum_output_tokens: generation_command.settings.max_output_tokens,
            next_sequence_number: 0,
            next_tool_call_index: 0,
            prompt_token_count,
            astro_ssd_prompt_cache_restored_token_count,
            required_prompt_processing_token_count,
            prompt_work_reuse: WorkerPromptWorkReuse::default(),
            drafting_statistics: None,
            prefill_processed_tokens: 0,
            prefill_elapsed_millis: 0,
            is_mid_layer_prefill_chunk: false,
            generation_started_at: None,
            request_id: generation_command.request_id,
            engine_has_finalized_generation: false,
            has_emitted_tool_call: false,
            last_reported_expert_memory_mode: None,
            astro_ssd_prompt_cache_diagnostics: None,
        }
    }
}

pub(crate) fn engine_generation_error(engine_error: InferenceEngineError) -> WorkerRuntimeError {
    WorkerRuntimeError::InferenceEngineGenerationFailed {
        reason: engine_error.to_string(),
    }
}

/// Whole milliseconds since `started_at`, saturating rather than wrapping.
pub(crate) fn elapsed_millis_since(started_at: std::time::Instant) -> u64 {
    u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX)
}
