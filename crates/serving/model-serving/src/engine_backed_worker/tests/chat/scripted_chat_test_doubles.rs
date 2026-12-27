use super::support::{ScriptedInferenceRequest, ready_event};
use crate::{
    EngineGenerationStart, EngineLoadResult, ExpertResidencyTelemetry, GeneratedToken,
    GenerationFinalization, InferenceEngine, InferenceEngineError, MlxActiveMemoryBreakdown,
    MlxMemoryLimitAdjustment, MlxMemoryTelemetry, ModelGeneratedTokenTranslation,
    ModelGenerationOutputError, ModelGenerationProcessor, PreparedModelGeneration,
};
use ipc_protocol::{
    ChatGenerationCommand, ChatGenerationFailureReason, ChatGenerationOutput, ExpertMemoryMode,
    RequestId, WorkerEvent,
};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
pub(crate) struct ScriptedChatProcessor {
    emits_parallel_tool_calls: bool,
    prompt_token_count: usize,
}

pub(super) struct MalformedFinishProcessor;
pub(super) struct CorrectionRequestingProcessor;

impl ScriptedChatProcessor {
    pub(crate) fn new() -> Self {
        Self {
            emits_parallel_tool_calls: false,
            prompt_token_count: 1,
        }
    }

    pub(super) fn with_parallel_tool_calls() -> Self {
        Self {
            emits_parallel_tool_calls: true,
            prompt_token_count: 1,
        }
    }

    pub(super) fn with_prompt_token_count(prompt_token_count: usize) -> Self {
        Self {
            emits_parallel_tool_calls: false,
            prompt_token_count,
        }
    }
}

impl ModelGenerationProcessor for MalformedFinishProcessor {
    type InferenceRequest = ScriptedInferenceRequest;
    type RequestOutput = ();

    fn ready_event(&self) -> WorkerEvent {
        ready_event()
    }

    fn prepare_chat_generation(
        &self,
        generation_command: &ChatGenerationCommand,
    ) -> Result<
        PreparedModelGeneration<Self::InferenceRequest, Self::RequestOutput>,
        ChatGenerationFailureReason,
    > {
        Ok(prepared_generation(generation_command, 1))
    }

    fn is_end_of_sequence_token(&self, generated_token_id: u32) -> bool {
        generated_token_id == 1
    }

    fn translate_generated_token(
        &self,
        _request_output: &mut Self::RequestOutput,
        _generated_token_id: u32,
    ) -> Result<ModelGeneratedTokenTranslation, ModelGenerationOutputError> {
        Ok(ModelGeneratedTokenTranslation::from_outputs(Vec::new()))
    }

    fn finish_request_output(
        &self,
        _request_output: &mut Self::RequestOutput,
    ) -> Result<Vec<ChatGenerationOutput>, ModelGenerationOutputError> {
        Err(ModelGenerationOutputError::MalformedOutput {
            diagnostic: Box::new(crate::MalformedModelOutputDiagnostic {
                diagnostic_code: "scripted_malformed_finish",
                parser_error: "scripted malformed finish".to_owned(),
                generated_token_ids: Vec::new(),
                pending_token_ids: Vec::new(),
                decoded_output_text: String::new(),
                parser_state: "scripted",
                parser_pending_output_text: String::new(),
            }),
        })
    }
}

impl ModelGenerationProcessor for ScriptedChatProcessor {
    type InferenceRequest = ScriptedInferenceRequest;
    type RequestOutput = ();

    fn ready_event(&self) -> WorkerEvent {
        ready_event()
    }

    fn prepare_chat_generation(
        &self,
        generation_command: &ChatGenerationCommand,
    ) -> Result<
        PreparedModelGeneration<Self::InferenceRequest, Self::RequestOutput>,
        ChatGenerationFailureReason,
    > {
        Ok(prepared_generation(
            generation_command,
            self.prompt_token_count,
        ))
    }

    fn is_end_of_sequence_token(&self, _generated_token_id: u32) -> bool {
        false
    }

    fn translate_generated_token(
        &self,
        _request_output: &mut Self::RequestOutput,
        generated_token_id: u32,
    ) -> Result<ModelGeneratedTokenTranslation, ModelGenerationOutputError> {
        match generated_token_id {
            1 => Ok(ModelGeneratedTokenTranslation::from_outputs(vec![
                ChatGenerationOutput::Reasoning {
                    text: "I should inspect the source tree.".to_owned(),
                },
                ChatGenerationOutput::Text {
                    text: "I found Rust files.".to_owned(),
                },
            ])),
            2 => Ok(ModelGeneratedTokenTranslation::from_outputs(vec![
                ChatGenerationOutput::ToolCall {
                    tool_call_index: 0,
                    function_name: "glob".to_owned(),
                    arguments_json: r#"{"pattern":"src/**/*.rs"}"#.to_owned(),
                },
            ])),
            3 if self.emits_parallel_tool_calls => {
                Ok(ModelGeneratedTokenTranslation::from_outputs(vec![
                    ChatGenerationOutput::ToolCall {
                        tool_call_index: 1,
                        function_name: "glob".to_owned(),
                        arguments_json: r#"{"pattern":"tests/**/*.rs"}"#.to_owned(),
                    },
                ]))
            }
            token_id if token_id >= 10 => Ok(ModelGeneratedTokenTranslation::from_outputs(vec![
                ChatGenerationOutput::Text {
                    text: format!("tok-{token_id}"),
                },
            ])),
            _ => Err(ModelGenerationOutputError::Fatal {
                reason: "unexpected scripted token".to_owned(),
            }),
        }
    }

    fn finish_request_output(
        &self,
        _request_output: &mut Self::RequestOutput,
    ) -> Result<Vec<ChatGenerationOutput>, ModelGenerationOutputError> {
        Ok(Vec::new())
    }
}

impl ModelGenerationProcessor for CorrectionRequestingProcessor {
    type InferenceRequest = ScriptedInferenceRequest;
    type RequestOutput = ();

    fn ready_event(&self) -> WorkerEvent {
        ready_event()
    }

    fn prepare_chat_generation(
        &self,
        generation_command: &ChatGenerationCommand,
    ) -> Result<
        PreparedModelGeneration<Self::InferenceRequest, Self::RequestOutput>,
        ChatGenerationFailureReason,
    > {
        Ok(prepared_generation(generation_command, 1))
    }

    fn is_end_of_sequence_token(&self, _generated_token_id: u32) -> bool {
        false
    }

    fn translate_generated_token(
        &self,
        _request_output: &mut Self::RequestOutput,
        generated_token_id: u32,
    ) -> Result<ModelGeneratedTokenTranslation, ModelGenerationOutputError> {
        match generated_token_id {
            1 => Ok(ModelGeneratedTokenTranslation::new(
                vec![ChatGenerationOutput::Reasoning {
                    text: "I should use a tool.".to_owned(),
                }],
                vec![81, 82, 83],
            )),
            2 => Ok(ModelGeneratedTokenTranslation::from_outputs(vec![
                ChatGenerationOutput::ToolCall {
                    tool_call_index: 0,
                    function_name: "glob".to_owned(),
                    arguments_json: r#"{"pattern":"src/**/*.rs"}"#.to_owned(),
                },
            ])),
            token_id if token_id >= 10 => Ok(ModelGeneratedTokenTranslation::from_outputs(vec![
                ChatGenerationOutput::Text {
                    text: format!("tok-{token_id}"),
                },
            ])),
            _ => Err(ModelGenerationOutputError::Fatal {
                reason: "unexpected scripted token".to_owned(),
            }),
        }
    }

    fn finish_request_output(
        &self,
        _request_output: &mut Self::RequestOutput,
    ) -> Result<Vec<ChatGenerationOutput>, ModelGenerationOutputError> {
        Ok(Vec::new())
    }
}

fn prepared_generation(
    _generation_command: &ChatGenerationCommand,
    prompt_token_count: usize,
) -> PreparedModelGeneration<ScriptedInferenceRequest, ()> {
    PreparedModelGeneration::new(ScriptedInferenceRequest::new(prompt_token_count), ())
}

/// What the scripted engine says when it refuses a live ceiling change.
pub(crate) const REFUSED_CEILING_REASON: &str = "the running reply holds more than that";

pub(crate) struct ScriptedChatEngine {
    cancellation_count: Arc<AtomicUsize>,
    astro_ssd_prompt_cache_restored_token_count: u32,
    restored_prompt_prefix_token_count: u32,
    generated_tokens: Vec<GeneratedToken>,
    is_active: bool,
    next_token_index: usize,
    fatal_decode_reason: Option<String>,
    pub(super) initial_expert_memory_mode: Option<ExpertMemoryMode>,
    pub(super) settled_engine_placement: Option<crate::EnginePlacement>,
    cancelled_generation_finalization: GenerationFinalization,
    active_generation_astro_ssd_prompt_cache_stats: Option<WorkerEvent>,
    astro_ssd_prompt_cache_clear_event: Option<WorkerEvent>,
    pub(super) maximum_mlx_buffer_cache_limit_bytes: u64,
    idle_mlx_memory_telemetry: Option<MlxMemoryTelemetry>,
    /// Floor reported at load; 1 byte unless a test needs a model larger than its ceiling.
    load_floor_bytes: u64,
    /// Every live ceiling the worker asked this engine to adopt, in order.
    pub(crate) adopted_ceilings: Arc<Mutex<Vec<u64>>>,
    /// A ceiling below this is refused with this floor, as an engine does
    /// when the running reply holds more than the ceiling allows.
    refused_ceiling_floor_bytes: Option<u64>,
    pub(super) reports_zero_mlx_gpu_memory: bool,
    pub(super) drop_counter: Option<Arc<AtomicUsize>>,
    pub(super) cache_clear_calls: Option<Arc<AtomicUsize>>,
    pub(super) scripted_load_delay: Option<(
        std::time::Duration,
        Vec<engine_core::inference_engine::LoadProgressUpdate>,
    )>,
}

impl Drop for ScriptedChatEngine {
    fn drop(&mut self) {
        if let Some(counter) = &self.drop_counter {
            counter.fetch_add(1, Ordering::SeqCst);
        }
    }
}

impl ScriptedChatEngine {
    pub(crate) fn new() -> Self {
        Self::with_astro_ssd_prompt_cache_restored_token_count(0)
    }

    pub(super) fn with_astro_ssd_prompt_cache_restored_token_count(
        astro_ssd_prompt_cache_restored_token_count: u32,
    ) -> Self {
        Self::with_astro_ssd_prompt_cache_restored_token_count_and_generated_tokens(
            astro_ssd_prompt_cache_restored_token_count,
            vec![
                GeneratedToken::TokenId {
                    token_id: 1,
                    is_reasoning_token: false,
                    expert_memory_mode: None,
                    mlx_memory_telemetry: None,
                    first_decode_forward_elapsed_millis: None,
                    generation_finalization: None,
                },
                GeneratedToken::TokenId {
                    token_id: 2,
                    is_reasoning_token: false,
                    expert_memory_mode: None,
                    mlx_memory_telemetry: None,
                    first_decode_forward_elapsed_millis: None,
                    generation_finalization: None,
                },
            ],
        )
    }

    pub(super) fn with_astro_ssd_prompt_cache_restored_token_count_and_generated_tokens(
        astro_ssd_prompt_cache_restored_token_count: u32,
        generated_tokens: Vec<GeneratedToken>,
    ) -> Self {
        Self {
            cancellation_count: Arc::new(AtomicUsize::new(0)),
            astro_ssd_prompt_cache_restored_token_count,
            restored_prompt_prefix_token_count: astro_ssd_prompt_cache_restored_token_count,
            generated_tokens,
            is_active: false,
            next_token_index: 0,
            fatal_decode_reason: None,
            initial_expert_memory_mode: None,
            settled_engine_placement: None,
            cancelled_generation_finalization: GenerationFinalization::default(),
            active_generation_astro_ssd_prompt_cache_stats: None,
            astro_ssd_prompt_cache_clear_event: None,
            maximum_mlx_buffer_cache_limit_bytes: u64::MAX,
            idle_mlx_memory_telemetry: None,
            load_floor_bytes: 1,
            adopted_ceilings: Arc::new(Mutex::new(Vec::new())),
            refused_ceiling_floor_bytes: None,
            reports_zero_mlx_gpu_memory: false,
            drop_counter: None,
            cache_clear_calls: None,
            scripted_load_delay: None,
        }
    }

    /// Scripts a floor under which a live ceiling change is refused.
    pub(crate) fn with_refused_ceilings_below(mut self, refused_ceiling_floor_bytes: u64) -> Self {
        self.refused_ceiling_floor_bytes = Some(refused_ceiling_floor_bytes);
        self
    }

    /// Scripts the floor this engine reports when it loads.
    pub(crate) fn with_load_floor_bytes(mut self, load_floor_bytes: u64) -> Self {
        self.load_floor_bytes = load_floor_bytes;
        self
    }

    pub(super) fn with_idle_mlx_memory_telemetry(
        mut self,
        idle_mlx_memory_telemetry: MlxMemoryTelemetry,
    ) -> Self {
        self.idle_mlx_memory_telemetry = Some(idle_mlx_memory_telemetry);
        self
    }

    pub(super) fn with_restored_prompt_prefix_token_count(
        mut self,
        restored_prompt_prefix_token_count: u32,
    ) -> Self {
        self.restored_prompt_prefix_token_count = restored_prompt_prefix_token_count;
        self
    }

    pub(super) fn with_fatal_decode_reason(fatal_decode_reason: &str) -> Self {
        let mut scripted_chat_engine =
            Self::with_astro_ssd_prompt_cache_restored_token_count_and_generated_tokens(
                0,
                Vec::new(),
            );
        scripted_chat_engine.fatal_decode_reason = Some(fatal_decode_reason.to_owned());
        scripted_chat_engine
    }

    pub(super) fn with_cancelled_generation_finalization(
        expert_memory_mode: ExpertMemoryMode,
        active_memory_bytes: u64,
        mlx_buffer_cache_bytes: u64,
        peak_memory_bytes: u64,
        expert_payload_bytes: u64,
        model_core_payload_bytes: u64,
        context_state_payload_bytes: u64,
    ) -> Self {
        let mut scripted_engine = Self::new();
        scripted_engine.cancelled_generation_finalization = GenerationFinalization::new(
            Some(expert_memory_mode),
            Some(MlxMemoryTelemetry::new(
                active_memory_bytes,
                mlx_buffer_cache_bytes,
                peak_memory_bytes,
                MlxActiveMemoryBreakdown {
                    expert_payload_bytes,
                    model_core_payload_bytes,
                    context_state_payload_bytes,
                },
            )),
            None,
        );
        scripted_engine
    }

    pub(super) fn cancellation_count(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.cancellation_count)
    }

    pub(super) fn with_active_generation_astro_ssd_prompt_cache_stats(
        mut self,
        active_generation_astro_ssd_prompt_cache_stats: WorkerEvent,
    ) -> Self {
        self.active_generation_astro_ssd_prompt_cache_stats =
            Some(active_generation_astro_ssd_prompt_cache_stats);
        self
    }

    pub(super) fn with_astro_ssd_prompt_cache_clear_event(
        mut self,
        astro_ssd_prompt_cache_clear_event: WorkerEvent,
    ) -> Self {
        self.astro_ssd_prompt_cache_clear_event = Some(astro_ssd_prompt_cache_clear_event);
        self
    }
}

impl InferenceEngine for ScriptedChatEngine {
    type Request = ScriptedInferenceRequest;

    async fn load(&mut self) -> Result<EngineLoadResult, InferenceEngineError> {
        Ok(EngineLoadResult::new()
            .with_expert_memory_mode(self.initial_expert_memory_mode)
            .with_minimum_mlx_memory_ceiling_bytes(self.load_floor_bytes)
            .with_engine_placement(self.settled_engine_placement))
    }

    async fn load_with_progress(
        &mut self,
        progress_sender: Option<
            tokio::sync::mpsc::UnboundedSender<engine_core::inference_engine::LoadProgressUpdate>,
        >,
    ) -> Result<EngineLoadResult, InferenceEngineError> {
        if let Some((delay, updates)) = &self.scripted_load_delay {
            for update in updates {
                if let Some(sender) = &progress_sender {
                    let _ = sender.send(*update);
                }
                tokio::time::sleep(*delay).await;
            }
        }
        self.load().await
    }

    async fn start_generation(
        &mut self,
        _generation_request: ScriptedInferenceRequest,
    ) -> Result<EngineGenerationStart, InferenceEngineError> {
        if self.is_active {
            return Err(InferenceEngineError::EngineBusy);
        }
        self.is_active = true;
        self.next_token_index = 0;
        Ok(self
            .initial_expert_memory_mode
            .map_or_else(
                || EngineGenerationStart::new(self.astro_ssd_prompt_cache_restored_token_count),
                |expert_memory_mode| {
                    EngineGenerationStart::with_expert_memory_mode(
                        self.astro_ssd_prompt_cache_restored_token_count,
                        expert_memory_mode,
                    )
                },
            )
            .with_restored_prompt_prefix_token_count(self.restored_prompt_prefix_token_count))
    }

    async fn decode_next_token(
        &mut self,
        _request_id: RequestId,
    ) -> Result<GeneratedToken, InferenceEngineError> {
        if let Some(fatal_decode_reason) = &self.fatal_decode_reason {
            return Err(InferenceEngineError::Fatal {
                reason: fatal_decode_reason.clone(),
            });
        }
        let generated_token = self
            .generated_tokens
            .get(self.next_token_index)
            .cloned()
            .unwrap_or(GeneratedToken::EndOfSequence);
        self.next_token_index += 1;
        if matches!(
            generated_token,
            GeneratedToken::TokenId {
                generation_finalization: Some(_),
                ..
            }
        ) {
            self.is_active = false;
        }
        Ok(generated_token)
    }

    async fn inject_input_tokens(
        &mut self,
        _request_id: RequestId,
        _input_token_ids: Vec<u32>,
    ) -> Result<(), InferenceEngineError> {
        Ok(())
    }

    async fn cancel_generation(
        &mut self,
        _request_id: RequestId,
    ) -> Result<GenerationFinalization, InferenceEngineError> {
        self.cancellation_count.fetch_add(1, Ordering::SeqCst);
        self.is_active = false;
        Ok(self.cancelled_generation_finalization.clone())
    }

    async fn update_mlx_memory_limit(
        &mut self,
        requested_mlx_memory_ceiling_bytes: u64,
    ) -> Result<MlxMemoryLimitAdjustment, InferenceEngineError> {
        self.refuse_or_adopt_ceiling(requested_mlx_memory_ceiling_bytes)
    }

    async fn collect_astro_ssd_prompt_cache_stats(
        &self,
    ) -> Result<Option<WorkerEvent>, InferenceEngineError> {
        Ok(self
            .is_active
            .then(|| self.active_generation_astro_ssd_prompt_cache_stats.clone())
            .flatten())
    }

    async fn clear_astro_ssd_prompt_cache(
        &mut self,
        _model_id: Option<String>,
    ) -> Result<Option<WorkerEvent>, InferenceEngineError> {
        if let Some(counter) = &self.cache_clear_calls {
            counter.fetch_add(1, Ordering::SeqCst);
        }
        Ok(self.astro_ssd_prompt_cache_clear_event.clone())
    }

    fn uses_zero_mlx_gpu_memory(&self) -> bool {
        self.reports_zero_mlx_gpu_memory
    }

    async fn collect_mlx_memory_telemetry(
        &self,
    ) -> Result<Option<MlxMemoryTelemetry>, InferenceEngineError> {
        Ok(self.idle_mlx_memory_telemetry)
    }
}

impl ScriptedChatEngine {
    /// Refuses a ceiling below the scripted floor, as the real engine refuses
    /// one a running reply does not fit under, and adopts any other.
    fn refuse_or_adopt_ceiling(
        &mut self,
        requested_mlx_memory_ceiling_bytes: u64,
    ) -> Result<MlxMemoryLimitAdjustment, InferenceEngineError> {
        if let Some(floor_bytes) = self.refused_ceiling_floor_bytes
            && requested_mlx_memory_ceiling_bytes < floor_bytes
        {
            return Err(InferenceEngineError::MlxMemoryLimitRejected {
                requested_mlx_memory_ceiling_bytes,
                minimum_mlx_memory_ceiling_bytes: floor_bytes,
                reason: REFUSED_CEILING_REASON.to_owned(),
            });
        }
        self.adopted_ceilings
            .lock()
            .expect("the adopted-ceiling record should not be poisoned")
            .push(requested_mlx_memory_ceiling_bytes);
        Ok(MlxMemoryLimitAdjustment::new(
            requested_mlx_memory_ceiling_bytes,
            self.maximum_mlx_buffer_cache_limit_bytes
                .min(requested_mlx_memory_ceiling_bytes),
            1,
            ExpertMemoryMode::Resident,
            self.idle_mlx_memory_telemetry,
        )
        .with_expert_residency_telemetry(ExpertResidencyTelemetry {
            dense_layers: None,
            total_layer_count: 2,
            resident_expert_count: 2,
            resident_expert_payload_bytes: 8_000,
            complete_expert_payload_byte_count: 8_000,
            expert_capacity: 2,
            layer_seating: ipc_protocol::ExpertLayerSeatingCounts::default(),
        }))
    }
}
