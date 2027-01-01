use super::chat::ipc_worker_transport::open_ipc_worker_transport;
use super::chat::support::{ScriptedInferenceRequest, close_worker_transport, next_event};

use ipc_protocol::{
    ChatGenerationCommand, ChatGenerationFailureReason, ChatGenerationOutput,
    ChatGenerationSettings, ChatMessage, ChatModelCapabilities, ChatToolChoice, RequestId,
    WorkerCommand, WorkerEvent,
};
use model_serving::{
    EngineBackedWorker, EngineGenerationStart, EngineLoadResult, GeneratedToken,
    GenerationFinalization, InferenceEngine, InferenceEngineError, ModelGeneratedTokenTranslation,
    ModelGenerationOutputError, ModelGenerationProcessor, PreparedModelGeneration,
};

#[tokio::test]
async fn should_report_memory_admission_failure_without_stopping_the_worker() {
    assert_repeated_admission_failure(
        AdmissionProcessor::passthrough("example/rejecting-engine"),
        AdmissionFailureStage::Start("generation context exceeds available GPU wired memory"),
        false,
        "generation context exceeds available GPU wired memory",
    )
    .await;
}

#[tokio::test]
async fn should_report_mid_generation_memory_growth_rejection_without_stopping_the_worker() {
    assert_repeated_admission_failure(
        AdmissionProcessor::passthrough("example/rejecting-engine"),
        AdmissionFailureStage::Decode("adaptive RAM growth would exceed the machine limit"),
        false,
        "adaptive RAM growth would exceed the machine limit",
    )
    .await;
}

#[tokio::test]
async fn should_report_injected_token_memory_growth_rejection_without_stopping_the_worker() {
    assert_repeated_admission_failure(
        AdmissionProcessor::with_feedback("example/feedback-engine", vec![81]),
        AdmissionFailureStage::Inject("injected token growth would exceed the machine limit"),
        true,
        "injected token growth would exceed the machine limit",
    )
    .await;
}

async fn assert_repeated_admission_failure(
    processor: AdmissionProcessor,
    failure_stage: AdmissionFailureStage,
    expects_internal_progress: bool,
    expected_failure_reason: &str,
) {
    let engine_worker =
        EngineBackedWorker::new(processor, AdmissionRejectingEngine { failure_stage });
    let (mut daemon_reader, mut daemon_writer, worker_reader_transport, worker_writer_transport) =
        open_ipc_worker_transport();
    let worker_task =
        tokio::spawn(engine_worker.run(worker_reader_transport, worker_writer_transport));

    assert!(matches!(
        next_event(&mut daemon_reader).await,
        WorkerEvent::Ready { .. }
    ));
    for request_number in [1_u64, 2_u64] {
        daemon_writer
            .send_command(&WorkerCommand::Generate(chat_command(request_number)))
            .await
            .expect("the worker should receive the generation request");
        if expects_internal_progress {
            let worker_event = next_event(&mut daemon_reader).await;
            assert!(
                matches!(
                    worker_event,
                    WorkerEvent::GenerationProgress {
                        request_id,
                        generated_token_count: 1,
                        mlx_memory_snapshot: None,
                        ..
                    } if request_id == RequestId::new(request_number)
                ),
                "expected internal generation progress, got {worker_event:?}"
            );
        }
        assert_eq!(
            next_event(&mut daemon_reader).await,
            WorkerEvent::Failed {
                request_id: RequestId::new(request_number),
                reason: ChatGenerationFailureReason::invalid_request(expected_failure_reason),
            }
        );
    }

    close_worker_transport(daemon_writer, worker_task).await;
}

fn chat_command(request_number: u64) -> ChatGenerationCommand {
    ChatGenerationCommand {
        request_id: RequestId::new(request_number),
        model: "example/rejecting-engine".to_owned(),
        messages: vec![ChatMessage::User {
            content: "Use more memory than this machine can safely provide.".to_owned(),
            images: Vec::new(),
        }],
        tools: Vec::new(),
        tool_choice: ChatToolChoice::None,
        settings: ChatGenerationSettings::with_max_output_tokens(1),
        structured_generation: None,
    }
}

struct AdmissionProcessor {
    model_id: &'static str,
    injected_token_ids: Vec<u32>,
}

impl AdmissionProcessor {
    const fn passthrough(model_id: &'static str) -> Self {
        Self {
            model_id,
            injected_token_ids: Vec::new(),
        }
    }

    fn with_feedback(model_id: &'static str, injected_token_ids: Vec<u32>) -> Self {
        Self {
            model_id,
            injected_token_ids,
        }
    }
}

impl ModelGenerationProcessor for AdmissionProcessor {
    type InferenceRequest = ScriptedInferenceRequest;
    type RequestOutput = ();

    fn ready_event(&self) -> WorkerEvent {
        WorkerEvent::Ready {
            model_id: self.model_id.to_owned(),
            capabilities: ChatModelCapabilities {
                supports_reasoning: false,
                supports_tool_calls: false,
                has_vision: false,
                max_input_tokens: 241_664,
                max_output_tokens: 20_480,
                context_window: 262_144,
                reasoning_efforts: Vec::new(),
                default_reasoning_effort: None,
            }
            .into(),
        }
    }

    fn prepare_chat_generation(
        &self,
        _generation_command: &ChatGenerationCommand,
    ) -> Result<
        PreparedModelGeneration<Self::InferenceRequest, Self::RequestOutput>,
        ChatGenerationFailureReason,
    > {
        Ok(PreparedModelGeneration::new(
            ScriptedInferenceRequest::new(1),
            (),
        ))
    }

    fn is_end_of_sequence_token(&self, _generated_token_id: u32) -> bool {
        false
    }

    fn translate_generated_token(
        &self,
        _request_output: &mut Self::RequestOutput,
        _generated_token_id: u32,
    ) -> Result<ModelGeneratedTokenTranslation, ModelGenerationOutputError> {
        Ok(ModelGeneratedTokenTranslation::new(
            Vec::new(),
            self.injected_token_ids.clone(),
        ))
    }

    fn finish_request_output(
        &self,
        _request_output: &mut Self::RequestOutput,
    ) -> Result<Vec<ChatGenerationOutput>, ModelGenerationOutputError> {
        Ok(Vec::new())
    }
}

#[derive(Clone, Copy)]
enum AdmissionFailureStage {
    Start(&'static str),
    Decode(&'static str),
    Inject(&'static str),
}

struct AdmissionRejectingEngine {
    failure_stage: AdmissionFailureStage,
}

impl InferenceEngine for AdmissionRejectingEngine {
    type Request = ScriptedInferenceRequest;

    async fn load(&mut self) -> Result<EngineLoadResult, InferenceEngineError> {
        Ok(EngineLoadResult::new())
    }

    async fn start_generation(
        &mut self,
        _generation_request: ScriptedInferenceRequest,
    ) -> Result<EngineGenerationStart, InferenceEngineError> {
        match self.failure_stage {
            AdmissionFailureStage::Start(reason) => Err(InferenceEngineError::InvalidRequest {
                reason: reason.to_owned(),
            }),
            AdmissionFailureStage::Decode(_) | AdmissionFailureStage::Inject(_) => {
                Ok(EngineGenerationStart::new(0))
            }
        }
    }

    async fn decode_next_token(
        &mut self,
        _request_id: RequestId,
    ) -> Result<GeneratedToken, InferenceEngineError> {
        match self.failure_stage {
            AdmissionFailureStage::Start(_) => {
                unreachable!("a rejected request must not advance generation")
            }
            AdmissionFailureStage::Decode(reason) => Err(InferenceEngineError::InvalidRequest {
                reason: reason.to_owned(),
            }),
            AdmissionFailureStage::Inject(_) => Ok(GeneratedToken::TokenId {
                token_id: 1,
                is_reasoning_token: false,
                expert_memory_mode: None,
                mlx_memory_telemetry: None,
                first_decode_forward_elapsed_millis: None,
                generation_finalization: None,
            }),
        }
    }

    async fn inject_input_tokens(
        &mut self,
        _request_id: RequestId,
        _input_token_ids: Vec<u32>,
    ) -> Result<(), InferenceEngineError> {
        match self.failure_stage {
            AdmissionFailureStage::Start(_) | AdmissionFailureStage::Decode(_) => {
                unreachable!("a rejected request must not receive injected input tokens")
            }
            AdmissionFailureStage::Inject(reason) => Err(InferenceEngineError::InvalidRequest {
                reason: reason.to_owned(),
            }),
        }
    }

    async fn cancel_generation(
        &mut self,
        _request_id: RequestId,
    ) -> Result<GenerationFinalization, InferenceEngineError> {
        Ok(GenerationFinalization::default())
    }
}
