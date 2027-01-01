use super::chat_request_exchange::{
    expect_output_token_count, plain_token_id, send_chat_request, spawn_ready_chat_worker,
};
use super::scripted_chat_test_doubles::CorrectionRequestingProcessor;
use super::support::{ScriptedInferenceRequest, close_worker_transport, next_event};
use ipc_protocol::{ChatGenerationCompletionReason, RequestId, WorkerEvent};
use model_serving::{
    EngineGenerationStart, EngineLoadResult, GeneratedToken, GenerationFinalization,
    InferenceEngine, InferenceEngineError,
};
use std::sync::{Arc, Mutex};

#[tokio::test]
async fn should_inject_model_visible_correction_tokens_and_continue_generation() {
    let injected_model_feedback_token_batches = Arc::new(Mutex::new(Vec::new()));
    let (mut daemon_reader, mut daemon_writer, worker_task) = spawn_ready_chat_worker!(
        CorrectionRequestingProcessor,
        CorrectionAwareChatEngine::new(Arc::clone(&injected_model_feedback_token_batches)),
    )
    .await;

    send_chat_request(&mut daemon_writer, 751, 13).await;
    expect_output_token_count(&mut daemon_reader, 1).await;
    assert_eq!(
        injected_model_feedback_token_batches
            .lock()
            .expect("the injected-token recorder should not be poisoned")
            .as_slice(),
        &[vec![81, 82, 83]],
    );
    expect_output_token_count(&mut daemon_reader, 2).await;
    assert!(matches!(
        next_event(&mut daemon_reader).await,
        WorkerEvent::Completed {
            reason: ChatGenerationCompletionReason::ToolCalls,
            ..
        }
    ));
    close_worker_transport(daemon_writer, worker_task).await;
}

struct CorrectionAwareChatEngine {
    injected_model_feedback_token_batches: Arc<Mutex<Vec<Vec<u32>>>>,
    next_token_id: u32,
}

impl CorrectionAwareChatEngine {
    fn new(injected_model_feedback_token_batches: Arc<Mutex<Vec<Vec<u32>>>>) -> Self {
        Self {
            injected_model_feedback_token_batches,
            next_token_id: 1,
        }
    }
}

impl InferenceEngine for CorrectionAwareChatEngine {
    type Request = ScriptedInferenceRequest;

    async fn load(&mut self) -> Result<EngineLoadResult, InferenceEngineError> {
        Ok(EngineLoadResult::new())
    }

    async fn start_generation(
        &mut self,
        _generation_request: ScriptedInferenceRequest,
    ) -> Result<EngineGenerationStart, InferenceEngineError> {
        self.next_token_id = 1;
        Ok(EngineGenerationStart::new(0))
    }

    async fn decode_next_token(
        &mut self,
        _request_id: RequestId,
    ) -> Result<GeneratedToken, InferenceEngineError> {
        let generated_token = plain_token_id(self.next_token_id);
        self.next_token_id += 1;
        Ok(generated_token)
    }

    async fn inject_input_tokens(
        &mut self,
        _request_id: RequestId,
        input_token_ids: Vec<u32>,
    ) -> Result<(), InferenceEngineError> {
        self.injected_model_feedback_token_batches
            .lock()
            .expect("the injected-token recorder should not be poisoned")
            .push(input_token_ids);
        Ok(())
    }

    async fn cancel_generation(
        &mut self,
        _request_id: RequestId,
    ) -> Result<GenerationFinalization, InferenceEngineError> {
        Ok(GenerationFinalization::default())
    }
}
