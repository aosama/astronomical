use ipc_protocol::{
    ChatGenerationCommand, ChatGenerationSettings, ChatMessage, ChatModelCapabilities,
    ChatToolChoice, ChatToolDefinition, ProtocolReader, ProtocolWriter, RequestId,
    WorkerAutoregressiveModelConfiguration, WorkerChunkingConfiguration, WorkerEvent,
    WorkerModelConfiguration,
};
use model_serving::{PreparedInferenceRequest, WorkerRuntimeError};
use std::time::Duration;
use tokio::io::AsyncWrite;
use tokio::task::JoinHandle;
use tokio::time::timeout;
pub(crate) fn chat_command(request_number: u64, seed: u64) -> ChatGenerationCommand {
    ChatGenerationCommand {
        request_id: RequestId::new(request_number),
        model: "example/scripted-chat".to_owned(),
        messages: vec![ChatMessage::User {
            content: "Inspect the repository.".to_owned(),
            images: Vec::new(),
        }],
        tools: vec![ChatToolDefinition {
            name: "glob".to_owned(),
            description: None,
            parameters_json: r#"{"type":"object"}"#.to_owned(),
        }],
        tool_choice: ChatToolChoice::Auto,
        settings: ChatGenerationSettings {
            temperature_thousandths: Some(600),
            top_p_thousandths: Some(950),
            seed: Some(seed),
            ..ChatGenerationSettings::with_max_output_tokens(2)
        },
        structured_generation: None,
    }
}

pub(crate) fn worker_model_configuration(model_id: &str) -> WorkerModelConfiguration {
    WorkerModelConfiguration::Autoregressive(WorkerAutoregressiveModelConfiguration {
        model_id: model_id.to_owned(),
        maximum_context_tokens: 2_048,
        maximum_output_tokens: 128,
        chunking: WorkerChunkingConfiguration {
            prompt_processing_chunk_size_tokens: Some(256),
            fixed_ssd_streaming_prompt_processing_chunk_size_tokens: 2_048,
            full_attention_key_value_growth_tokens: 256,
            prefill_graph_submission_layer_interval: 0,
            experimental_ssd_paging_generation_graph_submission_layer_interval: 3,
            ssd_prompt_cache_block_tokens: None,
            ssd_prompt_cache_common_prefix_stride_blocks: 4,
            experimental_in_memory_prefix_adoption_enabled: false,
            experimental_neural_engine_prefill_enabled: false,
            neural_engine_prefill_mode: None,
            multi_token_prediction_draft_tokens: None,
            kv_cache_format: None,
        },
    })
}

pub(super) fn ready_event() -> WorkerEvent {
    WorkerEvent::Ready {
        model_id: "example/scripted-chat".to_owned(),
        capabilities: ChatModelCapabilities {
            supports_reasoning: true,
            supports_tool_calls: true,
            has_vision: true,
            max_input_tokens: 241_664,
            max_output_tokens: 20_480,
            context_window: 262_144,
            reasoning_efforts: Vec::new(),
            default_reasoning_effort: None,
        }
        .into(),
    }
}

pub(crate) async fn next_event<ReadTransport>(
    daemon_reader: &mut ProtocolReader<ReadTransport>,
) -> WorkerEvent
where
    ReadTransport: tokio::io::AsyncRead + Unpin,
{
    super::super::next_event_skipping_load_progress(daemon_reader).await
}

pub(super) async fn next_raw_event<ReadTransport>(
    daemon_reader: &mut ProtocolReader<ReadTransport>,
) -> WorkerEvent
where
    ReadTransport: tokio::io::AsyncRead + Unpin,
{
    daemon_reader
        .next_event()
        .await
        .expect("the worker should write a valid event")
        .expect("the worker transport should remain open")
}

pub(crate) async fn close_worker_transport<WriteTransport>(
    daemon_writer: ProtocolWriter<WriteTransport>,
    worker_task: JoinHandle<Result<(), WorkerRuntimeError>>,
) where
    WriteTransport: AsyncWrite + Unpin,
{
    daemon_writer
        .close()
        .await
        .expect("the daemon should close the worker transport");
    assert!(
        timeout(Duration::from_secs(1), worker_task)
            .await
            .expect("the worker should stop after transport closure")
            .expect("the worker task should not panic")
            .is_ok()
    );
}

pub(crate) struct ScriptedInferenceRequest {
    prompt_token_count: usize,
    effective_max_output_tokens: u16,
}

impl ScriptedInferenceRequest {
    pub(crate) const fn new(prompt_token_count: usize) -> Self {
        Self {
            prompt_token_count,
            effective_max_output_tokens: u16::MAX,
        }
    }

    pub(crate) const fn with_max_output_tokens(
        prompt_token_count: usize,
        effective_max_output_tokens: u16,
    ) -> Self {
        Self {
            prompt_token_count,
            effective_max_output_tokens,
        }
    }
}

impl PreparedInferenceRequest for ScriptedInferenceRequest {
    fn prompt_token_count(&self) -> usize {
        self.prompt_token_count
    }

    fn effective_max_output_tokens(&self) -> u16 {
        self.effective_max_output_tokens
    }
}
