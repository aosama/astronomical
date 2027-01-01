//! Daemon-side helpers that send chat requests and cancellations over the IPC
//! pipe and describe the events the worker answers with.
use super::support::next_event;
use ipc_protocol::{
    ChatGenerationCompletionReason, ExpertMemoryMode, ProtocolReader, ProtocolWriter, RequestId,
    WorkerCommand, WorkerEvent,
};
use model_serving::GeneratedToken;
use tokio::io::{AsyncRead, AsyncWrite};

pub(crate) fn plain_token_id(token_id: u32) -> GeneratedToken {
    GeneratedToken::TokenId {
        token_id,
        is_reasoning_token: false,
        expert_memory_mode: None,
        mlx_memory_telemetry: None,
        first_decode_forward_elapsed_millis: None,
        generation_finalization: None,
    }
}

pub(crate) fn token_id_with_expert_mode(
    token_id: u32,
    expert_memory_mode: ExpertMemoryMode,
) -> GeneratedToken {
    GeneratedToken::TokenId {
        token_id,
        is_reasoning_token: false,
        expert_memory_mode: Some(expert_memory_mode),
        mlx_memory_telemetry: None,
        first_decode_forward_elapsed_millis: None,
        generation_finalization: None,
    }
}

/// Spawns an `EngineBackedWorker` over an in-memory IPC pipe pair. Kept as a
/// macro because concrete test engines satisfy Tokio's `Send` check via RPITIT
/// auto-trait leakage, which generic bounds on `InferenceEngine` cannot express.
macro_rules! spawn_chat_worker {
    ($processor:expr, $engine:expr $(,)?) => {
        async {
            let engine_worker = model_serving::EngineBackedWorker::new($processor, $engine);
            let (daemon_reader, daemon_writer, worker_reader_transport, worker_writer_transport) =
                super::ipc_worker_transport::open_ipc_worker_transport();
            let worker_task =
                tokio::spawn(engine_worker.run(worker_reader_transport, worker_writer_transport));
            (daemon_reader, daemon_writer, worker_task)
        }
    };
}
pub(crate) use spawn_chat_worker;

/// Spawns an `EngineBackedWorker` and asserts the initial `ready_event()`.
macro_rules! spawn_ready_chat_worker {
    ($processor:expr, $engine:expr $(,)?) => {
        async {
            let (mut daemon_reader, daemon_writer, worker_task) =
                super::chat_request_exchange::spawn_chat_worker!($processor, $engine).await;
            assert_eq!(
                super::support::next_event(&mut daemon_reader).await,
                super::support::ready_event()
            );
            (daemon_reader, daemon_writer, worker_task)
        }
    };
}
pub(crate) use spawn_ready_chat_worker;

pub(crate) async fn expect_output_token_count<ReadTransport>(
    daemon_reader: &mut ProtocolReader<ReadTransport>,
    expected_generated_token_count: u16,
) where
    ReadTransport: AsyncRead + Unpin,
{
    assert!(matches!(
        next_event(daemon_reader).await,
        WorkerEvent::Output {
            generated_token_count,
            ..
        } if generated_token_count == expected_generated_token_count
    ));
}

pub(crate) async fn send_chat_request<WriteTransport>(
    daemon_writer: &mut ProtocolWriter<WriteTransport>,
    request_number: u64,
    seed: u64,
) where
    WriteTransport: AsyncWrite + Unpin,
{
    daemon_writer
        .send_command(&WorkerCommand::Generate(super::support::chat_command(
            request_number,
            seed,
        )))
        .await
        .expect("the worker should receive a chat request");
}

pub(crate) async fn send_cancellation<WriteTransport>(
    daemon_writer: &mut ProtocolWriter<WriteTransport>,
    request_number: u64,
) where
    WriteTransport: AsyncWrite + Unpin,
{
    daemon_writer
        .send_command(&WorkerCommand::Cancel {
            request_id: RequestId::new(request_number),
        })
        .await
        .expect("the worker should receive cancellation");
}

pub(crate) async fn expect_expert_memory_mode_changed<ReadTransport>(
    daemon_reader: &mut ProtocolReader<ReadTransport>,
    expected_expert_memory_mode: ExpertMemoryMode,
) where
    ReadTransport: AsyncRead + Unpin,
{
    assert_eq!(
        next_event(daemon_reader).await,
        WorkerEvent::ExpertMemoryModeChanged {
            expert_memory_mode: expected_expert_memory_mode,
        }
    );
}

/// The terminal event of a request that reported no astro_ssd_prompt_cache
/// activity and no reasoning tokens, which is what every scripted engine here
/// produces unless a test says otherwise.
pub(crate) fn plain_completed_event(
    request_number: u64,
    prompt_token_count: u32,
    generated_token_count: u16,
    reason: ChatGenerationCompletionReason,
) -> WorkerEvent {
    WorkerEvent::Completed {
        astro_ssd_prompt_cache_diagnostics: None,
        request_id: RequestId::new(request_number),
        prompt_token_count,
        generated_token_count,
        reasoning_token_count: 0,
        astro_ssd_prompt_cache_restored_token_count: 0,
        reason,
    }
}
