//! Unit and component contracts for `FullDuplexWorkerIpc` (#3620): proves
//! large stdin writes cannot deadlock against concurrent stdout event bursts,
//! preserves FIFO event order, and surfaces timeouts, EOF, and frame-cap
//! errors cleanly.

use std::time::Duration;

use ipc_protocol::{
    ChatGenerationCompletionReason, MAX_IPC_FRAME_BYTES, ProtocolError, ProtocolReader,
    ProtocolWriter, RequestId, WorkerCommand, WorkerEvent, WorkerPromptProcessingPhase,
};
use tokio::io::duplex;
use tokio::time::timeout;

use super::{FullDuplexCommandWriteError, FullDuplexWorkerIpc};
use crate::worker::loop_types_tests::test_chat_generation_command;

fn chat_generate_command(request_number: u64, payload_bytes: usize) -> WorkerCommand {
    WorkerCommand::Generate(test_chat_generation_command(
        request_number,
        "example/test-model",
        "p".repeat(payload_bytes),
        32,
    ))
}

fn prefill_progress_event(request_id: RequestId, processed_tokens: u32) -> WorkerEvent {
    WorkerEvent::PrefillProgress {
        request_id,
        prompt_processing_phase: WorkerPromptProcessingPhase::Target,
        processed_tokens,
        total_tokens: 1_000,
        elapsed_millis: u64::from(processed_tokens),
        forward_prefill_chunk_elapsed_millis: Some(1),
        completed_prefill_chunk_tokens: Some(1),
        mlx_memory_snapshot: None,
        expert_residency: None,
        prompt_layer_progress: None,
    }
}

fn completed_event(request_id: RequestId) -> WorkerEvent {
    WorkerEvent::Completed {
        request_id,
        prompt_token_count: 1_000,
        generated_token_count: 1,
        reasoning_token_count: 0,
        astro_ssd_prompt_cache_restored_token_count: 0,
        astro_ssd_prompt_cache_diagnostics: None,
        reason: ChatGenerationCompletionReason::EndOfSequence,
    }
}

async fn assert_fifo_prefill_events<WriteTransport, ReadTransport>(
    full_duplex_ipc: &mut FullDuplexWorkerIpc<WriteTransport, ReadTransport>,
    active_request_id: RequestId,
    burst_event_count: u32,
) where
    WriteTransport: tokio::io::AsyncWrite + Unpin,
    ReadTransport: tokio::io::AsyncRead + Unpin,
{
    for expected_step in 1..=burst_event_count {
        let drained_event = timeout(Duration::from_secs(1), full_duplex_ipc.next_event())
            .await
            .expect("buffered event should return immediately")
            .expect("buffered event must not error")
            .expect("buffered event must be present");
        assert!(matches!(
            drained_event,
            WorkerEvent::PrefillProgress {
                request_id,
                processed_tokens,
                ..
            } if request_id == active_request_id && processed_tokens == expected_step
        ));
    }
}

#[tokio::test]
async fn should_flush_large_command_while_draining_concurrent_worker_events_in_fifo_order() {
    // Both unidirectional pipes are 4 KB. The worker deliberately writes 120
    // events (~15 KB+) to stdout BEFORE reading the 260 KB command from stdin.
    // A half-duplex writer deadlocks here; FullDuplexWorkerIpc drains stdout
    // concurrently and preserves exact FIFO order.
    let (daemon_stdin_write, worker_stdin_read) = duplex(4_096);
    let (worker_stdout_write, daemon_stdout_read) = duplex(4_096);
    let mut full_duplex_ipc = FullDuplexWorkerIpc::new(daemon_stdin_write, daemon_stdout_read);
    let burst_event_count = 120_u32;
    let active_request_id = RequestId::new(44);
    let incoming_command = chat_generate_command(45, 260_000);
    let expected_command = incoming_command.clone();

    let worker_peer_task = tokio::spawn(async move {
        let mut peer_event_writer = ProtocolWriter::new(worker_stdout_write);
        let mut peer_command_reader = ProtocolReader::new(worker_stdin_read);
        for progress_step in 1..=burst_event_count {
            peer_event_writer
                .send_event(&prefill_progress_event(active_request_id, progress_step))
                .await
                .expect("daemon must drain stdout while flushing stdin");
        }
        let received_command = peer_command_reader
            .next_command()
            .await
            .expect("peer should decode large command")
            .expect("stdin must remain open");
        assert_eq!(received_command, expected_command);
        peer_event_writer
            .send_event(&completed_event(active_request_id))
            .await
            .expect("post-write completion event should send");
    });

    full_duplex_ipc
        .send_command_with_timeout(&incoming_command, Duration::from_secs(2))
        .await
        .expect("full-duplex send must not deadlock against stdout burst");

    assert_fifo_prefill_events(&mut full_duplex_ipc, active_request_id, burst_event_count).await;
    let terminal_event = timeout(Duration::from_secs(1), full_duplex_ipc.next_event())
        .await
        .expect("post-write event should arrive")
        .expect("post-write event must decode")
        .expect("stdout should emit Completed");
    assert!(matches!(
        terminal_event,
        WorkerEvent::Completed {
            request_id,
            reason: ChatGenerationCompletionReason::EndOfSequence,
            ..
        } if request_id == active_request_id
    ));
    worker_peer_task
        .await
        .expect("worker peer task should complete cleanly");
}

#[tokio::test]
async fn should_surface_event_eof_observed_during_command_write_on_next_event() {
    let (daemon_stdin_write, worker_stdin_read) = duplex(4_096);
    let (worker_stdout_write, daemon_stdout_read) = duplex(4_096);
    let mut full_duplex_ipc = FullDuplexWorkerIpc::new(daemon_stdin_write, daemon_stdout_read);
    let command = chat_generate_command(7, 32_000);

    let worker_peer_task = tokio::spawn(async move {
        drop(worker_stdout_write);
        let mut peer_command_reader = ProtocolReader::new(worker_stdin_read);
        let _ = peer_command_reader.next_command().await;
    });

    full_duplex_ipc
        .send_command_with_timeout(&command, Duration::from_secs(1))
        .await
        .expect("command write should succeed even after peer closes stdout");
    worker_peer_task
        .await
        .expect("peer task should finish cleanly");

    let eof_event = full_duplex_ipc
        .next_event()
        .await
        .expect("clean stdout EOF should not error");
    assert_eq!(eof_event, None);
}

#[tokio::test]
async fn should_time_out_when_peer_stalls_without_draining_large_command() {
    let (daemon_stdin_write, _stalled_worker_stdin_read) = duplex(4_096);
    let (_worker_stdout_write, daemon_stdout_read) = duplex(4_096);
    let mut full_duplex_ipc = FullDuplexWorkerIpc::new(daemon_stdin_write, daemon_stdout_read);
    let large_command = chat_generate_command(99, 64_000);

    let write_outcome = full_duplex_ipc
        .send_command_with_timeout(&large_command, Duration::from_millis(50))
        .await;

    assert!(matches!(
        write_outcome,
        Err(FullDuplexCommandWriteError::Timeout {
            command_timeout_millis: 50,
        })
    ));
}

#[tokio::test]
async fn should_return_writer_closed_after_closing_command_writer() {
    let (daemon_stdin_write, _worker_stdin_read) = duplex(4_096);
    let (_worker_stdout_write, daemon_stdout_read) = duplex(4_096);
    let mut full_duplex_ipc = FullDuplexWorkerIpc::new(daemon_stdin_write, daemon_stdout_read);

    assert!(full_duplex_ipc.close_command_writer().await.is_some());
    assert!(full_duplex_ipc.close_command_writer().await.is_none());

    let write_outcome = full_duplex_ipc
        .send_command_with_timeout(
            &WorkerCommand::Cancel {
                request_id: RequestId::new(1),
            },
            Duration::from_millis(50),
        )
        .await;
    assert!(matches!(
        write_outcome,
        Err(FullDuplexCommandWriteError::WriterClosed)
    ));
}

#[tokio::test]
async fn should_reject_oversized_command_frame_as_protocol_error() {
    let (daemon_stdin_write, _worker_stdin_read) = duplex(4_096);
    let (_worker_stdout_write, daemon_stdout_read) = duplex(4_096);
    let mut full_duplex_ipc = FullDuplexWorkerIpc::new(daemon_stdin_write, daemon_stdout_read);
    let oversized_command = chat_generate_command(100, MAX_IPC_FRAME_BYTES + 128);

    let write_outcome = full_duplex_ipc
        .send_command_with_timeout(&oversized_command, Duration::from_secs(1))
        .await;
    assert!(matches!(
        write_outcome,
        Err(FullDuplexCommandWriteError::Protocol(
            ProtocolError::OutgoingMessageTooLarge {
                maximum_message_bytes: MAX_IPC_FRAME_BYTES,
                ..
            }
        ))
    ));
}
