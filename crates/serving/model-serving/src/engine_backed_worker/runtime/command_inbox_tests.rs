//! Unit and component contracts for `WorkerCommandInbox` (#3620): multi-chunk
//! frame draining over small OS-like pipe buffers, bounded backpressure, clean
//! EOF handling, and malformed-frame error propagation.

use std::time::Duration;

use ipc_protocol::{
    ChatGenerationCommand, ChatGenerationSettings, ChatMessage, ChatToolChoice, ProtocolError,
    ProtocolReader, ProtocolWriter, RequestId, WorkerCommand,
};
use tokio::io::{AsyncWriteExt, duplex};
use tokio::time::timeout;

use super::{InboxPollOutcome, WORKER_COMMAND_INBOX_CAPACITY, WorkerCommandInbox};

fn large_chat_generate_command(request_number: u64, payload_bytes: usize) -> WorkerCommand {
    WorkerCommand::Generate(ChatGenerationCommand {
        request_id: RequestId::new(request_number),
        model: "example/test-model".to_owned(),
        messages: vec![ChatMessage::User {
            content: "a".repeat(payload_bytes),
            images: Vec::new(),
        }],
        tools: Vec::new(),
        tool_choice: ChatToolChoice::Auto,
        settings: ChatGenerationSettings::with_max_output_tokens(64),
        structured_generation: None,
    })
}

#[tokio::test]
async fn should_drain_multi_chunk_command_frame_completely_without_starvation() {
    // 4 KB duplex pipe forces >150 chunked transfers for a ~600 KB command,
    // reproducing macOS's 64 KB stdin pipe splitting under heavy prompt loads.
    let (daemon_write, worker_read) = duplex(4_096);
    let mut daemon_writer = ProtocolWriter::new(daemon_write);
    let mut command_inbox = WorkerCommandInbox::spawn(ProtocolReader::new(worker_read));
    let expected_command = large_chat_generate_command(45, 600_000);
    let command_to_send = expected_command.clone();

    let writer_task = tokio::spawn(async move {
        daemon_writer
            .send_command(&command_to_send)
            .await
            .expect("multi-chunk Generate command must flush across small pipe");
        daemon_writer
    });

    // Simulate an active GPU serving loop that polls with yield_now() +
    // try_next_command() between decode steps.
    let received_command = timeout(Duration::from_secs(2), async {
        loop {
            tokio::task::yield_now().await;
            match command_inbox
                .try_next_command()
                .expect("valid large frame must not fail decoding")
            {
                InboxPollOutcome::Command(decoded_command) => break *decoded_command,
                InboxPollOutcome::Empty => tokio::time::sleep(Duration::from_millis(1)).await,
                InboxPollOutcome::Closed => panic!("inbox closed before delivering large command"),
            }
        }
    })
    .await
    .expect("reader task must finish draining multi-chunk frame without starving");

    assert_eq!(received_command, expected_command);
    let daemon_writer = writer_task
        .await
        .expect("writer task should complete cleanly");
    daemon_writer
        .close()
        .await
        .expect("closing writer should succeed");
}

#[tokio::test]
async fn should_deliver_buffered_commands_in_fifo_order_and_apply_bounded_backpressure() {
    assert_eq!(WORKER_COMMAND_INBOX_CAPACITY, 2);
    let (daemon_write, worker_read) = duplex(4_096);
    let mut daemon_writer = ProtocolWriter::new(daemon_write);
    let mut command_inbox = WorkerCommandInbox::spawn(ProtocolReader::new(worker_read));

    let commands_to_send = [
        WorkerCommand::Cancel {
            request_id: RequestId::new(1),
        },
        WorkerCommand::Cancel {
            request_id: RequestId::new(2),
        },
        WorkerCommand::Cancel {
            request_id: RequestId::new(3),
        },
    ];
    let writer_task = tokio::spawn(async move {
        for queued_command in &commands_to_send {
            daemon_writer
                .send_command(queued_command)
                .await
                .expect("command should send");
        }
        daemon_writer
    });

    for expected_id in [1_u64, 2, 3] {
        let received_command = timeout(Duration::from_secs(1), command_inbox.next_command())
            .await
            .expect("next_command should not stall")
            .expect("valid command should decode")
            .expect("stream should remain open");
        assert_eq!(
            received_command,
            WorkerCommand::Cancel {
                request_id: RequestId::new(expected_id),
            }
        );
    }
    assert!(matches!(
        command_inbox
            .try_next_command()
            .expect("polling drained inbox should succeed"),
        InboxPollOutcome::Empty
    ));
    let daemon_writer = writer_task.await.expect("writer task should finish");
    daemon_writer
        .close()
        .await
        .expect("closing writer should succeed");
}

#[tokio::test]
async fn should_report_clean_eof_and_closed_poll_outcome_after_writer_closes() {
    let (daemon_write, worker_read) = duplex(4_096);
    let daemon_writer = ProtocolWriter::new(daemon_write);
    let mut command_inbox = WorkerCommandInbox::spawn(ProtocolReader::new(worker_read));

    daemon_writer
        .close()
        .await
        .expect("closing command writer should succeed");

    let eof_outcome = timeout(Duration::from_secs(1), command_inbox.next_command())
        .await
        .expect("EOF should arrive promptly")
        .expect("clean EOF must not error");
    assert_eq!(eof_outcome, None);
    assert!(matches!(
        command_inbox
            .try_next_command()
            .expect("polling closed inbox must not error"),
        InboxPollOutcome::Closed
    ));
}

#[tokio::test]
async fn should_surface_protocol_error_for_malformed_command_frame() {
    let (mut daemon_write, worker_read) = duplex(4_096);
    let mut command_inbox = WorkerCommandInbox::spawn(ProtocolReader::new(worker_read));

    // Length-prefixed malformed JSON frame (5 bytes: "{bad!").
    daemon_write
        .write_all(&5_u32.to_be_bytes())
        .await
        .expect("frame header should write");
    daemon_write
        .write_all(b"{bad!")
        .await
        .expect("malformed body should write");
    daemon_write.flush().await.expect("flush should succeed");

    let decode_outcome = timeout(Duration::from_secs(1), command_inbox.next_command())
        .await
        .expect("malformed frame error should arrive promptly");
    assert!(matches!(
        decode_outcome,
        Err(ProtocolError::DeserializeMessage(_))
    ));
}
