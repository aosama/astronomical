//! Full-duplex stdin/stdout IPC transport for one local inference worker
//! (#3620).
//!
//! Writing a large command frame (up to `MAX_IPC_FRAME_BYTES`, 32 MB) across a
//! 64 KB OS pipe can block until the worker drains stdin. If the daemon stops
//! reading worker stdout while awaiting that write, a worker emitting progress
//! or token events can fill stdout's 64 KB pipe at the same time and trigger a
//! bidirectional pipe deadlock.
//!
//! [`FullDuplexWorkerIpc`] drives `event_reader.next_event()` concurrently
//! while flushing a command write, buffering up to
//! [`MAX_BUFFERED_WORKER_EVENTS`] incoming events in exact FIFO order for the
//! daemon's event loop to consume on subsequent `next_event()` calls.

use std::collections::VecDeque;
use std::time::Duration;

use ipc_protocol::{ProtocolError, ProtocolReader, ProtocolWriter, WorkerCommand, WorkerEvent};
use tokio::io::{AsyncRead, AsyncWrite};

/// Maximum incoming worker events buffered during an active stdin command write.
pub(crate) const MAX_BUFFERED_WORKER_EVENTS: usize = 1_024;

/// Failure returned by [`FullDuplexWorkerIpc::send_command_with_timeout`].
#[derive(Debug)]
pub(crate) enum FullDuplexCommandWriteError {
    WriterClosed,
    Timeout { command_timeout_millis: u128 },
    Protocol(ProtocolError),
}

/// Full-duplex framed command writer + event reader over two unidirectional
/// streams (such as child stdin and stdout).
pub(crate) struct FullDuplexWorkerIpc<WriteTransport, ReadTransport> {
    command_writer: Option<ProtocolWriter<WriteTransport>>,
    event_reader: ProtocolReader<ReadTransport>,
    buffered_events: VecDeque<WorkerEvent>,
    pending_event_error: Option<ProtocolError>,
    event_stream_closed: bool,
}

impl<WriteTransport, ReadTransport> FullDuplexWorkerIpc<WriteTransport, ReadTransport>
where
    WriteTransport: AsyncWrite + Unpin,
    ReadTransport: AsyncRead + Unpin,
{
    pub(crate) fn new(write_transport: WriteTransport, read_transport: ReadTransport) -> Self {
        Self {
            command_writer: Some(ProtocolWriter::new(write_transport)),
            event_reader: ProtocolReader::new(read_transport),
            buffered_events: VecDeque::new(),
            pending_event_error: None,
            event_stream_closed: false,
        }
    }

    /// Flushes `worker_command` within `command_write_timeout` while
    /// concurrently draining worker stdout frames so neither OS pipe can fill
    /// and deadlock the other.
    pub(crate) async fn send_command_with_timeout(
        &mut self,
        worker_command: &WorkerCommand,
        command_write_timeout: Duration,
    ) -> Result<(), FullDuplexCommandWriteError> {
        let Self {
            command_writer,
            event_reader,
            buffered_events,
            pending_event_error,
            event_stream_closed,
        } = self;
        let Some(command_writer) = command_writer.as_mut() else {
            return Err(FullDuplexCommandWriteError::WriterClosed);
        };
        let send_command_future = command_writer.send_command(worker_command);
        tokio::pin!(send_command_future);
        let write_deadline = tokio::time::sleep(command_write_timeout);
        tokio::pin!(write_deadline);

        loop {
            let should_drain_events = pending_event_error.is_none()
                && !*event_stream_closed
                && buffered_events.len() < MAX_BUFFERED_WORKER_EVENTS;
            tokio::select! {
                biased;
                write_outcome = &mut send_command_future => {
                    return write_outcome.map_err(FullDuplexCommandWriteError::Protocol);
                }
                event_outcome = event_reader.next_event(), if should_drain_events => {
                    record_drained_event_outcome(
                        event_outcome,
                        buffered_events,
                        pending_event_error,
                        event_stream_closed,
                    );
                }
                () = &mut write_deadline => {
                    return Err(FullDuplexCommandWriteError::Timeout {
                        command_timeout_millis: command_write_timeout.as_millis(),
                    });
                }
            }
        }
    }

    /// Returns the next worker event in exact FIFO order, draining any events
    /// captured during earlier command writes before reading the transport.
    pub(crate) async fn next_event(&mut self) -> Result<Option<WorkerEvent>, ProtocolError> {
        if let Some(buffered_event) = self.buffered_events.pop_front() {
            return Ok(Some(buffered_event));
        }
        if let Some(protocol_error) = self.pending_event_error.take() {
            return Err(protocol_error);
        }
        if self.event_stream_closed {
            return Ok(None);
        }
        self.event_reader.next_event().await
    }

    /// Detaches and closes the command writer to deliver EOF to worker stdin.
    pub(crate) async fn close_command_writer(&mut self) -> Option<Result<(), ProtocolError>> {
        let command_writer = self.command_writer.take()?;
        Some(command_writer.close().await)
    }
}

fn record_drained_event_outcome(
    event_outcome: Result<Option<WorkerEvent>, ProtocolError>,
    buffered_events: &mut VecDeque<WorkerEvent>,
    pending_event_error: &mut Option<ProtocolError>,
    event_stream_closed: &mut bool,
) {
    match event_outcome {
        Ok(Some(worker_event)) => buffered_events.push_back(worker_event),
        Ok(None) => *event_stream_closed = true,
        Err(protocol_error) => *pending_event_error = Some(protocol_error),
    }
}

#[cfg(test)]
#[path = "full_duplex_ipc_tests.rs"]
mod full_duplex_ipc_tests;
