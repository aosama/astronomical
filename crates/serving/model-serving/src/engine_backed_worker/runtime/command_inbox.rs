//! Dedicated bounded stdin command reader for `EngineBackedWorker` (#3620).
//!
//! Polling `ProtocolReader<tokio::io::Stdin>` inside `tokio::select!` against
//! `yield_now()` starves multi-chunk command frames (larger than the 64 KB
//! macOS pipe buffer) whenever an active GPU prefill or decode step runs:
//! Tokio's blocking-pool stdin reader returns `Pending` between read chunks,
//! letting `yield_now()` preempt the read before the full frame drains.
//!
//! A dedicated reader task drains complete frames off the OS pipe immediately
//! even while a GPU step is executing, while keeping at most
//! [`WORKER_COMMAND_INBOX_CAPACITY`] decoded commands buffered so worker
//! unified memory stays strictly bounded.

use ipc_protocol::{ProtocolError, ProtocolReader, WorkerCommand};
use tokio::io::AsyncRead;
use tokio::sync::mpsc;
use tokio::sync::mpsc::error::TryRecvError;
use tokio::task::JoinHandle;

/// Maximum complete `WorkerCommand` frames buffered ahead of the worker loop.
///
/// Capacity 2 accommodates one concurrent generation command plus one control
/// command (such as `Cancel` or `UpdateMlxMemoryLimit`) without pinning
/// unbounded prompt payloads inside the GPU worker's unified memory.
pub(in crate::engine_backed_worker) const WORKER_COMMAND_INBOX_CAPACITY: usize = 2;

/// Non-blocking poll result for [`WorkerCommandInbox::try_next_command`].
pub(in crate::engine_backed_worker) enum InboxPollOutcome {
    Command(Box<WorkerCommand>),
    Empty,
    Closed,
}

/// Bounded command channel backed by one dedicated protocol-reader task.
pub(in crate::engine_backed_worker) struct WorkerCommandInbox {
    command_receiver: mpsc::Receiver<Result<WorkerCommand, ProtocolError>>,
    reader_task: JoinHandle<()>,
}

impl WorkerCommandInbox {
    /// Spawns a dedicated reader task draining `command_reader` into a bounded
    /// in-memory inbox.
    pub(in crate::engine_backed_worker) fn spawn<ReadTransport>(
        mut command_reader: ProtocolReader<ReadTransport>,
    ) -> Self
    where
        ReadTransport: AsyncRead + Unpin + Send + 'static,
    {
        let (command_sender, command_receiver) = mpsc::channel(WORKER_COMMAND_INBOX_CAPACITY);
        let reader_task = tokio::spawn(async move {
            loop {
                match command_reader.next_command().await {
                    Ok(Some(worker_command)) => {
                        if command_sender.send(Ok(worker_command)).await.is_err() {
                            return;
                        }
                    }
                    Ok(None) => return,
                    Err(protocol_error) => {
                        let _ = command_sender.send(Err(protocol_error)).await;
                        return;
                    }
                }
            }
        });
        Self {
            command_receiver,
            reader_task,
        }
    }

    /// Awaits the next decoded command, returning `None` on clean EOF.
    ///
    /// Cancel-safe: wraps `mpsc::Receiver::recv` directly so idle `select!`
    /// branches never lose a command or starve a multi-chunk frame.
    pub(in crate::engine_backed_worker) async fn next_command(
        &mut self,
    ) -> Result<Option<WorkerCommand>, ProtocolError> {
        match self.command_receiver.recv().await {
            Some(Ok(worker_command)) => Ok(Some(worker_command)),
            Some(Err(protocol_error)) => Err(protocol_error),
            None => Ok(None),
        }
    }

    /// Checks for an already-drained command without blocking an active GPU
    /// serving loop.
    pub(in crate::engine_backed_worker) fn try_next_command(
        &mut self,
    ) -> Result<InboxPollOutcome, ProtocolError> {
        match self.command_receiver.try_recv() {
            Ok(Ok(worker_command)) => Ok(InboxPollOutcome::Command(Box::new(worker_command))),
            Ok(Err(protocol_error)) => Err(protocol_error),
            Err(TryRecvError::Empty) => Ok(InboxPollOutcome::Empty),
            Err(TryRecvError::Disconnected) => Ok(InboxPollOutcome::Closed),
        }
    }

    /// Yields cleanly so any ready peer write and the dedicated stdin reader
    /// task both get a turn before the next GPU step begins, without ever
    /// cancelling an in-progress multi-chunk stdin read.
    ///
    /// Two yields cover the two task hops (`peer -> reader_task -> worker`)
    /// when nothing is already queued in `command_receiver`; if a command
    /// already arrived during the previous GPU step, this returns immediately
    /// on the first `try_next_command()` with zero yields.
    pub(in crate::engine_backed_worker) async fn poll_ready_command(
        &mut self,
    ) -> Result<InboxPollOutcome, ProtocolError> {
        for _hop_index in 0..2 {
            match self.try_next_command()? {
                InboxPollOutcome::Empty => tokio::task::yield_now().await,
                non_empty_outcome => return Ok(non_empty_outcome),
            }
        }
        self.try_next_command()
    }
}

impl Drop for WorkerCommandInbox {
    fn drop(&mut self) {
        self.reader_task.abort();
    }
}

#[cfg(test)]
#[path = "command_inbox_tests.rs"]
mod command_inbox_tests;
