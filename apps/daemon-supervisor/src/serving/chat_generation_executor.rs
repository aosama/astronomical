use std::{future::Future, pin::Pin};

use ipc_protocol::{
    ChatGenerationCommand, ChatGenerationCompletionReason, ChatGenerationFailureReason,
    ChatGenerationOutput,
};
use tokio::sync::mpsc;
use tokio::time::{Instant, sleep_until};

use crate::{WorkerControlError, WorkerHealthSnapshot};

/// Ordered application event produced by one chat request.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ChatGenerationStreamEvent {
    ReasoningFragment(String),
    TextFragment(String),
    ToolCall {
        tool_call_index: u16,
        function_name: String,
        arguments_json: String,
    },
    PrefillProgress {
        processed_tokens: u32,
        total_tokens: u32,
        elapsed_millis: u64,
        forward_prefill_chunk_elapsed_millis: Option<u64>,
        completed_prefill_chunk_tokens: Option<u32>,
        mlx_active_memory_bytes: Option<u64>,
        mlx_buffer_cache_bytes: Option<u64>,
        mlx_peak_memory_bytes: Option<u64>,
    },
    Completed {
        prompt_token_count: u32,
        generated_token_count: u16,
        reasoning_token_count: u16,
        astro_ssd_prompt_cache_restored_token_count: u32,
        reason: ChatGenerationCompletionReason,
    },
    /// What drafting did for this reply, sent just before `Completed` and
    /// only when the reply drafted. A separate event, so only the surfaces
    /// that report drafting read it.
    DraftingReport(ipc_protocol::RequestDraftingStatistics),
    Failed {
        reason: ChatGenerationFailureReason,
    },
    Error(ChatGenerationStreamErrorCode),
}

impl ChatGenerationStreamEvent {
    pub fn from_worker_output(worker_output: ChatGenerationOutput) -> Self {
        match worker_output {
            ChatGenerationOutput::Text { text } => Self::TextFragment(text),
            ChatGenerationOutput::Reasoning { text } => Self::ReasoningFragment(text),
            ChatGenerationOutput::ToolCall {
                tool_call_index,
                function_name,
                arguments_json,
            } => Self::ToolCall {
                tool_call_index,
                function_name,
                arguments_json,
            },
        }
    }
}

/// Daemon-side reason a chat stream cannot continue.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChatGenerationStreamErrorCode {
    WorkerUnavailable,
}

/// Failure before a chat stream starts.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GenerationStartError {
    CapacityUnavailable,
    ModelLoadFailed {
        model_load_failure_reason: String,
    },
    RequestTooLarge {
        actual_ipc_message_bytes: usize,
        maximum_ipc_message_bytes: usize,
    },
    WorkerUnavailable,
}

/// Boxed future returned by every chat start: the receiving end of the
/// generation event stream, or the reason the start was refused before any
/// worker work began.
pub type ChatGenerationStartFuture<'a> = Pin<
    Box<
        dyn Future<Output = Result<mpsc::Receiver<ChatGenerationStreamEvent>, GenerationStartError>>
            + Send
            + 'a,
    >,
>;

/// What a chat request asks the worker to do with its command: generate, or
/// only count the prompt tokens generation would prefill. Both share the chat
/// queue, model swap, and completion path, and differ only in the worker
/// command dispatched, so the REST surfaces and the worker loop use this one
/// kind.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChatWork {
    Generate,
    CountPromptTokens,
}

/// Starts a bounded chat stream through the one local worker.
pub trait ChatGenerationExecutor: Send + Sync + 'static {
    fn start_chat_generation(
        &self,
        generation_command: ChatGenerationCommand,
    ) -> ChatGenerationStartFuture<'_>;

    /// Signals after policy-bound work has entered the executor's immutable admission queue.
    fn start_chat_generation_with_admission_signal(
        &self,
        generation_command: ChatGenerationCommand,
        admission_sender: tokio::sync::oneshot::Sender<()>,
    ) -> ChatGenerationStartFuture<'_> {
        Box::pin(async move {
            let _admission_signal_result = admission_sender.send(());
            self.start_chat_generation(generation_command).await
        })
    }

    /// Counts the prompt tokens `count_command` would prefill, answered as one
    /// `Completed` stream event with zero generated tokens. It shares the
    /// chat admission queue. Executors without a worker cannot count, so the
    /// default refuses rather than estimating.
    fn start_chat_token_count_with_admission_signal(
        &self,
        _count_command: ChatGenerationCommand,
        admission_sender: tokio::sync::oneshot::Sender<()>,
    ) -> ChatGenerationStartFuture<'_> {
        let _admission_signal_result = admission_sender.send(());
        Box::pin(async { Err(GenerationStartError::WorkerUnavailable) })
    }

    fn worker_health_snapshot(&self) -> WorkerHealthSnapshot;
}

pub fn try_send_stream_event(
    stream_event_sender: &mpsc::Sender<ChatGenerationStreamEvent>,
    stream_event: ChatGenerationStreamEvent,
) -> Result<(), WorkerControlError> {
    match stream_event_sender.try_send(stream_event) {
        Ok(()) | Err(mpsc::error::TrySendError::Closed(_)) => Ok(()),
        Err(mpsc::error::TrySendError::Full(_)) => Err(WorkerControlError::StreamBackpressure),
    }
}

/// Waits until any active chat slot's stream channel closes and returns its
/// `RequestId` so multi-slot serving can cancel only the disconnected slot.
pub async fn wait_for_any_chat_stream_disconnect(
    stream_event_senders: &[(
        ipc_protocol::RequestId,
        mpsc::Sender<ChatGenerationStreamEvent>,
    )],
) -> ipc_protocol::RequestId {
    if stream_event_senders.is_empty() {
        std::future::pending::<ipc_protocol::RequestId>().await
    } else {
        let disconnect_futures = stream_event_senders
            .iter()
            .map(|(request_id, sender)| {
                let request_id = *request_id;
                let sender = sender.clone();
                Box::pin(async move {
                    sender.closed().await;
                    request_id
                })
            })
            .collect::<Vec<_>>();
        let (disconnected_request_id, _, _) =
            futures_util::future::select_all(disconnect_futures).await;
        disconnected_request_id
    }
}

pub async fn wait_for_deadline(deadline: Option<Instant>) {
    let Some(deadline) = deadline else {
        std::future::pending::<()>().await;
        return;
    };
    sleep_until(deadline).await;
}

#[must_use]
pub fn generation_start_rejection_reason(start_error: GenerationStartError) -> String {
    match start_error {
        GenerationStartError::CapacityUnavailable => {
            "no generation capacity is available".to_owned()
        }
        GenerationStartError::ModelLoadFailed {
            model_load_failure_reason,
        } => format!("the model could not be loaded: {model_load_failure_reason}"),
        GenerationStartError::RequestTooLarge {
            actual_ipc_message_bytes,
            maximum_ipc_message_bytes,
        } => format!(
            "the request is {actual_ipc_message_bytes} bytes but the IPC limit is {maximum_ipc_message_bytes} bytes"
        ),
        GenerationStartError::WorkerUnavailable => "the worker is unavailable".to_owned(),
    }
}
