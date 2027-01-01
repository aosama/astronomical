//! Owns the one bounded FIFO admission path shared by every request kind.
//!
//! All modalities reserve the same queue and active permits before dispatch,
//! preserving serial execution, cancellation-by-future-drop, and capacity limits.

use std::sync::Arc;
use std::time::Duration;

use ipc_protocol::{
    ChatGenerationCommand, EmbeddingsCommand, ImageGenerationCommand, SpeechCommand,
    TranscriptionCommand,
};
use tokio::sync::{OwnedSemaphorePermit, mpsc, oneshot};
use tokio::time::Instant;

use crate::serving::decisions_executor::{DECISIONS_RESULT_CHANNEL_CAPACITY, DecisionsWork};
use crate::serving::{ChatGenerationStartFuture, GenerationOutcomeStartFuture};
use crate::worker::generation::slot_context_gate::requires_large_context_slot;
use crate::worker::loop_types::{ChatSlotPermits, ChatWork, QueuedChatRequest, WorkerLoopCommand};
use crate::{
    DecisionsExecutionError, DecisionsOutput, EmbeddingsExecutionError, EmbeddingsOutput,
    GenerationStartError, ImageGenerationExecutionError, ImageGenerationOutput,
    SpeechExecutionError, SpeechOutput, TranscriptionExecutionError, TranscriptionOutput,
    WorkerHandle,
};

// One slot for every possible 128-token prefill progress boundary plus the
// initial zero-progress event under Qwen3.5-MoE's 262,144-token context limit.
const MAXIMUM_PREFILL_PROGRESS_EVENT_CAPACITY: usize = 2_049;

struct AdmittedQueueSlot<ResultItem> {
    active_generation_permit: OwnedSemaphorePermit,
    large_context_slot_permit: Option<OwnedSemaphorePermit>,
    start_sender: oneshot::Sender<Result<(), GenerationStartError>>,
    result_sender: mpsc::Sender<ResultItem>,
    admitted_at: Instant,
    queue_wait_elapsed: Duration,
}

impl WorkerHandle {
    async fn admit_worker_command<ResultItem, BuildCommand>(
        &self,
        required_active_permits: u32,
        needs_large_context_slot: bool,
        result_channel_capacity: usize,
        admission_sender: Option<oneshot::Sender<()>>,
        build_command: BuildCommand,
    ) -> Result<mpsc::Receiver<ResultItem>, GenerationStartError>
    where
        BuildCommand: FnOnce(AdmittedQueueSlot<ResultItem>) -> WorkerLoopCommand,
    {
        let command_sender = self
            .command_sender
            .as_ref()
            .ok_or(GenerationStartError::WorkerUnavailable)?;
        let generation_queue_permit = Arc::clone(&self.generation_queue_permits)
            .try_acquire_owned()
            .map_err(|_| GenerationStartError::CapacityUnavailable)?;
        let admitted_at = Instant::now();
        if let Some(admission_sender) = admission_sender {
            let _admission_signal_result = admission_sender.send(());
        }
        // Strict lock order: queue -> large_context_slot -> active_generation.
        // Holding the queue permit while awaiting the large-context gate keeps
        // idleness checks and bounded queue depth accurate while letting short
        // concurrent chat requests bypass this gate into parallel slots.
        let large_context_slot_permit = if needs_large_context_slot {
            Some(
                Arc::clone(&self.large_context_slot_permits)
                    .acquire_owned()
                    .await
                    .map_err(|_| GenerationStartError::WorkerUnavailable)?,
            )
        } else {
            None
        };
        let active_generation_permit = Arc::clone(&self.active_generation_permits)
            .acquire_many_owned(required_active_permits)
            .await
            .map_err(|_| GenerationStartError::WorkerUnavailable)?;
        let queue_wait_elapsed = admitted_at.elapsed();
        drop(generation_queue_permit);

        let (result_sender, result_receiver) = mpsc::channel(result_channel_capacity);
        let (start_sender, start_receiver) = oneshot::channel();
        let command = build_command(AdmittedQueueSlot {
            active_generation_permit,
            large_context_slot_permit,
            start_sender,
            result_sender,
            admitted_at,
            queue_wait_elapsed,
        });
        command_sender
            .send(command)
            .await
            .map_err(|_| GenerationStartError::WorkerUnavailable)?;
        // Two failure layers: a closed channel means the worker loop died;
        // the inner Result is the generation admission outcome.
        match start_receiver.await {
            Ok(start_acknowledgement_outcome) => start_acknowledgement_outcome?,
            Err(_channel_closed) => return Err(GenerationStartError::WorkerUnavailable),
        }
        Ok(result_receiver)
    }

    async fn admit_exclusive_worker_command<ResultItem, BuildCommand>(
        &self,
        result_channel_capacity: usize,
        admission_sender: Option<oneshot::Sender<()>>,
        build_command: BuildCommand,
    ) -> Result<mpsc::Receiver<ResultItem>, GenerationStartError>
    where
        BuildCommand: FnOnce(AdmittedQueueSlot<ResultItem>) -> WorkerLoopCommand,
    {
        self.admit_worker_command(
            crate::worker::handle::ACTIVE_GENERATION_SLOTS as u32,
            false,
            result_channel_capacity,
            admission_sender,
            build_command,
        )
        .await
    }

    pub(in crate::worker) fn start_chat_generation_with_queue_admission(
        &self,
        chat_generation_command: ChatGenerationCommand,
        chat_work: ChatWork,
        admission_sender: Option<oneshot::Sender<()>>,
    ) -> ChatGenerationStartFuture<'_> {
        let required_active_permits =
            self.chat_slot_permit_count(&chat_generation_command.model, chat_work);
        let needs_large_context_slot =
            requires_large_context_slot(&chat_generation_command, chat_work);
        let maximum_output_tokens = chat_generation_command
            .settings
            .max_output_tokens
            .unwrap_or(u16::MAX);
        let stream_event_capacity = usize::from(maximum_output_tokens)
            .saturating_add(MAXIMUM_PREFILL_PROGRESS_EVENT_CAPACITY)
            .max(1);
        Box::pin(self.admit_worker_command(
            required_active_permits,
            needs_large_context_slot,
            stream_event_capacity,
            admission_sender,
            move |slot| WorkerLoopCommand::Generate {
                slot_permits: ChatSlotPermits {
                    active_generation_permit: slot.active_generation_permit,
                    large_context_slot_permit: slot.large_context_slot_permit,
                },
                queued_chat_request: QueuedChatRequest {
                    generation_command: chat_generation_command,
                    chat_work,
                },
                start_sender: slot.start_sender,
                stream_event_sender: slot.result_sender,
            },
        ))
    }

    pub(in crate::worker) fn start_image_generation_with_queue_admission(
        &self,
        image_generation_command: ImageGenerationCommand,
        admission_sender: Option<oneshot::Sender<()>>,
    ) -> GenerationOutcomeStartFuture<'_, ImageGenerationOutput, ImageGenerationExecutionError>
    {
        Box::pin(
            self.admit_exclusive_worker_command(1, admission_sender, |slot| {
                WorkerLoopCommand::GenerateImage {
                    active_generation_permit: slot.active_generation_permit,
                    generation_command: image_generation_command,
                    start_sender: slot.start_sender,
                    image_result_sender: slot.result_sender,
                    admitted_at: slot.admitted_at,
                    queue_wait_elapsed: slot.queue_wait_elapsed,
                }
            }),
        )
    }

    pub(in crate::worker) fn start_embeddings_generation_with_queue_admission(
        &self,
        embeddings_command: EmbeddingsCommand,
        admission_sender: Option<oneshot::Sender<()>>,
    ) -> GenerationOutcomeStartFuture<'_, EmbeddingsOutput, EmbeddingsExecutionError> {
        Box::pin(
            self.admit_exclusive_worker_command(1, admission_sender, |slot| {
                WorkerLoopCommand::GenerateEmbeddings {
                    active_generation_permit: slot.active_generation_permit,
                    embeddings_command,
                    start_sender: slot.start_sender,
                    embeddings_result_sender: slot.result_sender,
                }
            }),
        )
    }

    /// Queues one decisions request behind whatever already waits for the
    /// worker, and resolves once the worker has accepted it.
    pub(in crate::worker) fn start_decisions_generation_with_queue_admission(
        &self,
        decisions_work: DecisionsWork,
        admission_sender: Option<oneshot::Sender<()>>,
    ) -> GenerationOutcomeStartFuture<'_, DecisionsOutput, DecisionsExecutionError> {
        // Room for progress messages ahead of the result; progress is only
        // sent while at least two slots are free, so the result always has one.
        Box::pin(self.admit_exclusive_worker_command(
            DECISIONS_RESULT_CHANNEL_CAPACITY,
            admission_sender,
            |slot| WorkerLoopCommand::GenerateDecisions {
                active_generation_permit: slot.active_generation_permit,
                decisions_work,
                start_sender: slot.start_sender,
                decisions_result_sender: slot.result_sender,
            },
        ))
    }

    /// Queues one speech request behind the same permits as every other
    /// request, then hands it to the worker loop.
    pub(in crate::worker) fn start_speech_generation_with_queue_admission(
        &self,
        speech_command: SpeechCommand,
        admission_sender: Option<oneshot::Sender<()>>,
    ) -> GenerationOutcomeStartFuture<'_, SpeechOutput, SpeechExecutionError> {
        Box::pin(
            self.admit_exclusive_worker_command(1, admission_sender, |slot| {
                WorkerLoopCommand::GenerateSpeech {
                    active_generation_permit: slot.active_generation_permit,
                    speech_command,
                    start_sender: slot.start_sender,
                    speech_result_sender: slot.result_sender,
                }
            }),
        )
    }

    /// Queues one speech-to-text transcription request behind the same permits
    /// as every other request, then hands it to the worker loop.
    pub(in crate::worker) fn start_transcription_generation_with_queue_admission(
        &self,
        transcription_command: TranscriptionCommand,
        admission_sender: Option<oneshot::Sender<()>>,
    ) -> GenerationOutcomeStartFuture<'_, TranscriptionOutput, TranscriptionExecutionError> {
        Box::pin(
            self.admit_exclusive_worker_command(1, admission_sender, |slot| {
                WorkerLoopCommand::TranscribeAudio {
                    active_generation_permit: slot.active_generation_permit,
                    transcription_command,
                    start_sender: slot.start_sender,
                    transcription_result_sender: slot.result_sender,
                }
            }),
        )
    }
}
