//! Connects `WorkerRequestExecutor` to `WorkerHandle`.
//!
//! Queue ownership remains in `WorkerHandle` so chat, images, embeddings,
//! decisions and speech share one bounded FIFO admission path.

use ipc_protocol::{
    DecisionsCommand, EmbeddingsCommand, ImageGenerationCommand, SpeechCommand,
    TranscriptionCommand,
};
use tokio::sync::oneshot;

use crate::serving::GenerationOutcomeStartFuture;
use crate::serving::decisions_executor::DecisionsWork;
use crate::{
    DecisionsExecutionError, DecisionsOutput, EmbeddingsExecutionError, EmbeddingsOutput,
    ImageGenerationExecutionError, ImageGenerationOutput, SpeechExecutionError, SpeechOutput,
    TranscriptionExecutionError, TranscriptionOutput, WorkerHandle, WorkerRequestExecutor,
};

impl WorkerRequestExecutor for WorkerHandle {
    fn start_image_generation(
        &self,
        image_generation_command: ImageGenerationCommand,
    ) -> GenerationOutcomeStartFuture<'_, ImageGenerationOutput, ImageGenerationExecutionError>
    {
        self.start_image_generation_with_queue_admission(image_generation_command, None)
    }

    fn start_image_generation_with_admission_signal(
        &self,
        image_generation_command: ImageGenerationCommand,
        admission_sender: oneshot::Sender<()>,
    ) -> GenerationOutcomeStartFuture<'_, ImageGenerationOutput, ImageGenerationExecutionError>
    {
        self.start_image_generation_with_queue_admission(
            image_generation_command,
            Some(admission_sender),
        )
    }

    fn start_embeddings_generation(
        &self,
        embeddings_command: EmbeddingsCommand,
    ) -> GenerationOutcomeStartFuture<'_, EmbeddingsOutput, EmbeddingsExecutionError> {
        self.start_embeddings_generation_with_queue_admission(embeddings_command, None)
    }

    fn start_embeddings_generation_with_admission_signal(
        &self,
        embeddings_command: EmbeddingsCommand,
        admission_sender: oneshot::Sender<()>,
    ) -> GenerationOutcomeStartFuture<'_, EmbeddingsOutput, EmbeddingsExecutionError> {
        self.start_embeddings_generation_with_queue_admission(
            embeddings_command,
            Some(admission_sender),
        )
    }

    fn start_decisions_generation(
        &self,
        decisions_command: DecisionsCommand,
    ) -> GenerationOutcomeStartFuture<'_, DecisionsOutput, DecisionsExecutionError> {
        self.start_decisions_generation_with_queue_admission(
            DecisionsWork::Answer(decisions_command),
            None,
        )
    }

    fn start_training(
        &self,
        training_command: ipc_protocol::DecisionTrainingCommand,
    ) -> GenerationOutcomeStartFuture<'_, DecisionsOutput, DecisionsExecutionError> {
        self.start_decisions_generation_with_queue_admission(
            DecisionsWork::TrainHead(training_command),
            None,
        )
    }

    fn start_decisions_generation_with_admission_signal(
        &self,
        decisions_command: DecisionsCommand,
        admission_sender: oneshot::Sender<()>,
    ) -> GenerationOutcomeStartFuture<'_, DecisionsOutput, DecisionsExecutionError> {
        self.start_decisions_generation_with_queue_admission(
            DecisionsWork::Answer(decisions_command),
            Some(admission_sender),
        )
    }

    fn start_speech_generation(
        &self,
        speech_command: SpeechCommand,
    ) -> GenerationOutcomeStartFuture<'_, SpeechOutput, SpeechExecutionError> {
        self.start_speech_generation_with_queue_admission(speech_command, None)
    }

    fn start_speech_generation_with_admission_signal(
        &self,
        speech_command: SpeechCommand,
        admission_sender: oneshot::Sender<()>,
    ) -> GenerationOutcomeStartFuture<'_, SpeechOutput, SpeechExecutionError> {
        self.start_speech_generation_with_queue_admission(speech_command, Some(admission_sender))
    }

    fn start_transcription_generation(
        &self,
        transcription_command: TranscriptionCommand,
    ) -> GenerationOutcomeStartFuture<'_, TranscriptionOutput, TranscriptionExecutionError> {
        self.start_transcription_generation_with_queue_admission(transcription_command, None)
    }

    fn start_transcription_generation_with_admission_signal(
        &self,
        transcription_command: TranscriptionCommand,
        admission_sender: oneshot::Sender<()>,
    ) -> GenerationOutcomeStartFuture<'_, TranscriptionOutput, TranscriptionExecutionError> {
        self.start_transcription_generation_with_queue_admission(
            transcription_command,
            Some(admission_sender),
        )
    }
}
