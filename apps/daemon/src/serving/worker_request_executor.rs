//! Starts every worker request kind through one executor.
//!
//! Chat streams tokens on `ChatGenerationExecutor`. Images, embeddings,
//! decisions and speech share `WorkerRequestExecutor`, which extends that
//! trait, because `ApplicationState` holds one executor for every kind.
//! Default start methods leave a test executor compiling without an
//! implementation for kinds it never starts. An image still returns one
//! outcome, separate from token-streaming chat output.

use std::{future::Future, pin::Pin, time::Duration};

use ipc_protocol::{
    GeneratedImage, ImageGenerationCommand, ImageGenerationFailureReason,
    ImageGenerationResultMetadata,
};
use tokio::sync::mpsc;

use crate::{
    ChatGenerationExecutor, DecisionsExecutionError, DecisionsOutput, EmbeddingsExecutionError,
    EmbeddingsOutput, GenerationStartError, SpeechExecutionError, SpeechOutput,
    TranscriptionExecutionError, TranscriptionOutput,
};

/// One completed worker image and its reproducibility metadata.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ImageGenerationOutput {
    pub generated_image: GeneratedImage,
    pub result_metadata: ImageGenerationResultMetadata,
}

/// Failure delivered after an image request was admitted to the worker.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ImageGenerationExecutionError {
    WorkerFailure(ImageGenerationFailureReason),
    DeadlineExceeded,
    WorkerUnavailable,
}

/// Daemon-owned bounds for image execution and lack of forward progress.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ImageGenerationTimeouts {
    pub execution_timeout: Duration,
    pub progress_stall_timeout: Duration,
}

impl ImageGenerationTimeouts {
    pub const DEFAULT: Self = Self {
        execution_timeout: Duration::from_secs(15 * 60),
        progress_stall_timeout: Duration::from_secs(3 * 60),
    };

    #[must_use]
    pub const fn new(execution_timeout: Duration, progress_stall_timeout: Duration) -> Self {
        Self {
            execution_timeout,
            progress_stall_timeout,
        }
    }
}

/// Boxed future returned by every non-chat start: the receiving end of the
/// generation outcome stream, or the reason the start was refused before any
/// worker work began. The stream items stay `Result`-wrapped so a
/// mid-generation failure travels on the stream rather than the start path.
pub(crate) type GenerationOutcomeStartFuture<'a, GenerationOutcome, GenerationError> = Pin<
    Box<
        dyn Future<
                Output = Result<
                    mpsc::Receiver<Result<GenerationOutcome, GenerationError>>,
                    GenerationStartError,
                >,
            > + Send
            + 'a,
    >,
>;

/// Starts images, embeddings, decisions, training and speech through the
/// same bounded worker admission owner as chat.
pub trait WorkerRequestExecutor: ChatGenerationExecutor {
    fn start_image_generation(
        &self,
        _image_generation_command: ImageGenerationCommand,
    ) -> GenerationOutcomeStartFuture<'_, ImageGenerationOutput, ImageGenerationExecutionError>
    {
        Box::pin(async { Err(GenerationStartError::WorkerUnavailable) })
    }

    /// Signals once policy-bound work owns a place in the immutable FIFO queue.
    fn start_image_generation_with_admission_signal(
        &self,
        image_generation_command: ImageGenerationCommand,
        admission_sender: tokio::sync::oneshot::Sender<()>,
    ) -> GenerationOutcomeStartFuture<'_, ImageGenerationOutput, ImageGenerationExecutionError>
    {
        Box::pin(async move {
            let _admission_signal_result = admission_sender.send(());
            self.start_image_generation(image_generation_command).await
        })
    }

    /// Starts one native embeddings request on this executor.
    ///
    /// Embeddings share `WorkerRequestExecutor` so every request kind keeps
    /// one daemon executor object; default methods leave chat-only test
    /// executors compiling without an embeddings impl.
    fn start_embeddings_generation(
        &self,
        _embeddings_command: ipc_protocol::EmbeddingsCommand,
    ) -> GenerationOutcomeStartFuture<'_, EmbeddingsOutput, EmbeddingsExecutionError> {
        Box::pin(async { Err(GenerationStartError::WorkerUnavailable) })
    }

    /// Signals once an embeddings request owns a place in the immutable FIFO queue.
    fn start_embeddings_generation_with_admission_signal(
        &self,
        embeddings_command: ipc_protocol::EmbeddingsCommand,
        admission_sender: tokio::sync::oneshot::Sender<()>,
    ) -> GenerationOutcomeStartFuture<'_, EmbeddingsOutput, EmbeddingsExecutionError> {
        let _admission_signal_result = admission_sender.send(());
        self.start_embeddings_generation(embeddings_command)
    }

    /// Starts one decisions request on this executor.
    ///
    /// Decisions share `WorkerRequestExecutor` for the same reason embeddings
    /// do; the default leaves test executors compiling without a decisions impl.
    fn start_decisions_generation(
        &self,
        _decisions_command: ipc_protocol::DecisionsCommand,
    ) -> GenerationOutcomeStartFuture<'_, DecisionsOutput, DecisionsExecutionError> {
        Box::pin(async { Err(GenerationStartError::WorkerUnavailable) })
    }

    /// Starts training the decision model's final layers; progress and
    /// then the trained head arrive on the returned channel. The default
    /// leaves test executors compiling without a training impl.
    fn start_training(
        &self,
        _training_command: ipc_protocol::DecisionTrainingCommand,
    ) -> GenerationOutcomeStartFuture<'_, DecisionsOutput, DecisionsExecutionError> {
        Box::pin(async { Err(GenerationStartError::WorkerUnavailable) })
    }

    /// Signals once a decisions request owns a place in the immutable FIFO queue.
    fn start_decisions_generation_with_admission_signal(
        &self,
        decisions_command: ipc_protocol::DecisionsCommand,
        admission_sender: tokio::sync::oneshot::Sender<()>,
    ) -> GenerationOutcomeStartFuture<'_, DecisionsOutput, DecisionsExecutionError> {
        let _admission_signal_result = admission_sender.send(());
        self.start_decisions_generation(decisions_command)
    }

    /// Starts one speech request on this executor.
    ///
    /// Speech shares `WorkerRequestExecutor` for the same reason embeddings
    /// and decisions do; the default leaves test executors compiling without
    /// a speech impl.
    fn start_speech_generation(
        &self,
        _speech_command: ipc_protocol::SpeechCommand,
    ) -> GenerationOutcomeStartFuture<'_, SpeechOutput, SpeechExecutionError> {
        Box::pin(async { Err(GenerationStartError::WorkerUnavailable) })
    }

    /// Signals once a speech request owns a place in the immutable FIFO queue.
    fn start_speech_generation_with_admission_signal(
        &self,
        speech_command: ipc_protocol::SpeechCommand,
        admission_sender: tokio::sync::oneshot::Sender<()>,
    ) -> GenerationOutcomeStartFuture<'_, SpeechOutput, SpeechExecutionError> {
        let _admission_signal_result = admission_sender.send(());
        self.start_speech_generation(speech_command)
    }

    /// Starts one speech-to-text transcription request on this executor.
    fn start_transcription_generation(
        &self,
        _transcription_command: ipc_protocol::TranscriptionCommand,
    ) -> GenerationOutcomeStartFuture<'_, TranscriptionOutput, TranscriptionExecutionError> {
        Box::pin(async { Err(GenerationStartError::WorkerUnavailable) })
    }

    /// Signals once a transcription request owns a place in the immutable FIFO queue.
    fn start_transcription_generation_with_admission_signal(
        &self,
        transcription_command: ipc_protocol::TranscriptionCommand,
        admission_sender: tokio::sync::oneshot::Sender<()>,
    ) -> GenerationOutcomeStartFuture<'_, TranscriptionOutput, TranscriptionExecutionError> {
        let _admission_signal_result = admission_sender.send(());
        self.start_transcription_generation(transcription_command)
    }
}

pub(crate) async fn wait_for_image_disconnect(
    image_result_sender: Option<
        mpsc::Sender<Result<ImageGenerationOutput, ImageGenerationExecutionError>>,
    >,
) {
    let Some(image_result_sender) = image_result_sender else {
        std::future::pending::<()>().await;
        return;
    };
    image_result_sender.closed().await;
}
