//! Shared transcription result types for the daemon HTTP boundary.

use tokio::sync::mpsc;
use transcription_contract::TranscriptionFailure;

/// One completed native speech-to-text transcription.
#[derive(Clone, Debug, PartialEq)]
pub struct TranscriptionOutput {
    pub text: String,
    pub detected_language: Option<String>,
    pub duration_seconds: f64,
    pub elapsed_millis: u64,
}

/// Failure delivered after a transcription request was admitted to the worker.
#[derive(Clone, Debug, PartialEq)]
pub enum TranscriptionExecutionError {
    WorkerFailure(TranscriptionFailure),
    WorkerUnavailable,
}

pub(crate) type TranscriptionResultSender =
    mpsc::Sender<Result<TranscriptionOutput, TranscriptionExecutionError>>;

/// Resolves when the caller disconnects from an in-flight transcription request.
pub(crate) async fn wait_for_transcription_disconnect(
    transcription_result_sender: Option<TranscriptionResultSender>,
) {
    let Some(transcription_result_sender) = transcription_result_sender else {
        std::future::pending::<()>().await;
        return;
    };
    transcription_result_sender.closed().await;
}
