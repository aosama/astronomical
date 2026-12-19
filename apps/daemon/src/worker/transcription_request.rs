//! Speech-to-text transcription as a single-shot request kind admitted through
//! the shared worker queue.

use std::sync::{Arc, RwLock};

use ipc_protocol::{RequestId, TranscriptionCommand};

use crate::worker::loop_types::{
    ActiveTranscriptionGeneration, ActiveWorkerRequest, WorkerLoopRuntime,
};
use crate::worker::request_kind_admission::{AdmittedRequest, RequestKind};
use crate::{
    TranscriptionExecutionError, TranscriptionOutput, WorkerActivity, WorkerControlError,
    WorkerHealthSnapshot, WorkerProcess,
};

pub(in crate::worker) struct TranscriptionRequestKind;

impl RequestKind for TranscriptionRequestKind {
    type Work = TranscriptionCommand;
    type ResultMessage = Result<TranscriptionOutput, TranscriptionExecutionError>;
    type RequestBounds = ();
    const COMMAND_NAME: &'static str = "TranscribeAudio";
    const STARTED_ACTIVITY: WorkerActivity = WorkerActivity::Idle;

    fn requested_model(transcription_command: &TranscriptionCommand) -> &str {
        &transcription_command.model
    }

    fn request_id(transcription_command: &TranscriptionCommand) -> RequestId {
        transcription_command.request_id
    }

    fn request_bounds(_transcription_command: &TranscriptionCommand, _runtime: &WorkerLoopRuntime) {
    }

    fn resident_model_accepts(
        health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
        _transcription_command: &TranscriptionCommand,
    ) -> bool {
        health_snapshot.read().ok().is_some_and(|snapshot| {
            snapshot
                .ready_model_capabilities
                .as_ref()
                .and_then(|capabilities| capabilities.transcription.as_ref())
                .is_some()
        })
    }

    async fn dispatch(
        worker_process: &mut WorkerProcess,
        transcription_command: TranscriptionCommand,
    ) -> Result<(), WorkerControlError> {
        worker_process
            .start_transcription_generation(transcription_command)
            .await
    }

    fn active_request(
        admitted_request: AdmittedRequest<Self::ResultMessage>,
        _request_bounds: (),
    ) -> ActiveWorkerRequest {
        ActiveWorkerRequest::Transcription(ActiveTranscriptionGeneration::from_admitted(
            admitted_request,
        ))
    }
}
