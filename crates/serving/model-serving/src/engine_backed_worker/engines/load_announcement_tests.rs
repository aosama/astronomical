use engine_core::PreparedInferenceRequest;
use engine_core::inference_engine::{
    EngineGenerationStart, EngineLoadResult, GeneratedToken, GenerationFinalization,
    InferenceEngine, InferenceEngineError, LoadProgressUpdate,
};
use ipc_protocol::{
    ModelLoadInFlight, ModelLoadStage, ProtocolReader, ProtocolWriter, RequestId, WorkerEvent,
};
use tokio::io::duplex;
use tokio::sync::mpsc::UnboundedSender;

use super::{
    announce_load_started, load_engine_reporting_progress, start_generation_reporting_progress,
};

const LOADING_MODEL_ID: &str = "loading-model";

struct UnusedLoadTestRequest;

impl PreparedInferenceRequest for UnusedLoadTestRequest {
    fn prompt_token_count(&self) -> usize {
        0
    }

    fn effective_max_output_tokens(&self) -> u16 {
        1
    }
}

struct ProgressReportingEngine {
    updates: Vec<LoadProgressUpdate>,
    should_fail: bool,
}

impl InferenceEngine for ProgressReportingEngine {
    type Request = UnusedLoadTestRequest;

    async fn load(&mut self) -> Result<EngineLoadResult, InferenceEngineError> {
        tokio::task::yield_now().await;
        if self.should_fail {
            return Err(InferenceEngineError::EngineBusy);
        }
        Ok(EngineLoadResult::new())
    }

    async fn load_with_progress(
        &mut self,
        progress_sender: Option<UnboundedSender<LoadProgressUpdate>>,
    ) -> Result<EngineLoadResult, InferenceEngineError> {
        if let Some(sender) = progress_sender {
            for update in &self.updates {
                let _ = sender.send(update.clone());
            }
            // Drop the sender before awaiting load so tests cover the closed-channel path.
            drop(sender);
        }
        self.load().await
    }

    async fn start_generation(
        &mut self,
        _request: UnusedLoadTestRequest,
    ) -> Result<EngineGenerationStart, InferenceEngineError> {
        tokio::task::yield_now().await;
        if self.should_fail {
            return Err(InferenceEngineError::EngineBusy);
        }
        Ok(EngineGenerationStart::new(0))
    }

    async fn start_generation_with_progress(
        &mut self,
        request: UnusedLoadTestRequest,
        progress_sender: Option<UnboundedSender<LoadProgressUpdate>>,
    ) -> Result<EngineGenerationStart, InferenceEngineError> {
        if let Some(sender) = progress_sender {
            for update in &self.updates {
                let _ = sender.send(update.clone());
            }
            drop(sender);
        }
        self.start_generation(request).await
    }

    async fn decode_next_token(
        &mut self,
        _request_id: RequestId,
    ) -> Result<GeneratedToken, InferenceEngineError> {
        unreachable!("load announcement tests do not decode tokens")
    }

    async fn inject_input_tokens(
        &mut self,
        _request_id: RequestId,
        _token_ids: Vec<u32>,
    ) -> Result<(), InferenceEngineError> {
        unreachable!("load announcement tests do not inject tokens")
    }

    async fn cancel_generation(
        &mut self,
        _request_id: RequestId,
    ) -> Result<GenerationFinalization, InferenceEngineError> {
        unreachable!("load announcement tests do not cancel generation")
    }
}

async fn collect_load_reports<Engine: InferenceEngine>(
    engine: &mut Engine,
    model_id: Option<&str>,
) -> (
    Result<EngineLoadResult, InferenceEngineError>,
    Vec<ModelLoadInFlight>,
) {
    let (event_writer_transport, event_reader_transport) = duplex(64 * 1024);
    let mut event_writer = ProtocolWriter::new(event_writer_transport);
    let load_outcome = load_engine_reporting_progress(engine, model_id, &mut event_writer)
        .await
        .expect("transport stays open");
    drop(event_writer);

    let mut event_reader = ProtocolReader::new(event_reader_transport);
    let mut reports = Vec::new();
    while let Some(event) = event_reader
        .next_event()
        .await
        .expect("events decode cleanly")
    {
        match event {
            WorkerEvent::ModelLoadInFlight {
                model_load_in_flight,
            } => reports.push(model_load_in_flight),
            unexpected_event => panic!("unexpected event: {unexpected_event:?}"),
        }
    }
    (load_outcome, reports)
}

async fn announced_report(model_id: Option<&str>) -> ModelLoadInFlight {
    let (event_writer_transport, event_reader_transport) = duplex(64 * 1024);
    let mut event_writer = ProtocolWriter::new(event_writer_transport);
    announce_load_started(model_id, &mut event_writer)
        .await
        .expect("the daemon hears the announcement");
    drop(event_writer);
    let mut event_reader = ProtocolReader::new(event_reader_transport);
    match event_reader.next_event().await {
        Ok(Some(WorkerEvent::ModelLoadInFlight {
            model_load_in_flight,
        })) => model_load_in_flight,
        unexpected_event => panic!("unexpected event: {unexpected_event:?}"),
    }
}

#[tokio::test]
async fn should_name_the_model_being_loaded() {
    assert_eq!(
        announced_report(Some(LOADING_MODEL_ID)).await,
        ModelLoadInFlight::for_model(LOADING_MODEL_ID)
    );
}

#[tokio::test]
async fn should_leave_the_report_unnamed_when_the_model_is_not_known() {
    assert_eq!(announced_report(None).await, ModelLoadInFlight::unnamed());
}

#[tokio::test]
async fn should_end_with_an_error_when_the_daemon_can_no_longer_be_reached() {
    let (event_writer_transport, event_reader_transport) = duplex(64 * 1024);
    drop(event_reader_transport);
    let mut event_writer = ProtocolWriter::new(event_writer_transport);

    assert!(
        announce_load_started(Some(LOADING_MODEL_ID), &mut event_writer)
            .await
            .is_err()
    );
}

#[tokio::test]
async fn should_forward_discrete_load_progress_updates_to_the_daemon() {
    let mut engine = ProgressReportingEngine {
        updates: vec![
            LoadProgressUpdate::model_load(0, 4, 0, Some(ModelLoadStage::CompilingNeuralEngine)),
            LoadProgressUpdate::model_load(
                2,
                4,
                1_500,
                Some(ModelLoadStage::CompilingNeuralEngine),
            ),
            LoadProgressUpdate::model_load(
                3,
                4,
                3_500,
                Some(ModelLoadStage::CompilingNeuralEngine),
            ),
            LoadProgressUpdate::model_load(4, 4, 4_000, None),
        ],
        should_fail: false,
    };

    let (load_outcome, reports) = collect_load_reports(&mut engine, Some(LOADING_MODEL_ID)).await;

    assert!(load_outcome.is_ok());
    assert_eq!(
        reports,
        vec![
            ModelLoadInFlight::for_model(LOADING_MODEL_ID),
            // Warm progress ticks under 3 s remain generic "Loading" rather than
            // falsely claiming Neural Engine compilation on cached reloads.
            ModelLoadInFlight::for_model(LOADING_MODEL_ID).with_progress(0, 4, 0),
            ModelLoadInFlight::for_model(LOADING_MODEL_ID).with_progress(2, 4, 1_500),
            ModelLoadInFlight::for_model(LOADING_MODEL_ID)
                .with_stage(ModelLoadStage::CompilingNeuralEngine)
                .with_progress(3, 4, 3_500),
            ModelLoadInFlight::for_model(LOADING_MODEL_ID).with_progress(4, 4, 4_000),
        ]
    );
}

#[tokio::test]
async fn should_emit_only_the_opening_announcement_when_engine_reports_no_progress() {
    let mut engine = ProgressReportingEngine {
        updates: Vec::new(),
        should_fail: false,
    };

    let (load_outcome, reports) = collect_load_reports(&mut engine, Some(LOADING_MODEL_ID)).await;

    assert!(load_outcome.is_ok());
    assert_eq!(
        reports,
        vec![ModelLoadInFlight::for_model(LOADING_MODEL_ID)]
    );
}

#[tokio::test]
async fn should_propagate_load_failure_after_forwarding_partial_progress() {
    let mut engine = ProgressReportingEngine {
        updates: vec![LoadProgressUpdate::model_load(1, 4, 400, None)],
        should_fail: true,
    };

    let (load_outcome, reports) = collect_load_reports(&mut engine, Some(LOADING_MODEL_ID)).await;

    assert!(load_outcome.is_err());
    assert_eq!(
        reports,
        vec![
            ModelLoadInFlight::for_model(LOADING_MODEL_ID),
            ModelLoadInFlight::for_model(LOADING_MODEL_ID).with_progress(1, 4, 400),
        ]
    );
}

async fn collect_start_generation_reports(
    engine: &mut ProgressReportingEngine,
    model_id: Option<&str>,
) -> (
    Result<EngineGenerationStart, InferenceEngineError>,
    Vec<ModelLoadInFlight>,
) {
    let (event_writer_transport, event_reader_transport) = duplex(64 * 1024);
    let mut event_writer = ProtocolWriter::new(event_writer_transport);
    let start_outcome = start_generation_reporting_progress(
        engine,
        UnusedLoadTestRequest,
        model_id,
        RequestId::new(7),
        &mut event_writer,
    )
    .await
    .expect("transport stays open");
    drop(event_writer);

    let mut event_reader = ProtocolReader::new(event_reader_transport);
    let mut reports = Vec::new();
    while let Some(event) = event_reader
        .next_event()
        .await
        .expect("events decode cleanly")
    {
        match event {
            WorkerEvent::ModelLoadInFlight {
                model_load_in_flight,
            } => reports.push(model_load_in_flight),
            unexpected_event => panic!("unexpected event: {unexpected_event:?}"),
        }
    }
    (start_outcome, reports)
}

#[tokio::test]
async fn should_forward_lazy_compilation_progress_during_start_generation() {
    let mut engine = ProgressReportingEngine {
        updates: vec![
            LoadProgressUpdate::model_load(0, 5, 0, Some(ModelLoadStage::CompilingNeuralEngine)),
            LoadProgressUpdate::model_load(
                5,
                5,
                12_000,
                Some(ModelLoadStage::CompilingNeuralEngine),
            ),
        ],
        should_fail: false,
    };

    let (start_outcome, reports) =
        collect_start_generation_reports(&mut engine, Some(LOADING_MODEL_ID)).await;

    assert!(start_outcome.is_ok());
    assert_eq!(
        reports,
        vec![
            ModelLoadInFlight::for_model(LOADING_MODEL_ID).with_progress(0, 5, 0),
            ModelLoadInFlight::for_model(LOADING_MODEL_ID)
                .with_stage(ModelLoadStage::CompilingNeuralEngine)
                .with_progress(5, 5, 12_000),
        ]
    );
}

#[tokio::test]
async fn should_escalate_to_compiling_neural_engine_on_heartbeat_after_threshold() {
    let (event_writer_transport, event_reader_transport) = duplex(64 * 1024);
    let mut event_writer = ProtocolWriter::new(event_writer_transport);
    let (progress_sender, progress_receiver) = tokio::sync::mpsc::unbounded_channel();
    progress_sender
        .send(LoadProgressUpdate::model_load(
            0,
            4,
            0,
            Some(ModelLoadStage::CompilingNeuralEngine),
        ))
        .expect("opening progress sends");

    let operation = async move {
        tokio::time::sleep(std::time::Duration::from_millis(80)).await;
        drop(progress_sender);
        Ok::<(), InferenceEngineError>(())
    };
    let outcome = super::drive_future_reporting_progress_with_intervals(
        operation,
        Some(LOADING_MODEL_ID),
        None,
        progress_receiver,
        &mut event_writer,
        std::time::Duration::from_millis(15),
        std::time::Duration::from_millis(35),
    )
    .await
    .expect("transport stays open");
    assert!(outcome.is_ok());
    drop(event_writer);

    let mut event_reader = ProtocolReader::new(event_reader_transport);
    let mut reports = Vec::new();
    while let Some(WorkerEvent::ModelLoadInFlight {
        model_load_in_flight,
    }) = event_reader.next_event().await.expect("events decode")
    {
        reports.push(model_load_in_flight);
    }
    assert!(
        reports.first().is_some_and(|report| report.stage.is_none()),
        "initial update below threshold must report generic Loading: {reports:?}"
    );
    assert!(
        reports
            .iter()
            .any(|report| report.stage == Some(ModelLoadStage::CompilingNeuralEngine)),
        "heartbeat after compile threshold must escalate to CompilingNeuralEngine: {reports:?}"
    );
}

#[tokio::test]
async fn should_emit_no_load_events_when_start_generation_is_warm() {
    let mut engine = ProgressReportingEngine {
        updates: Vec::new(),
        should_fail: false,
    };

    let (start_outcome, reports) =
        collect_start_generation_reports(&mut engine, Some(LOADING_MODEL_ID)).await;

    assert!(start_outcome.is_ok());
    assert!(reports.is_empty());
}

#[tokio::test]
async fn should_forward_prompt_preparation_progress_events_with_request_id() {
    let mut engine = ProgressReportingEngine {
        updates: vec![
            LoadProgressUpdate::prompt_preparation(
                ipc_protocol::PromptPreparationStage::RestoringAstroSsdPromptCache,
                12,
                39,
                420,
            ),
            LoadProgressUpdate::prompt_preparation(
                ipc_protocol::PromptPreparationStage::EncodingImages,
                3,
                18,
                5_200,
            ),
        ],
        should_fail: false,
    };
    let (event_writer_transport, event_reader_transport) = duplex(64 * 1024);
    let mut event_writer = ProtocolWriter::new(event_writer_transport);
    let start_outcome = start_generation_reporting_progress(
        &mut engine,
        UnusedLoadTestRequest,
        Some(LOADING_MODEL_ID),
        RequestId::new(99),
        &mut event_writer,
    )
    .await
    .expect("transport stays open");
    assert!(start_outcome.is_ok());
    drop(event_writer);

    let mut event_reader = ProtocolReader::new(event_reader_transport);
    let mut events = Vec::new();
    while let Some(event) = event_reader.next_event().await.expect("events decode") {
        events.push(event);
    }
    assert_eq!(
        events,
        vec![
            WorkerEvent::PromptPreparationProgress {
                request_id: RequestId::new(99),
                stage: ipc_protocol::PromptPreparationStage::RestoringAstroSsdPromptCache,
                completed_units: 12,
                total_units: 39,
                elapsed_millis: 420,
            },
            WorkerEvent::PromptPreparationProgress {
                request_id: RequestId::new(99),
                stage: ipc_protocol::PromptPreparationStage::EncodingImages,
                completed_units: 3,
                total_units: 18,
                elapsed_millis: 5_200,
            },
        ]
    );
}
