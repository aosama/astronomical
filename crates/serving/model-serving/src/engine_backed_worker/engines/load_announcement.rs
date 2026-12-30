//! Tells the daemon a load or cold bucket compilation has started and
//! forwards discrete progress updates so the menu bar and popover show live
//! completion percentage and elapsed time.

use std::future::Future;
use std::time::{Duration, Instant};

use engine_core::inference_engine::{
    EngineGenerationStart, EngineLoadResult, LoadProgressKind, LoadProgressUpdate,
};
use ipc_protocol::{ModelLoadInFlight, ProtocolWriter, RequestId, WorkerEvent};
use tokio::io::AsyncWrite;
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};

use crate::engine_backed_worker::support::WorkerRuntimeError;
use crate::{InferenceEngine, InferenceEngineError};

const LOAD_ELAPSED_HEARTBEAT: Duration = Duration::from_secs(1);
/// A warm Neural Engine `.mlmodelc` load from `coreml_model_cache` finishes
/// in ~1–2 seconds; withholding `CompilingNeuralEngine` until this threshold
/// elapses prevents warm reloads (for example after an image swap or idle
/// unload) from falsely flashing "Compiling" while still granting the extended
/// compile stall window and honest UI copy on genuine cold compilations.
const WARM_NEURAL_ENGINE_COMPILE_THRESHOLD: Duration = Duration::from_secs(3);

/// Tells the daemon a load has begun, before the first byte is read, so the
/// status surface shows the model as loading at once.
pub(in crate::engine_backed_worker) async fn announce_load_started<WriteTransport>(
    model_id: Option<&str>,
    event_writer: &mut ProtocolWriter<WriteTransport>,
) -> Result<(), WorkerRuntimeError>
where
    WriteTransport: AsyncWrite + Unpin,
{
    let opening_report = base_load_report(model_id);
    event_writer
        .send_event(&WorkerEvent::ModelLoadInFlight {
            model_load_in_flight: opening_report,
        })
        .await?;
    Ok(())
}

/// Announces load start, runs `engine.load_with_progress`, and forwards every
/// discrete completion tick plus a 1-second elapsed heartbeat to the daemon.
pub(in crate::engine_backed_worker) async fn load_engine_reporting_progress<
    Engine,
    WriteTransport,
>(
    engine: &mut Engine,
    model_id: Option<&str>,
    event_writer: &mut ProtocolWriter<WriteTransport>,
) -> Result<Result<EngineLoadResult, InferenceEngineError>, WorkerRuntimeError>
where
    Engine: InferenceEngine,
    WriteTransport: AsyncWrite + Unpin,
{
    announce_load_started(model_id, event_writer).await?;
    let (progress_sender, progress_receiver) = unbounded_channel::<LoadProgressUpdate>();
    let load_future = engine.load_with_progress(Some(progress_sender));
    drive_future_reporting_progress(load_future, model_id, None, progress_receiver, event_writer)
        .await
}

/// Runs `engine.start_generation_with_progress` and forwards any discrete
/// compilation or pre-prefill preparation ticks (`RestoringAstroSsdPromptCache`,
/// `EncodingImages`, `PreparingPrompt`, or lazy ANE bucket specialization)
/// without emitting anything on the warm fast path.
pub(in crate::engine_backed_worker) async fn start_generation_reporting_progress<
    Engine,
    WriteTransport,
>(
    engine: &mut Engine,
    inference_request: Engine::Request,
    model_id: Option<&str>,
    request_id: RequestId,
    event_writer: &mut ProtocolWriter<WriteTransport>,
) -> Result<Result<EngineGenerationStart, InferenceEngineError>, WorkerRuntimeError>
where
    Engine: InferenceEngine,
    WriteTransport: AsyncWrite + Unpin,
{
    let (progress_sender, progress_receiver) = unbounded_channel::<LoadProgressUpdate>();
    let start_future =
        engine.start_generation_with_progress(inference_request, Some(progress_sender));
    drive_future_reporting_progress(
        start_future,
        model_id,
        Some(request_id),
        progress_receiver,
        event_writer,
    )
    .await
}

pub(in crate::engine_backed_worker) async fn drive_future_reporting_progress<
    Output,
    Operation,
    WriteTransport,
>(
    operation: Operation,
    model_id: Option<&str>,
    request_id: Option<RequestId>,
    progress_receiver: UnboundedReceiver<LoadProgressUpdate>,
    event_writer: &mut ProtocolWriter<WriteTransport>,
) -> Result<Output, WorkerRuntimeError>
where
    Operation: Future<Output = Output>,
    WriteTransport: AsyncWrite + Unpin,
{
    drive_future_reporting_progress_with_intervals(
        operation,
        model_id,
        request_id,
        progress_receiver,
        event_writer,
        LOAD_ELAPSED_HEARTBEAT,
        WARM_NEURAL_ENGINE_COMPILE_THRESHOLD,
    )
    .await
}

pub(in crate::engine_backed_worker) async fn drive_future_reporting_progress_with_intervals<
    Output,
    Operation,
    WriteTransport,
>(
    operation: Operation,
    model_id: Option<&str>,
    request_id: Option<RequestId>,
    mut progress_receiver: UnboundedReceiver<LoadProgressUpdate>,
    event_writer: &mut ProtocolWriter<WriteTransport>,
    heartbeat_interval: Duration,
    compile_stage_threshold: Duration,
) -> Result<Output, WorkerRuntimeError>
where
    Operation: Future<Output = Output>,
    WriteTransport: AsyncWrite + Unpin,
{
    let started_at = Instant::now();
    let compile_stage_threshold_millis =
        u64::try_from(compile_stage_threshold.as_millis()).unwrap_or(u64::MAX);
    tokio::pin!(operation);

    let mut heartbeat = tokio::time::interval(heartbeat_interval);
    heartbeat.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let _ = heartbeat.tick().await;
    let mut latest_progress: Option<LoadProgressUpdate> = None;
    let mut progress_channel_closed = false;

    loop {
        tokio::select! {
            biased;
            maybe_progress_update = progress_receiver.recv(), if !progress_channel_closed => {
                match maybe_progress_update {
                    Some(progress_update) => {
                        if !matches!(progress_update.kind, LoadProgressKind::NeuralEngineVision(_))
                        {
                            latest_progress = Some(progress_update.clone());
                        }
                        send_progress_report(
                            model_id,
                            request_id,
                            progress_update,
                            compile_stage_threshold_millis,
                            event_writer,
                        )
                        .await?;
                    }
                    None => progress_channel_closed = true,
                }
            }
            operation_outcome = &mut operation => {
                while let Ok(progress_update) = progress_receiver.try_recv() {
                    send_progress_report(
                        model_id,
                        request_id,
                        progress_update,
                        compile_stage_threshold_millis,
                        event_writer,
                    )
                    .await?;
                }
                return Ok(operation_outcome);
            }
            _ = heartbeat.tick(), if latest_progress.is_some() => {
                if let Some(mut progress_update) = latest_progress.clone() {
                    progress_update.elapsed_millis =
                        u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
                    send_progress_report(
                        model_id,
                        request_id,
                        progress_update,
                        compile_stage_threshold_millis,
                        event_writer,
                    )
                    .await?;
                }
            }
        }
    }
}

async fn send_progress_report<WriteTransport>(
    model_id: Option<&str>,
    request_id: Option<RequestId>,
    progress_update: LoadProgressUpdate,
    compile_stage_threshold_millis: u64,
    event_writer: &mut ProtocolWriter<WriteTransport>,
) -> Result<(), WorkerRuntimeError>
where
    WriteTransport: AsyncWrite + Unpin,
{
    match progress_update.kind {
        LoadProgressKind::PromptPreparation { stage } => {
            let Some(request_id) = request_id else {
                return Ok(());
            };
            event_writer
                .send_event(&WorkerEvent::PromptPreparationProgress {
                    request_id,
                    stage,
                    completed_units: progress_update.completed_units,
                    total_units: progress_update.total_units,
                    elapsed_millis: progress_update.elapsed_millis,
                })
                .await?;
            Ok(())
        }
        LoadProgressKind::NeuralEngineVision(neural_engine_vision) => {
            event_writer
                .send_event(&WorkerEvent::NeuralEngineVisionChanged {
                    neural_engine_vision: *neural_engine_vision,
                })
                .await?;
            Ok(())
        }
        LoadProgressKind::ModelLoad { stage } => {
            let mut progress_report = base_load_report(model_id).with_progress(
                progress_update.completed_units,
                progress_update.total_units,
                progress_update.elapsed_millis,
            );
            if let Some(effective_stage) = effective_load_stage(
                stage,
                progress_update.elapsed_millis,
                compile_stage_threshold_millis,
            ) {
                progress_report = progress_report.with_stage(effective_stage);
            }
            event_writer
                .send_event(&WorkerEvent::ModelLoadInFlight {
                    model_load_in_flight: progress_report,
                })
                .await?;
            Ok(())
        }
    }
}

fn effective_load_stage(
    reported_stage: Option<ipc_protocol::ModelLoadStage>,
    elapsed_millis: u64,
    compile_stage_threshold_millis: u64,
) -> Option<ipc_protocol::ModelLoadStage> {
    match reported_stage {
        Some(ipc_protocol::ModelLoadStage::CompilingNeuralEngine)
            if elapsed_millis < compile_stage_threshold_millis =>
        {
            None
        }
        other_stage => other_stage,
    }
}

fn base_load_report(model_id: Option<&str>) -> ModelLoadInFlight {
    match model_id {
        Some(model_id) => ModelLoadInFlight::for_model(model_id),
        None => ModelLoadInFlight::unnamed(),
    }
}

#[cfg(test)]
#[path = "load_announcement_tests.rs"]
mod tests;
