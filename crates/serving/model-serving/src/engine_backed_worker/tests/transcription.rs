//! Worker-slot tests for stepped speech-to-text transcription: swaps in a
//! transcription engine, steps multi-chunk audio, cancels cleanly between
//! chunks, and refuses busy requests without stealing telemetry.

use std::sync::Mutex;

use ipc_protocol::{
    RequestId, TranscriptionCommand, WorkerCommand, WorkerEvent, WorkerModelConfiguration,
    WorkerTranscriptionModelConfiguration,
};
use memory_policy::live_memory_limit::LiveMemoryLimitEngine;
use memory_policy::telemetry::{MlxActiveMemoryBreakdown, MlxMemoryTelemetry};
use transcription_contract::{TranscriptionFailure, TranscriptionRequest};

use super::chat::scripted_chat_test_doubles::{ScriptedChatEngine, ScriptedChatProcessor};
use super::daemon_side::start_worker_under_test;
use crate::{
    DecisionUnavailableEngine, EmbeddingUnavailableEngine, EngineBackedWorker, FactoryEngines,
    ImageGenerationUnavailableEngine, ModelFactory, ModelFactoryRuntime, SpeechMemoryEngine,
    SpeechUnavailableEngine, TranscriptionEngine, TranscriptionEngineLoadResult,
    TranscriptionEngineOutput, TranscriptionEngineStep,
};

const TRANSCRIPTION_MODEL_ID: &str = "scripted-whisper-model";

type ScriptedTranscriptionRuntime = ModelFactoryRuntime<
    ScriptedChatProcessor,
    ScriptedChatEngine,
    ImageGenerationUnavailableEngine,
    EmbeddingUnavailableEngine,
    DecisionUnavailableEngine,
    SpeechUnavailableEngine,
    ScriptedTranscriptionEngine,
>;

type TranscriptionWorker = EngineBackedWorker<
    FactoryEngines<
        ScriptedChatProcessor,
        ScriptedChatEngine,
        ScriptedTranscriptionFactory,
        ImageGenerationUnavailableEngine,
        EmbeddingUnavailableEngine,
        DecisionUnavailableEngine,
        SpeechUnavailableEngine,
        ScriptedTranscriptionEngine,
    >,
>;

struct ScriptedTranscriptionEngine {
    remaining_chunks: Option<usize>,
    pending_cleanup_telemetry: Option<MlxMemoryTelemetry>,
}

impl ScriptedTranscriptionEngine {
    fn new() -> Self {
        Self {
            remaining_chunks: None,
            pending_cleanup_telemetry: None,
        }
    }

    fn record_cleanup_telemetry(&mut self) {
        self.pending_cleanup_telemetry = Some(MlxMemoryTelemetry {
            active_memory_bytes: 512,
            peak_memory_bytes: 1_024,
            mlx_buffer_cache_bytes: 0,
            active_memory_breakdown: MlxActiveMemoryBreakdown {
                expert_payload_bytes: 0,
                model_core_payload_bytes: 512,
                context_state_payload_bytes: 0,
            },
            expert_residency_telemetry: None,
            memory_ceiling_utilization: None,
            memory_ledger_reading: None,
        });
    }
}

impl LiveMemoryLimitEngine for ScriptedTranscriptionEngine {}

impl SpeechMemoryEngine for ScriptedTranscriptionEngine {
    fn minimum_mlx_memory_ceiling_bytes(&self) -> u64 {
        1_024
    }

    fn take_post_cleanup_memory_telemetry(&mut self) -> Option<MlxMemoryTelemetry> {
        self.pending_cleanup_telemetry.take()
    }
}

impl TranscriptionEngine for ScriptedTranscriptionEngine {
    fn load(&mut self) -> Result<TranscriptionEngineLoadResult, TranscriptionFailure> {
        Ok(TranscriptionEngineLoadResult {
            model_id: TRANSCRIPTION_MODEL_ID.to_owned(),
            is_multilingual: true,
        })
    }

    fn start_transcription(
        &mut self,
        transcription_request: &TranscriptionRequest,
    ) -> Result<(), TranscriptionFailure> {
        // Long prompt marker keeps chunking active until cancelled so the busy
        // refusal and cancel-between-chunks test stays 100% deterministic.
        let chunk_count = if transcription_request.prompt.as_deref() == Some("stay-active") {
            usize::MAX
        } else {
            2
        };
        self.remaining_chunks = Some(chunk_count);
        Ok(())
    }

    fn advance_transcription(&mut self) -> Result<TranscriptionEngineStep, TranscriptionFailure> {
        let remaining = self
            .remaining_chunks
            .ok_or_else(|| TranscriptionFailure::fatal_execution("nothing active"))?;
        if remaining == usize::MAX {
            return Ok(TranscriptionEngineStep::InProgress);
        }
        if remaining > 1 {
            self.remaining_chunks = Some(remaining - 1);
            return Ok(TranscriptionEngineStep::InProgress);
        }
        self.remaining_chunks = None;
        self.record_cleanup_telemetry();
        Ok(TranscriptionEngineStep::Completed(
            TranscriptionEngineOutput {
                text: "two chunk transcript".to_owned(),
                detected_language: Some("en".to_owned()),
                duration_seconds: 35.0,
                elapsed_millis: 12,
            },
        ))
    }

    fn cancel_transcription(&mut self) {
        self.remaining_chunks = None;
        self.record_cleanup_telemetry();
    }
}

struct ScriptedTranscriptionFactory {
    created_engines: Mutex<usize>,
}

impl
    ModelFactory<
        ScriptedChatProcessor,
        ScriptedChatEngine,
        ImageGenerationUnavailableEngine,
        EmbeddingUnavailableEngine,
        DecisionUnavailableEngine,
        SpeechUnavailableEngine,
        ScriptedTranscriptionEngine,
    > for ScriptedTranscriptionFactory
{
    async fn create(
        &self,
        _model_directory: &str,
        _model_configuration: WorkerModelConfiguration,
    ) -> Result<ScriptedTranscriptionRuntime, String> {
        *self.created_engines.lock().expect("lock factory count") += 1;
        Ok(ModelFactoryRuntime::Transcription(
            ScriptedTranscriptionEngine::new(),
        ))
    }
}

fn swap_to_transcription_configuration() -> WorkerModelConfiguration {
    WorkerModelConfiguration::Transcription(WorkerTranscriptionModelConfiguration {
        model_id: TRANSCRIPTION_MODEL_ID.to_owned(),
        model_family: "whisper".to_owned(),
        artifact_revision: "rev-1".to_owned(),
    })
}

fn sample_transcription_command(request_id: u64, prompt: Option<&str>) -> WorkerCommand {
    WorkerCommand::TranscribeAudio(TranscriptionCommand {
        request_id: RequestId::new(request_id),
        model: TRANSCRIPTION_MODEL_ID.to_owned(),
        audio_bytes: b"RIFF1234".to_vec(),
        language: Some("en".to_owned()),
        prompt: prompt.map(str::to_owned),
        coresident_model: None,
    })
}

#[tokio::test]
async fn should_step_transcription_and_cancel_or_refuse_busy_without_stealing_telemetry() {
    let worker = TranscriptionWorker::idle_with_model_factory(
        ScriptedTranscriptionFactory {
            created_engines: Mutex::new(0),
        },
        8_000,
    );
    let mut harness = start_worker_under_test!(worker);

    harness
        .swap_in("fixtures/whisper", swap_to_transcription_configuration())
        .await;
    assert!(matches!(
        harness.next_event().await,
        WorkerEvent::ModelSwapped { .. }
    ));

    // Positive: normal multi-chunk transcription completes and emits finalized snapshot.
    harness.send(sample_transcription_command(1, None)).await;
    assert!(matches!(
        harness.next_event().await,
        WorkerEvent::TranscriptionCompleted { request_id, ref text, .. }
            if request_id == RequestId::new(1) && text == "two chunk transcript"
    ));
    assert!(matches!(
        harness.next_event().await,
        WorkerEvent::TranscriptionFinalized {
            request_id,
            mlx_memory_snapshot: Some(_),
            ..
        } if request_id == RequestId::new(1)
    ));

    // Edge + Negative: request 2 stays active between chunks until cancelled, so
    // request 3 deterministically triggers `EngineBusy` with `mlx_memory_snapshot: None`
    // and `Cancel(2)` deterministically emits `Cancelled` with its own cleanup snapshot.
    harness
        .send(sample_transcription_command(2, Some("stay-active")))
        .await;
    harness.send(sample_transcription_command(3, None)).await;
    assert!(matches!(
        harness.next_event().await,
        WorkerEvent::TranscriptionFailed {
            request_id,
            reason: TranscriptionFailure::EngineBusy,
        } if request_id == RequestId::new(3)
    ));
    assert!(matches!(
        harness.next_event().await,
        WorkerEvent::TranscriptionFinalized {
            request_id,
            mlx_memory_snapshot: None,
            ..
        } if request_id == RequestId::new(3)
    ));

    harness
        .send(WorkerCommand::Cancel {
            request_id: RequestId::new(2),
        })
        .await;
    assert!(matches!(
        harness.next_event().await,
        WorkerEvent::TranscriptionFailed {
            request_id,
            reason: TranscriptionFailure::Cancelled,
        } if request_id == RequestId::new(2)
    ));
    assert!(matches!(
        harness.next_event().await,
        WorkerEvent::TranscriptionFinalized {
            request_id,
            mlx_memory_snapshot: Some(_),
            ..
        } if request_id == RequestId::new(2)
    ));
    harness.close().await;
}
