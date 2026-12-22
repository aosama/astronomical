//! Test doubles and command helpers for co-resident audio helper tests (#3296).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use ipc_protocol::{
    ChatGenerationCommand, ChatGenerationSettings, ChatMessage, ChatToolChoice, RequestId,
    SpeechCommand, TranscriptionCommand, WorkerCommand, WorkerCoresidentModel, WorkerEvent,
    WorkerModelConfiguration, WorkerSpeechModelConfiguration,
    WorkerTranscriptionModelConfiguration,
};
use memory_policy::live_memory_limit::{LiveMemoryLimitEngine, LiveMemoryLimitRefusal};
use speech_contract::{SpeechFailure, SpeechRequest};
use transcription_contract::{TranscriptionFailure, TranscriptionRequest};

use super::chat::scripted_chat_test_doubles::{ScriptedChatEngine, ScriptedChatProcessor};
use super::chat::support::worker_model_configuration;
use super::daemon_side::{WorkerUnderTest, start_worker_under_test};
use crate::{
    DecisionUnavailableEngine, EmbeddingUnavailableEngine, EngineBackedWorker, EnginePlacement,
    FactoryEngines, ImageGenerationUnavailableEngine, MlxMemoryLimitAdjustment, ModelFactory,
    ModelFactoryRuntime, SpeechEngine, SpeechEngineLoadResult, SpeechEngineStep,
    SpeechMemoryEngine, StartedSpeech, TranscriptionEngine, TranscriptionEngineLoadResult,
    TranscriptionEngineOutput, TranscriptionEngineStep,
};

pub(super) const CHAT_MODEL_ID: &str = "scripted-chat-model";
pub(super) const SPEECH_MODEL_ID: &str = "scripted-kokoro";
pub(super) const ALT_SPEECH_MODEL_ID: &str = "scripted-phonon";
pub(super) const TRANSCRIPTION_MODEL_ID: &str = "scripted-whisper";

pub(super) struct CoresidentSpeechEngine {
    model_id: String,
    remaining_segments: Option<usize>,
}

impl SpeechEngine for CoresidentSpeechEngine {
    fn load(&mut self) -> Result<SpeechEngineLoadResult, SpeechFailure> {
        let voices = vec!["af_bella".to_owned()];
        Ok(SpeechEngineLoadResult {
            sample_rate_hertz: 24_000,
            default_voice_name: voices[0].clone(),
            voice_names: voices,
            supports_speed: true,
            model_id: self.model_id.clone(),
        })
    }

    fn start_speech(&mut self, request: SpeechRequest) -> Result<StartedSpeech, SpeechFailure> {
        self.remaining_segments = Some(2);
        let chosen_voice = request.voice_name.unwrap_or_else(|| "af_bella".to_owned());
        Ok(StartedSpeech {
            sample_rate_hertz: 24_000,
            total_segments: 2,
            voice_name: chosen_voice,
        })
    }

    fn advance_speech(&mut self) -> Result<SpeechEngineStep, SpeechFailure> {
        let Some(remaining_count) = self.remaining_segments else {
            return Err(SpeechFailure::fatal_execution(
                "no active co-resident speech",
            ));
        };
        if remaining_count == 0 {
            self.remaining_segments = None;
            return Ok(SpeechEngineStep::Completed);
        }
        self.remaining_segments = Some(remaining_count - 1);
        Ok(SpeechEngineStep::SegmentSpoken {
            completed_segments: 3 - remaining_count,
            samples: vec![0.1, -0.1],
            was_cut_short: false,
            total_segments: 2,
        })
    }

    fn cancel_speech(&mut self) {
        self.remaining_segments.take();
    }
}

impl SpeechMemoryEngine for CoresidentSpeechEngine {}

impl LiveMemoryLimitEngine for CoresidentSpeechEngine {
    fn update_mlx_memory_limit(
        &mut self,
        _requested_ceiling_bytes: u64,
    ) -> Result<MlxMemoryLimitAdjustment, LiveMemoryLimitRefusal> {
        Err(LiveMemoryLimitRefusal::Unsupported)
    }
}

pub(super) struct CoresidentTranscriptionEngine {
    model_id: String,
    remaining_chunks: Option<usize>,
    hold_in_progress: Arc<std::sync::atomic::AtomicBool>,
}

impl TranscriptionEngine for CoresidentTranscriptionEngine {
    fn load(&mut self) -> Result<TranscriptionEngineLoadResult, TranscriptionFailure> {
        Ok(TranscriptionEngineLoadResult {
            is_multilingual: true,
            model_id: self.model_id.clone(),
        })
    }

    fn start_transcription(
        &mut self,
        _request: &TranscriptionRequest,
    ) -> Result<(), TranscriptionFailure> {
        self.remaining_chunks = Some(2);
        Ok(())
    }

    fn advance_transcription(&mut self) -> Result<TranscriptionEngineStep, TranscriptionFailure> {
        let Some(remaining_count) = self.remaining_chunks else {
            return Err(TranscriptionFailure::fatal_execution(
                "no active co-resident transcription",
            ));
        };
        if self.hold_in_progress.load(Ordering::SeqCst) {
            return Ok(TranscriptionEngineStep::InProgress);
        }
        if remaining_count == 0 {
            self.remaining_chunks = None;
            return Ok(TranscriptionEngineStep::Completed(
                TranscriptionEngineOutput {
                    text: "hello from voice mode".to_owned(),
                    detected_language: Some("en".to_owned()),
                    duration_seconds: 1.2,
                    elapsed_millis: 12,
                },
            ));
        }
        self.remaining_chunks = Some(remaining_count - 1);
        Ok(TranscriptionEngineStep::InProgress)
    }

    fn cancel_transcription(&mut self) {
        self.remaining_chunks = None;
    }
}

impl SpeechMemoryEngine for CoresidentTranscriptionEngine {}

impl LiveMemoryLimitEngine for CoresidentTranscriptionEngine {
    fn update_mlx_memory_limit(
        &mut self,
        _requested_ceiling_bytes: u64,
    ) -> Result<MlxMemoryLimitAdjustment, LiveMemoryLimitRefusal> {
        Err(LiveMemoryLimitRefusal::Unsupported)
    }
}

pub(super) struct FactoryCounters {
    pub(super) chat_creates: AtomicUsize,
    pub(super) speech_creates: AtomicUsize,
    pub(super) transcription_creates: AtomicUsize,
    pub(super) chat_load_floor_bytes: std::sync::atomic::AtomicU64,
    pub(super) hold_transcription_in_progress: Arc<std::sync::atomic::AtomicBool>,
    pub(super) fail_next_speech_create: Mutex<Option<String>>,
    pub(super) fail_next_transcription_create: Mutex<Option<String>>,
}

impl FactoryCounters {
    pub(super) fn new() -> Arc<Self> {
        Arc::new(Self {
            chat_creates: AtomicUsize::new(0),
            speech_creates: AtomicUsize::new(0),
            transcription_creates: AtomicUsize::new(0),
            chat_load_floor_bytes: std::sync::atomic::AtomicU64::new(1),
            hold_transcription_in_progress: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            fail_next_speech_create: Mutex::new(None),
            fail_next_transcription_create: Mutex::new(None),
        })
    }
}

pub(super) struct CoresidentTestFactory {
    counters: Arc<FactoryCounters>,
}

type UnusedImageEngine = ImageGenerationUnavailableEngine;
type UnusedEmbeddingsEngine = EmbeddingUnavailableEngine;
type UnusedDecisionsEngine = DecisionUnavailableEngine;

type CoresidentRuntime = ModelFactoryRuntime<
    ScriptedChatProcessor,
    ScriptedChatEngine,
    UnusedImageEngine,
    UnusedEmbeddingsEngine,
    UnusedDecisionsEngine,
    CoresidentSpeechEngine,
    CoresidentTranscriptionEngine,
>;

type CoresidentWorker = EngineBackedWorker<
    FactoryEngines<
        ScriptedChatProcessor,
        ScriptedChatEngine,
        CoresidentTestFactory,
        UnusedImageEngine,
        UnusedEmbeddingsEngine,
        UnusedDecisionsEngine,
        CoresidentSpeechEngine,
        CoresidentTranscriptionEngine,
    >,
>;

impl
    ModelFactory<
        ScriptedChatProcessor,
        ScriptedChatEngine,
        UnusedImageEngine,
        UnusedEmbeddingsEngine,
        UnusedDecisionsEngine,
        CoresidentSpeechEngine,
        CoresidentTranscriptionEngine,
    > for CoresidentTestFactory
{
    async fn create(
        &self,
        _model_directory: &str,
        model_configuration: WorkerModelConfiguration,
    ) -> Result<CoresidentRuntime, String> {
        match model_configuration {
            WorkerModelConfiguration::Autoregressive(_) => {
                self.counters.chat_creates.fetch_add(1, Ordering::SeqCst);
                let chat_processor = ScriptedChatProcessor::new();
                let chat_engine = ScriptedChatEngine::new().with_load_floor_bytes(
                    self.counters.chat_load_floor_bytes.load(Ordering::SeqCst),
                );
                Ok(ModelFactoryRuntime::autoregressive(
                    chat_processor,
                    chat_engine,
                    EnginePlacement::CompleteResidencyFits,
                ))
            }
            WorkerModelConfiguration::Speech(speech_config) => {
                if let Some(reason) = self
                    .counters
                    .fail_next_speech_create
                    .lock()
                    .expect("factory lock poisoned")
                    .take()
                {
                    return Err(reason);
                }
                self.counters.speech_creates.fetch_add(1, Ordering::SeqCst);
                Ok(ModelFactoryRuntime::Speech(CoresidentSpeechEngine {
                    model_id: speech_config.model_id,
                    remaining_segments: None,
                }))
            }
            WorkerModelConfiguration::Transcription(transcription_config) => {
                if let Some(reason) = self
                    .counters
                    .fail_next_transcription_create
                    .lock()
                    .expect("factory lock poisoned")
                    .take()
                {
                    return Err(reason);
                }
                self.counters
                    .transcription_creates
                    .fetch_add(1, Ordering::SeqCst);
                Ok(ModelFactoryRuntime::Transcription(
                    CoresidentTranscriptionEngine {
                        model_id: transcription_config.model_id,
                        remaining_chunks: None,
                        hold_in_progress: Arc::clone(&self.counters.hold_transcription_in_progress),
                    },
                ))
            }
            other => Err(format!("unexpected test modality: {other:?}")),
        }
    }
}

pub(super) struct SpeechDrainOutcome {
    pub(super) completed: bool,
    pub(super) finalized_snapshot_omitted: bool,
}

pub(super) struct TranscriptionDrainOutcome {
    pub(super) transcript_text: String,
    pub(super) finalized_snapshot_omitted: bool,
}

pub(super) fn chat_configuration(model_id: &str) -> WorkerModelConfiguration {
    worker_model_configuration(model_id)
}

pub(super) fn coresident_speech_spec(model_id: &str, directory: &str) -> WorkerCoresidentModel {
    WorkerCoresidentModel {
        model_directory: directory.to_owned(),
        model_configuration: WorkerModelConfiguration::Speech(WorkerSpeechModelConfiguration {
            model_id: model_id.to_owned(),
            model_family: "kokoro".to_owned(),
            artifact_revision: "rev-1".to_owned(),
        }),
    }
}

pub(super) fn coresident_transcription_spec(model_id: &str) -> WorkerCoresidentModel {
    WorkerCoresidentModel {
        model_directory: "fixtures/whisper".to_owned(),
        model_configuration: WorkerModelConfiguration::Transcription(
            WorkerTranscriptionModelConfiguration {
                model_id: model_id.to_owned(),
                model_family: "whisper".to_owned(),
                artifact_revision: "rev-1".to_owned(),
            },
        ),
    }
}

pub(super) fn coresident_speech_command(
    request_id: u64,
    model_id: &str,
    directory: &str,
    text: &str,
) -> WorkerCommand {
    WorkerCommand::GenerateSpeech(SpeechCommand {
        request_id: RequestId::new(request_id),
        model: model_id.to_owned(),
        text: text.to_owned(),
        voice_name: None,
        speed: 1.0,
        seed: 9,
        coresident_model: Some(coresident_speech_spec(model_id, directory)),
    })
}

pub(super) fn coresident_transcription_command(request_id: u64) -> WorkerCommand {
    WorkerCommand::TranscribeAudio(TranscriptionCommand {
        request_id: RequestId::new(request_id),
        model: TRANSCRIPTION_MODEL_ID.to_owned(),
        audio_bytes: b"RIFF1234".to_vec(),
        language: Some("en".to_owned()),
        prompt: None,
        coresident_model: Some(coresident_transcription_spec(TRANSCRIPTION_MODEL_ID)),
    })
}

pub(super) fn chat_command(request_id: u64) -> WorkerCommand {
    WorkerCommand::Generate(ChatGenerationCommand {
        request_id: RequestId::new(request_id),
        model: CHAT_MODEL_ID.to_owned(),
        messages: vec![ChatMessage::User {
            content: "hi".to_owned(),
            images: Vec::new(),
        }],
        tools: Vec::new(),
        tool_choice: ChatToolChoice::Auto,
        settings: ChatGenerationSettings::with_max_output_tokens(16),
        structured_generation: None,
    })
}

pub(super) async fn start_idle_worker() -> (WorkerUnderTest, Arc<FactoryCounters>) {
    let counters = FactoryCounters::new();
    let worker: CoresidentWorker = EngineBackedWorker::idle_with_model_factory(
        CoresidentTestFactory {
            counters: Arc::clone(&counters),
        },
        16_000,
    );
    let harness = start_worker_under_test!(worker);
    (harness, counters)
}

pub(super) async fn start_worker_with_chat_loaded_with_floor(
    chat_load_floor_bytes: u64,
) -> (WorkerUnderTest, Arc<FactoryCounters>) {
    let (mut harness, counters) = start_idle_worker().await;
    counters
        .chat_load_floor_bytes
        .store(chat_load_floor_bytes, Ordering::SeqCst);
    harness
        .swap_in("fixtures/chat", chat_configuration(CHAT_MODEL_ID))
        .await;
    assert!(matches!(
        harness.next_event().await,
        WorkerEvent::ModelSwapped { .. }
    ));
    (harness, counters)
}

pub(super) async fn start_worker_with_chat_loaded() -> (WorkerUnderTest, Arc<FactoryCounters>) {
    start_worker_with_chat_loaded_with_floor(1).await
}

pub(super) async fn drain_speech_to_finalized(harness: &mut WorkerUnderTest) -> SpeechDrainOutcome {
    let mut completed = false;
    loop {
        match harness.next_event().await {
            WorkerEvent::SpeechSegmentSpoken {
                mlx_memory_snapshot,
                ..
            } => {
                assert!(
                    mlx_memory_snapshot.is_none(),
                    "co-resident speech must not publish helper-only segment memory snapshots"
                );
            }
            WorkerEvent::SpeechCompleted { .. } => completed = true,
            WorkerEvent::SpeechFinalized {
                mlx_memory_snapshot,
                ..
            } => {
                return SpeechDrainOutcome {
                    completed,
                    finalized_snapshot_omitted: mlx_memory_snapshot.is_none(),
                };
            }
            other => panic!("unexpected speech event: {other:?}"),
        }
    }
}

pub(super) async fn drain_transcription_to_finalized(
    harness: &mut WorkerUnderTest,
) -> TranscriptionDrainOutcome {
    let mut transcript_text = String::new();
    loop {
        match harness.next_event().await {
            WorkerEvent::TranscriptionCompleted { text, .. } => transcript_text = text,
            WorkerEvent::TranscriptionFinalized {
                mlx_memory_snapshot,
                ..
            } => {
                return TranscriptionDrainOutcome {
                    transcript_text,
                    finalized_snapshot_omitted: mlx_memory_snapshot.is_none(),
                };
            }
            other => panic!("unexpected transcription event: {other:?}"),
        }
    }
}

pub(super) async fn drain_chat_to_completed(harness: &mut WorkerUnderTest) {
    loop {
        match harness.next_event().await {
            WorkerEvent::Completed { .. } => return,
            WorkerEvent::Output { .. }
            | WorkerEvent::PrefillProgress { .. }
            | WorkerEvent::GenerationProgress { .. }
            | WorkerEvent::GenerationFinalized { .. }
            | WorkerEvent::PromptWorkReuse { .. }
            | WorkerEvent::DraftingReport { .. } => {}
            other => panic!("unexpected chat event: {other:?}"),
        }
    }
}

pub(super) async fn assert_speech_segment_completed(
    harness: &mut WorkerUnderTest,
    expected_segment: u32,
) {
    match harness.next_event().await {
        WorkerEvent::SpeechSegmentSpoken {
            completed_segments, ..
        } => assert_eq!(completed_segments, expected_segment),
        other => panic!("expected speech segment {expected_segment}, got {other:?}"),
    }
}

pub(super) async fn assert_coresident_transcription_failed_and_finalized(
    harness: &mut WorkerUnderTest,
    expected_request_id: u64,
) {
    match harness.next_event().await {
        WorkerEvent::TranscriptionFailed {
            request_id,
            reason: TranscriptionFailure::FatalExecution { .. },
        } => assert_eq!(request_id, RequestId::new(expected_request_id)),
        other => panic!("expected fatal transcription failure, got {other:?}"),
    }
    match harness.next_event().await {
        WorkerEvent::TranscriptionFinalized {
            request_id,
            mlx_memory_snapshot,
            ..
        } => {
            assert_eq!(request_id, RequestId::new(expected_request_id));
            assert!(mlx_memory_snapshot.is_none());
        }
        other => panic!("expected finalized transcription without snapshot, got {other:?}"),
    }
}
