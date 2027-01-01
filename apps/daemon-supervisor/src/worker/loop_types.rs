use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{Arc, RwLock},
    time::Duration,
};

use ipc_protocol::{
    ChatGenerationCommand, EmbeddingsFailureReason, ImageGenerationCommand,
    ImageGenerationFailureReason, ImageGenerationPhase, RequestId,
    WorkerRuntimeFeatureConfiguration, WorkerStartupConfiguration,
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, oneshot};
use tokio::time::Instant;

use crate::serving::decisions_executor::DecisionsResultSender;
use crate::serving::speech_executor::SpeechResultSender;
use crate::worker::process::failure_relaunch::ContainedFailureRelaunch;
use crate::worker::process::load_deadline::ModelLoadBudget;
use crate::{
    AstroSsdPromptCacheClearOutcome, ChatGenerationStreamEvent, CompletedToolCall,
    CompletionAttributionLog, DecisionsOutput, EmbeddingsExecutionError, EmbeddingsOutput,
    GenerationPerformanceLog, GenerationStartError, ImageGenerationExecutionError,
    ImageGenerationOutput, MlxMemoryLimitUpdateOutcome, RuntimeModelPolicy, WorkerControlError,
    WorkerHealthSnapshot, WorkerProcess, WorkerTerminationOutcome,
};

/// The owned, loop-carried state of the worker event loop.
///
/// `run_worker` constructs this once; every select! branch and command arm
/// then takes `&mut WorkerLoopRuntime` instead of a dozen individual `&mut`
/// references, which is what let the loop's decomposition stay readable.
/// Field-for-field these are exactly the locals the loop used to declare.
pub(in crate::worker) struct WorkerLoopRuntime {
    pub worker_process: WorkerProcess,
    pub health_snapshot: Arc<RwLock<WorkerHealthSnapshot>>,
    pub is_ready: bool,
    pub model_load_deadline: Option<Instant>,
    /// Tracks progress-driven extensions of `model_load_deadline` while the
    /// worker is still completing its initial startup load.
    pub startup_model_load_budget: Option<ModelLoadBudget>,
    pub active_generation: Option<ActiveWorkerRequest>,
    pub performance_log: GenerationPerformanceLog,
    pub completion_log: CompletionAttributionLog,
    pub model_policy_catalog: Arc<HashMap<String, RuntimeModelPolicy>>,
    pub pending_astro_ssd_prompt_cache_clear: Option<crate::PendingAstroSsdPromptCacheClear>,
    pub active_generation_permits: Arc<Semaphore>,
    pub generation_queue_permits: Arc<Semaphore>,
    pub model_load_timeout: Duration,
    pub cancellation_acknowledgement_timeout: Duration,
    pub image_generation_timeouts: crate::ImageGenerationTimeouts,
    pub speech_timeouts: crate::SpeechTimeouts,
    pub contained_failure_relaunch: ContainedFailureRelaunch,
    pub idle_model_unload: crate::worker::idle_model_unload::IdleModelUnloadClock,
    pub coresident_audio_tracker:
        crate::worker::coresident_audio_admission::CoresidentAudioAdmissionTracker,
    /// Shared out-of-band cancellation signal for an in-flight GPU N-gram job.
    pub active_ngram_cancel: Arc<crate::worker::ngram_database::NgramCancelSignal>,
}

impl WorkerLoopRuntime {
    /// Marks a freshly launched replacement worker ready and clears startup load deadlines.
    pub(in crate::worker) fn complete_replacement_worker_readiness(&mut self) {
        self.is_ready = true;
        self.model_load_deadline = None;
        self.startup_model_load_budget = None;
    }

    /// Contains a worker-process failure and marks the loop unready so subsequent
    /// commands refuse cleanly until relaunch or replacement succeeds.
    pub(in crate::worker) async fn contain_failure_and_mark_unready(
        &mut self,
        control_error: WorkerControlError,
    ) {
        crate::worker::process::containment::contain_worker_failure(
            &mut self.worker_process,
            &self.health_snapshot,
            &mut self.active_generation,
            control_error,
        )
        .await;
        self.is_ready = false;
    }
}

/// Projects the mutable worker-loop state slice out of a `WorkerLoopRuntime`
/// with disjoint field borrows so sibling fields on `$runtime` remain usable.
macro_rules! worker_loop_state {
    ($runtime:expr) => {
        $crate::worker::loop_types::WorkerLoopState {
            worker_process: &mut $runtime.worker_process,
            health_snapshot: &$runtime.health_snapshot,
            is_ready: &mut $runtime.is_ready,
            model_load_deadline: &mut $runtime.model_load_deadline,
            active_request: &mut $runtime.active_generation,
            performance_log: &mut $runtime.performance_log,
            completion_log: &mut $runtime.completion_log,
            model_load_timeout: $runtime.model_load_timeout,
        }
    };
}
pub(in crate::worker) use worker_loop_state;

/// The work kind is defined beside the executor contract it belongs to; the
/// worker loop carries it from admission to dispatch.
pub use crate::serving::chat_generation_executor::ChatWork;

/// Permits held for the lifetime of one admitted chat generation.
pub struct ChatSlotPermits {
    pub active_generation_permit: OwnedSemaphorePermit,
    pub large_context_slot_permit: Option<OwnedSemaphorePermit>,
}

/// One chat command together with the work it asks for.
pub struct QueuedChatRequest {
    pub generation_command: ChatGenerationCommand,
    pub chat_work: ChatWork,
}

pub enum WorkerLoopCommand {
    Generate {
        slot_permits: ChatSlotPermits,
        queued_chat_request: QueuedChatRequest,
        start_sender: oneshot::Sender<Result<(), GenerationStartError>>,
        stream_event_sender: mpsc::Sender<ChatGenerationStreamEvent>,
    },
    GenerateImage {
        active_generation_permit: OwnedSemaphorePermit,
        generation_command: ImageGenerationCommand,
        start_sender: oneshot::Sender<Result<(), GenerationStartError>>,
        image_result_sender:
            mpsc::Sender<Result<ImageGenerationOutput, ImageGenerationExecutionError>>,
        admitted_at: Instant,
        queue_wait_elapsed: std::time::Duration,
    },
    GenerateEmbeddings {
        active_generation_permit: OwnedSemaphorePermit,
        embeddings_command: ipc_protocol::EmbeddingsCommand,
        start_sender: oneshot::Sender<Result<(), GenerationStartError>>,
        embeddings_result_sender: mpsc::Sender<Result<EmbeddingsOutput, EmbeddingsExecutionError>>,
    },
    GenerateDecisions {
        active_generation_permit: OwnedSemaphorePermit,
        decisions_work: crate::serving::decisions_executor::DecisionsWork,
        start_sender: oneshot::Sender<Result<(), GenerationStartError>>,
        decisions_result_sender: DecisionsResultSender,
    },
    GenerateSpeech {
        active_generation_permit: OwnedSemaphorePermit,
        speech_command: ipc_protocol::SpeechCommand,
        start_sender: oneshot::Sender<Result<(), GenerationStartError>>,
        speech_result_sender: SpeechResultSender,
    },
    TranscribeAudio {
        active_generation_permit: OwnedSemaphorePermit,
        transcription_command: ipc_protocol::TranscriptionCommand,
        start_sender: oneshot::Sender<Result<(), GenerationStartError>>,
        transcription_result_sender:
            crate::serving::transcription_executor::TranscriptionResultSender,
    },
    Shutdown {
        shutdown_sender: oneshot::Sender<Result<WorkerTerminationOutcome, WorkerControlError>>,
    },
    RestartWorker {
        worker_executable_path: PathBuf,
        model_policy_catalog: Arc<std::collections::HashMap<String, RuntimeModelPolicy>>,
        worker_startup_configuration: Option<WorkerStartupConfiguration>,
        expected_configuration_generation: String,
        restart_sender:
            oneshot::Sender<Result<WorkerRuntimeFeatureConfiguration, WorkerControlError>>,
    },
    UpdateMlxMemoryLimit {
        effective_mlx_memory_ceiling_bytes: u64,
        configuration_generation: String,
        update_sender: oneshot::Sender<Result<MlxMemoryLimitUpdateOutcome, WorkerControlError>>,
    },
    UpdateModelPolicyCatalog {
        model_policy_catalog: Arc<std::collections::HashMap<String, RuntimeModelPolicy>>,
        update_sender: oneshot::Sender<Result<(), WorkerControlError>>,
    },
    ClearAstroSsdPromptCache {
        model_id: Option<String>,
        clear_scope: ipc_protocol::AstroSsdPromptCacheClearScope,
        clear_sender: oneshot::Sender<Result<AstroSsdPromptCacheClearOutcome, WorkerControlError>>,
    },
    UnloadModel {
        unload_sender: oneshot::Sender<crate::worker::model_unload_request::ModelUnloadOutcome>,
    },
    CancelActiveRequest {
        reply_sender: oneshot::Sender<bool>,
    },
    NgramDatabase {
        active_generation_permit: OwnedSemaphorePermit,
        request_id: RequestId,
        job: ngram_database_contract::NgramWorkerJob,
        stream_sender: mpsc::Sender<crate::worker::ngram_database::NgramJobStreamItem>,
    },
}

/// Concurrent chat generations (`1..=8` slots) active on the loaded
/// autoregressive model.
pub struct ActiveChatSlots {
    slots: Vec<ActiveGeneration>,
}

impl ActiveChatSlots {
    pub fn solo(generation: ActiveGeneration) -> Self {
        Self {
            slots: vec![generation],
        }
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    pub fn push(&mut self, generation: ActiveGeneration) {
        self.slots.push(generation);
    }

    pub fn first(&self) -> Option<&ActiveGeneration> {
        self.slots.first()
    }

    pub fn first_mut(&mut self) -> Option<&mut ActiveGeneration> {
        self.slots.first_mut()
    }

    pub fn find(&self, request_id: RequestId) -> Option<&ActiveGeneration> {
        self.slots.iter().find(|slot| slot.request_id == request_id)
    }

    pub fn find_mut(&mut self, request_id: RequestId) -> Option<&mut ActiveGeneration> {
        self.slots
            .iter_mut()
            .find(|slot| slot.request_id == request_id)
    }

    pub fn remove(&mut self, request_id: RequestId) -> Option<ActiveGeneration> {
        let index = self
            .slots
            .iter()
            .position(|slot| slot.request_id == request_id)?;
        Some(self.slots.remove(index))
    }

    pub fn iter(&self) -> std::slice::Iter<'_, ActiveGeneration> {
        self.slots.iter()
    }

    pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, ActiveGeneration> {
        self.slots.iter_mut()
    }

    pub fn into_vec(self) -> Vec<ActiveGeneration> {
        self.slots
    }

    pub fn any_generating(&self) -> bool {
        self.slots
            .iter()
            .any(|slot| !slot.is_cancelling && slot.generation_started_at.is_some())
    }

    pub fn remaining_activity(&self) -> Option<crate::WorkerActivity> {
        if self.is_empty() {
            None
        } else if self.any_generating() {
            Some(crate::WorkerActivity::Generating)
        } else {
            Some(crate::WorkerActivity::PromptProcessing)
        }
    }
}

/// The worker loop can own one modality at a time; autoregressive chat may
/// hold `1..=8` concurrent slots on the loaded model.
pub enum ActiveWorkerRequest {
    Chat(ActiveChatSlots),
    Image(ActiveImageGeneration),
    Embeddings(ActiveEmbeddingsGeneration),
    Decisions(ActiveDecisionsGeneration),
    Speech(ActiveSpeechGeneration),
    Transcription(ActiveTranscriptionGeneration),
}

impl ActiveWorkerRequest {
    pub fn request_id(&self) -> RequestId {
        match self {
            Self::Chat(slots) => slots
                .first()
                .map_or(RequestId::new(0), |slot| slot.request_id),
            Self::Image(request) => request.request_id,
            Self::Embeddings(request) => request.request_id,
            Self::Decisions(request) => request.request_id,
            Self::Speech(request) => request.request_id,
            Self::Transcription(request) => request.request_id,
        }
    }

    pub fn request_ids(&self) -> Vec<RequestId> {
        match self {
            Self::Chat(slots) => slots.iter().map(|slot| slot.request_id).collect(),
            other => vec![other.request_id()],
        }
    }

    pub fn chat_slots_mut(&mut self) -> Option<&mut ActiveChatSlots> {
        match self {
            Self::Chat(slots) => Some(slots),
            _ => None,
        }
    }

    pub fn chat_stream_event_senders(
        &self,
    ) -> Vec<(RequestId, mpsc::Sender<ChatGenerationStreamEvent>)> {
        match self {
            Self::Chat(slots) => slots
                .iter()
                .filter(|slot| !slot.is_cancelling)
                .map(|slot| (slot.request_id, slot.stream_event_sender.clone()))
                .collect(),
            _ => Vec::new(),
        }
    }

    pub fn image_mut(&mut self) -> Option<&mut ActiveImageGeneration> {
        match self {
            Self::Image(request) => Some(request),
            _ => None,
        }
    }

    pub fn embeddings_mut(&mut self) -> Option<&mut ActiveEmbeddingsGeneration> {
        match self {
            Self::Embeddings(request) => Some(request),
            _ => None,
        }
    }

    /// The active image request's result channel, or `None` for any other
    /// modality.
    pub fn image_result_sender(
        &self,
    ) -> Option<mpsc::Sender<Result<ImageGenerationOutput, ImageGenerationExecutionError>>> {
        match self {
            Self::Image(request) => Some(request.image_result_sender.clone()),
            _ => None,
        }
    }

    /// The active embeddings request's result channel, or `None` for any other
    /// modality.
    pub fn embeddings_result_sender(
        &self,
    ) -> Option<mpsc::Sender<Result<EmbeddingsOutput, EmbeddingsExecutionError>>> {
        match self {
            Self::Embeddings(request) => Some(request.result_sender.clone()),
            _ => None,
        }
    }
}

impl ActiveWorkerRequest {
    pub fn decisions_mut(&mut self) -> Option<&mut ActiveDecisionsGeneration> {
        match self {
            Self::Decisions(request) => Some(request),
            _ => None,
        }
    }

    /// The active decisions request's result channel, or `None` for any other
    /// modality.
    pub fn decisions_result_sender(&self) -> Option<DecisionsResultSender> {
        match self {
            Self::Decisions(request) => Some(request.result_sender.clone()),
            _ => None,
        }
    }

    /// When a request that runs as one forward pass must have finished, or
    /// `None` for a request that reports progress instead.
    pub fn single_shot_execution_deadline(&self) -> Option<Instant> {
        match self {
            Self::Embeddings(request) => Some(request.execution_deadline),
            Self::Decisions(request) => Some(request.execution_deadline),
            Self::Transcription(request) => Some(request.execution_deadline),
            Self::Chat(_) | Self::Image(_) | Self::Speech(_) => None,
        }
    }

    pub fn transcription_mut(&mut self) -> Option<&mut ActiveTranscriptionGeneration> {
        match self {
            Self::Transcription(request) => Some(request),
            _ => None,
        }
    }

    pub fn transcription_result_sender(
        &self,
    ) -> Option<crate::serving::transcription_executor::TranscriptionResultSender> {
        match self {
            Self::Transcription(request) => Some(request.result_sender.clone()),
            _ => None,
        }
    }
}

impl ActiveWorkerRequest {
    pub fn speech_mut(&mut self) -> Option<&mut ActiveSpeechGeneration> {
        match self {
            Self::Speech(request) => Some(request),
            _ => None,
        }
    }

    /// The active speech request's result channel, or `None` for any other
    /// modality.
    pub fn speech_result_sender(&self) -> Option<SpeechResultSender> {
        match self {
            Self::Speech(request) => Some(request.speech_result_sender.clone()),
            _ => None,
        }
    }
}

/// One speech request the worker is speaking: its audio so far, segment by
/// segment, and the two bounds a stuck engine is caught by.
pub struct ActiveSpeechGeneration {
    pub _active_generation_permit: OwnedSemaphorePermit,
    pub request_id: RequestId,
    pub execution_deadline: Instant,
    pub progress_stall_deadline: Instant,
    pub progress_stall_timeout: Duration,
    /// 16-bit samples of every segment spoken so far, in order.
    pub pcm16_bytes: Vec<u8>,
    /// The most audio this request may collect; it scales with the pace
    /// asked for, since slow speech of the same text is longer.
    pub maximum_audio_bytes: usize,
    /// The worker spoke more than `maximum_audio_bytes`; the rest is
    /// dropped and the request fails when it completes.
    pub has_exceeded_audio_limit: bool,
    pub completed_segments: u32,
    pub terminal_received_at: Option<Instant>,
    pub speech_result_sender: SpeechResultSender,
    pub terminal_outcome: Option<Result<crate::SpeechOutput, audio_contract::SpeechFailure>>,
}

/// Active daemon-side state shared by every single-shot helper request
/// (embeddings, decisions, and transcription).
pub struct ActiveSingleShotGeneration<Output, Failure, ExecutionError> {
    pub _active_generation_permit: OwnedSemaphorePermit,
    pub request_id: RequestId,
    pub terminal_received_at: Option<tokio::time::Instant>,
    pub execution_deadline: Instant,
    pub result_sender: mpsc::Sender<Result<Output, ExecutionError>>,
    pub terminal_outcome: Option<Result<Output, Failure>>,
}

impl<Output, Failure, ExecutionError> ActiveSingleShotGeneration<Output, Failure, ExecutionError> {
    pub(in crate::worker) fn from_admitted(
        admitted_request: crate::worker::request_kind_admission::AdmittedRequest<
            Result<Output, ExecutionError>,
        >,
    ) -> Self {
        let execution_deadline = admitted_request.single_shot_execution_deadline();
        Self::from_admitted_with_deadline(admitted_request, execution_deadline)
    }

    pub(in crate::worker) fn from_admitted_with_timeout(
        admitted_request: crate::worker::request_kind_admission::AdmittedRequest<
            Result<Output, ExecutionError>,
        >,
        execution_timeout: Duration,
    ) -> Self {
        let execution_deadline = admitted_request.execution_started_at + execution_timeout;
        Self::from_admitted_with_deadline(admitted_request, execution_deadline)
    }

    fn from_admitted_with_deadline(
        admitted_request: crate::worker::request_kind_admission::AdmittedRequest<
            Result<Output, ExecutionError>,
        >,
        execution_deadline: Instant,
    ) -> Self {
        Self {
            _active_generation_permit: admitted_request.active_generation_permit,
            request_id: admitted_request.request_id,
            terminal_received_at: None,
            execution_deadline,
            result_sender: admitted_request.result_sender,
            terminal_outcome: None,
        }
    }

    pub fn record_terminal_outcome(
        &mut self,
        outcome: Result<Output, Failure>,
        duplicate_message: &'static str,
    ) -> Result<(), crate::WorkerControlError> {
        if self.terminal_outcome.is_some() {
            return Err(crate::worker::event_handler::protocol_violation(
                duplicate_message,
            ));
        }
        self.terminal_outcome = Some(outcome);
        self.terminal_received_at = Some(tokio::time::Instant::now());
        Ok(())
    }
}

pub type ActiveDecisionsGeneration = ActiveSingleShotGeneration<
    DecisionsOutput,
    decision_contract::DecisionFailure,
    crate::DecisionsExecutionError,
>;

pub type ActiveTranscriptionGeneration = ActiveSingleShotGeneration<
    crate::TranscriptionOutput,
    audio_contract::TranscriptionFailure,
    crate::TranscriptionExecutionError,
>;

pub struct ActiveImageGeneration {
    pub _active_generation_permit: OwnedSemaphorePermit,
    pub request_id: RequestId,
    pub model_id: String,
    pub settings: ipc_protocol::ImageGenerationSettings,
    pub admitted_at: Instant,
    pub queue_wait_elapsed: std::time::Duration,
    pub swap_load_elapsed: std::time::Duration,
    pub execution_started_at: Instant,
    pub execution_deadline: Instant,
    pub progress_stall_deadline: Instant,
    pub progress_stall_timeout: std::time::Duration,
    pub latest_phase: Option<ImageGenerationPhase>,
    pub latest_completed_steps: u16,
    pub latest_elapsed_millis: u64,
    pub terminal_received_at: Option<Instant>,
    pub image_result_sender:
        mpsc::Sender<Result<ImageGenerationOutput, ImageGenerationExecutionError>>,
    pub terminal_outcome: Option<Result<ImageGenerationOutput, ImageGenerationFailureReason>>,
}

pub type ActiveEmbeddingsGeneration =
    ActiveSingleShotGeneration<EmbeddingsOutput, EmbeddingsFailureReason, EmbeddingsExecutionError>;

pub struct ActiveGeneration {
    pub _active_generation_permit: OwnedSemaphorePermit,
    pub _large_context_slot_permit: Option<OwnedSemaphorePermit>,
    pub generated_token_count: u16,
    pub generation_started_at: Option<Instant>,
    pub generation_preparation_started_at: Option<Instant>,
    pub generation_preparation_elapsed_millis: Option<u64>,
    pub first_decode_forward_elapsed_millis: Option<u64>,
    pub time_to_first_output_millis: Option<u64>,
    pub final_resident_expert_count: Option<u32>,
    pub final_resident_expert_payload_bytes: Option<u64>,
    pub latest_generation_progress_token_count: u16,
    pub max_output_tokens: Option<u16>,
    pub next_sequence_number: u16,
    pub next_tool_call_index: u16,
    /// Tool calls emitted so far, accumulated for completion attribution.
    /// Bounded at write time so the completion log never grows without bound.
    pub completed_tool_calls: Vec<CompletedToolCall>,
    pub request_started_at: Instant,
    pub preparation_stage_started_at: Option<(ipc_protocol::PromptPreparationStage, Instant)>,
    pub prefill_phase_started_at: Option<(ipc_protocol::WorkerPromptProcessingPhase, Instant)>,
    pub prefill_work: RequestPrefillWork,
    pub maximum_mlx_peak_memory_bytes: Option<u64>,
    pub last_mlx_active_memory_bytes: Option<u64>,
    pub request_id: RequestId,
    pub stream_event_sender: mpsc::Sender<ChatGenerationStreamEvent>,
    /// Whether this request generates or only counts its prompt tokens; a
    /// count completes through the same path but stays out of the
    /// performance and attribution logs.
    pub chat_work: ChatWork,
    /// What drafting did for this reply, from the worker's report just
    /// before completion; `None` when it never drafted.
    pub drafting_statistics: Option<ipc_protocol::RequestDraftingStatistics>,
    /// True once this slot's HTTP caller disconnected while sibling chat slots
    /// remained active, so its trailing worker events drain silently without
    /// interrupting siblings.
    pub is_cancelling: bool,
}

/// A request's prompt work so far, from its latest prompt progress event:
/// the worker's measured prompt time and the tokens it computed in it
/// (restored and adopted prefixes are not among them), both cumulative.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RequestPrefillWork {
    pub elapsed_millis: u64,
    pub computed_token_count: u32,
}

impl ActiveGeneration {
    /// Daemon wall-clock origin for the active prompt-preparation stage,
    /// resetting whenever `stage` changes so prior queue/load/cache phases do
    /// not inflate later preparation stages (#3785).
    pub fn preparation_stage_started_at(
        &mut self,
        stage: ipc_protocol::PromptPreparationStage,
    ) -> Instant {
        match self.preparation_stage_started_at {
            Some((recorded_stage, started_at)) if recorded_stage == stage => started_at,
            _ => {
                let now = Instant::now();
                self.preparation_stage_started_at = Some((stage, now));
                now
            }
        }
    }

    /// Daemon wall-clock origin for the active text-prefill phase, stamped on
    /// the first `PrefillProgress` event of `phase` so cold ANE vision
    /// compilation, image encoding, model load, and `astro_ssd_prompt_cache`
    /// restoration never dilute live prefill `tok/s` or `ETA` (#3785).
    pub fn prefill_phase_started_at(
        &mut self,
        phase: ipc_protocol::WorkerPromptProcessingPhase,
    ) -> Instant {
        match self.prefill_phase_started_at {
            Some((recorded_phase, started_at)) if recorded_phase == phase => started_at,
            _ => {
                let now = Instant::now();
                self.prefill_phase_started_at = Some((phase, now));
                now
            }
        }
    }

    /// Folds one observed MLX peak sample into the request's durable peak
    /// record.
    ///
    /// The MLX peak counter resets at MLX buffer-cache cleanups, so a later
    /// sample can read a lower window peak than an earlier one; the durable
    /// claim is a request maximum, so it must retain the highest window seen.
    /// Every event that carries a worker memory snapshot must route through
    /// here so the durable record never under-reports a transient the status
    /// endpoint visibly published.
    pub fn fold_observed_mlx_peak_memory_bytes(&mut self, observed_peak_memory_bytes: u64) {
        self.maximum_mlx_peak_memory_bytes = Some(
            self.maximum_mlx_peak_memory_bytes
                .unwrap_or(0)
                .max(observed_peak_memory_bytes),
        );
    }
}

/// The mutable worker-loop state that generation, memory, and process
/// handling all operate on: the supervised process, the readiness/model-load
/// deadline pair, the request that may be active, and the two telemetry
/// logs. Giving the repeating cluster one name keeps function signatures at
/// the loop boundary readable; every consumer destructures it back into
/// locals, so field borrows stay disjoint exactly as with individual
/// parameters.
pub struct WorkerLoopState<'a> {
    pub worker_process: &'a mut WorkerProcess,
    pub health_snapshot: &'a Arc<RwLock<WorkerHealthSnapshot>>,
    pub is_ready: &'a mut bool,
    pub model_load_deadline: &'a mut Option<Instant>,
    pub active_request: &'a mut Option<ActiveWorkerRequest>,
    pub performance_log: &'a mut GenerationPerformanceLog,
    pub completion_log: &'a mut CompletionAttributionLog,
    pub model_load_timeout: Duration,
}

impl WorkerLoopState<'_> {
    /// Forwards one worker-process event into the shared health, deadline,
    /// active-request, and telemetry handler.
    pub(in crate::worker) fn apply_worker_event(
        &mut self,
        worker_event: ipc_protocol::WorkerEvent,
    ) -> Result<(), WorkerControlError> {
        crate::worker::event_handler::handle_worker_event(
            worker_event,
            self.health_snapshot,
            self.is_ready,
            self.model_load_deadline,
            self.active_request,
            self.performance_log,
            self.completion_log,
        )
    }
}
