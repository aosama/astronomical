use serde::{Deserialize, Serialize};

pub use crate::codec::worker_event::WorkerEvent;
use crate::expert_layer_seating::ExpertLayerSeatingCounts;
use crate::worker_memory_ledger_snapshot::WorkerMemoryLedgerSnapshot;
use crate::{
    ChatGenerationCommand, DecisionTrainingCommand, DecisionsCommand, EmbeddingsCommand,
    ImageGenerationCommand, SpeechCommand, TranscriptionCommand, WorkerModelConfiguration,
    WorkerStartupConfiguration,
};

/// Maximum serialized payload accepted inside one length-delimited worker frame,
/// aligned with `rest-contract` so one validated HTTP request fits one IPC frame.
pub const MAX_IPC_FRAME_BYTES: usize = rest_contract::MAX_REQUEST_BODY_BYTES;

/// Daemon-local correlation identifier for one generation request.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(transparent)]
pub struct RequestId(u64);

impl RequestId {
    /// Creates a request identifier from a daemon-local monotonic value.
    #[must_use]
    pub const fn new(raw_request_id: u64) -> Self {
        Self(raw_request_id)
    }

    /// Returns the numeric correlation value used in diagnostics.
    #[must_use]
    pub const fn value(self) -> u64 {
        self.0
    }
}

/// Per-request target-model work that was eligible for and restored from reusable prompt state.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub struct WorkerPromptWorkReuse {
    pub target_eligible_token_count: u64,
    pub target_restored_token_count: u64,
}

/// Current sparse-expert weight residency exposed by the local worker.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpertMemoryMode {
    /// Every target layer has complete sparse experts resident.
    Resident,
    /// Some routed experts are retained while misses still page.
    Hybrid,
    /// No sparse expert payload is retained; every miss pages from storage.
    Paged,
}

/// Final concrete sparse-expert topology copied from the model owner.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct WorkerExpertResidencySnapshot {
    pub total_layer_count: u32,
    pub resident_expert_count: u32,
    pub resident_expert_payload_bytes: u64,
    /// Expert-library bytes if every sparse expert were resident. Zero means
    /// the worker could not measure the library, and Observatory must not
    /// invent a remainder from the model file size.
    pub complete_expert_payload_byte_count: u64,
    /// Experts in one sparse layer. The engine uses one capacity
    /// for every layer; zero means the layer strip has nothing to draw.
    pub expert_capacity: u32,
    /// Retained counts for the layer map. Older workers omit the field;
    /// the zero seating means Observatory waits for the end-of-reply topology.
    #[serde(default)]
    pub layer_seating: ExpertLayerSeatingCounts,
    /// A dense model's decoder layers: how many stay in RAM and what the
    /// rest read from the SSD (issue #1985). `None` for a sparse model, or
    /// a dense one that keeps everything on an engine that never streams.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dense_layers: Option<WorkerDenseLayerResidency>,
}

/// Where a dense model's decoder layers live while it serves.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub struct WorkerDenseLayerResidency {
    pub decoder_layer_count: u32,
    /// Leading layers kept in RAM; the rest are read from the SSD for every
    /// forward that runs them.
    pub kept_layer_count: u32,
    pub streamed_layer_payload_bytes: u64,
}

/// One decoder layer's retained sparse-expert identities at a snapshot instant.
///
/// The identities come from the warm slot tables of the `astro_expert_cache`, so a layer with no
/// warm table simply does not appear in the snapshot; absence means "every
/// routed expert of this layer still streams from storage".
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct WorkerExpertLayerTopology {
    pub layer_index: u32,
    /// Expert ids currently retained in RAM by this layer, sorted ascending.
    pub retained_expert_ids: Vec<u32>,
    /// Retained payload bytes the warm table accounts for this layer.
    pub retained_payload_bytes: u64,
    /// True when the layer's table holds every expert of the layer.
    pub is_complete_layer: bool,
    /// Prefill-plus-decode demand the retained experts cover, the same
    /// coverage score the residency planner arbitrates with.
    pub covered_demand: u64,
}

/// Session-scoped expert-streaming measurements exposed to the daemon.
///
/// Counters accumulate from the worker's per-request performance-attribution
/// reports across every generation of the current engine load, so the values
/// describe the whole serving session rather than one request. The topology
/// is the `astro_expert_cache` truth at the instant of the snapshot.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct WorkerExpertStreamingStats {
    pub model_id: Option<String>,
    pub expert_memory_mode: ExpertMemoryMode,
    pub expert_residency: WorkerExpertResidencySnapshot,
    /// Layers with a warm expert table right now.
    pub layer_topology: Vec<WorkerExpertLayerTopology>,
    /// Routed assignments served from retained RAM this session.
    pub retained_route_assignment_count: u64,
    /// Routed assignments read from storage this session.
    pub storage_route_assignment_count: u64,
    /// Decode layer-tokens whose routed experts were all warm. Classified once
    /// per layer per token, so these count layer-tokens, not tokens (issue
    /// #1715).
    pub hot_route_fully_covered_layer_token_count: u64,
    /// Decode layer-tokens with some warm and some cold routed experts.
    pub hot_route_partially_covered_layer_token_count: u64,
    /// Decode layer-tokens with no warm routed experts.
    pub hot_route_missed_layer_token_count: u64,
    /// Logical positional reads issued for expert payloads this session.
    pub expert_source_read_call_count: u64,
    pub expert_source_read_byte_count: u64,
    pub expert_source_read_elapsed_nanoseconds: u64,
    /// Positional-read time attributable to prefill page streams.
    pub prefill_source_read_elapsed_nanoseconds: u64,
    /// Positional-read time attributable to decode page streams; the only
    /// seconds the decode time-saved estimate may divide by decode misses.
    pub decode_source_read_elapsed_nanoseconds: u64,
    /// Physical disk bytes the process read since expert streaming began,
    /// or `None` when the platform cannot sample process I/O. Wider than
    /// expert paging: process-attributed, so other worker reads count too.
    pub expert_source_physical_disk_read_bytes: Option<u64>,
    /// Storage bytes a server without the `astro_expert_cache` would have read for the routes that
    /// seated complete layers served from RAM instead (issue #1715).
    pub avoided_complete_layer_source_bytes: u64,
    /// Expert payload bytes prefill had to stream from storage.
    pub mandatory_prefill_source_bytes: u64,
    /// Expert payload bytes decode had to stream from storage.
    pub mandatory_decode_source_bytes: u64,
    /// Session totals of expert routing and streaming behind this snapshot.
    /// Prompt and generated tokens are the finalized request's own counts:
    /// the daemon accumulates them across events for session totals.
    pub prompt_token_count: u64,
    pub generated_token_count: u64,
    /// How the reply that just finished used the caches, token by token;
    /// `None` from an engine that does not record it.
    #[serde(default)]
    pub last_reply_memory_record: Option<crate::ReplyMemoryRecord>,
}

/// Which files inside the `astro_ssd_prompt_cache` a clear command removes.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AstroSsdPromptCacheClearScope {
    /// Remove both saved prompt decoder-state blocks and saved visual embeddings.
    #[default]
    All,
    /// Remove only language decoder-state blocks (`blocks/`), preserving
    /// `visual_embeddings/` because vision-tower embeddings are invariant
    /// to Layer-1 language N-gram weight edits.
    LanguageBlocksOnly,
}

/// Real pre-prefill preparation stage reported by the worker during `start_generation`.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptPreparationStage {
    /// Tokenizing or initializing prompt state before prefill begins.
    PreparingPrompt,
    /// Loading saved `astro_ssd_prompt_cache` blocks from SSD into GPU state.
    RestoringAstroSsdPromptCache,
    /// Running the vision tower to encode uncached prompt images.
    EncodingImages,
}

impl PromptPreparationStage {
    /// Public status phase label used by `/v1/status`, client activity, and UIs.
    #[must_use]
    pub const fn status_phase_label(self) -> &'static str {
        match self {
            Self::PreparingPrompt => "preparing_prompt",
            Self::RestoringAstroSsdPromptCache => "restoring_prompt_cache",
            Self::EncodingImages => "encoding_images",
        }
    }
}

/// Model currently processing the active prompt phase.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerPromptProcessingPhase {
    /// The target model is processing protected or selected prompt work.
    #[default]
    Target,
}

/// Lifecycle point at which the worker observed MLX allocator memory.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MlxMemorySnapshotSource {
    /// The model became resident in the worker.
    ModelLoaded,
    /// A prompt-processing chunk completed.
    Prefill,
    /// One-token-ahead decode work was submitted to MLX.
    DecodeSubmitted,
    /// Request state and reclaimable allocator memory were released.
    Finalized,
    /// The ready worker was idle when the daemon requested a refresh.
    IdlePoll,
    /// A live MLX memory-ceiling control operation completed.
    MemoryLimitAdjusted,
    /// One image render step completed while generation was still active.
    ImageGenerationStep,
    /// One speech segment was spoken while its request was still active.
    SpeechSegment,
    /// A GPU-backed Qwen4 Layer-1 PLE N-gram job emitted a live progress tick.
    NgramDatabase,
}

/// One worker-owned MLX allocator observation reconciled into user-visible owners.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct WorkerMlxMemorySnapshot {
    pub source: MlxMemorySnapshotSource,
    pub active_memory_bytes: u64,
    pub mlx_buffer_cache_bytes: u64,
    pub peak_memory_bytes: u64,
    pub expert_payload_bytes: u64,
    pub model_core_payload_bytes: u64,
    pub context_state_payload_bytes: u64,
    /// Reason-tagged split of the ceiling's unused headroom at this instant
    /// (issue #510), composed by the same budget owner the engine acts on.
    /// `None` from engines without a memory governor.
    #[serde(default)]
    pub memory_ceiling_utilization: Option<WorkerMemoryCeilingUtilizationSnapshot>,
    /// The memory ledger's view of the same instant (issue #2221). `None`
    /// before a model's first measured step and from engines without a
    /// memory governor.
    #[serde(default)]
    pub memory_ledger: Option<WorkerMemoryLedgerSnapshot>,
}

/// How far a prompt that is read one layer at a time has got.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct WorkerPromptLayerProgress {
    /// Layers that have read the current layer-major prefill group so far.
    pub completed_layer_count: u32,
    /// Layers the group has to pass through in all.
    pub layer_count: u32,
    /// Tokens belonging to the in-flight layer-major prefill group (`0` when
    /// omitted by legacy payloads, which treats the group as the full remaining
    /// prompt).
    #[serde(default)]
    pub group_token_count: u32,
}

/// One utilization decomposition published beside its memory snapshot.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct WorkerMemoryCeilingUtilizationSnapshot {
    pub unused_headroom_bytes: u64,
    pub reserved_model_core_slack_bytes: u64,
    pub reserved_context_growth_bytes: u64,
    pub reserved_activation_and_workspace_bytes: u64,
    pub unseated_expert_entitlement_bytes: u64,
    /// Room under the limit that nothing needs. Absent from engines that
    /// do not report it.
    #[serde(default)]
    pub unneeded_headroom_bytes: u64,
    /// Room left unused so memory macOS has wired stays under its line.
    /// Absent from engines that do not report it.
    #[serde(default)]
    pub reserved_system_wired_ceiling_bytes: u64,
    /// Room kept free for the `mlx_buffer_cache`. Absent from engines that
    /// do not report it.
    #[serde(default)]
    pub reserved_mlx_buffer_cache_bytes: u64,
    /// Active Apple Neural Engine wired program and IOSurface bytes governed
    /// under the ceiling (#3002). Absent from engines that do not report it.
    #[serde(default)]
    pub reserved_neural_engine_wired_bytes: u64,
    pub unexplained_headroom_bytes: u64,
    pub owner_overrun_bytes: u64,
}

/// A command sent from the HTTP process to its one inference worker.
// Not `Eq`: a decisions command carries the caller's JSON, whose floats
// have no total equality.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum WorkerCommand {
    /// Supplies immutable startup configuration before any worker operation.
    InitializeWorker(WorkerStartupConfiguration),
    /// Starts one bounded structured-chat generation.
    Generate(ChatGenerationCommand),
    /// Counts the prompt tokens one structured-chat request would prefill,
    /// through the same template, tokenizer, and image-token expansion as
    /// `Generate`, without running the model. The worker answers with one
    /// `Completed` event carrying the count and zero generated tokens, or
    /// with `Failed` when preparation rejects the request.
    CountChatTokens(ChatGenerationCommand),
    /// Starts one bounded text-to-image generation.
    GenerateImage(ImageGenerationCommand),
    /// Starts one bounded text-embedding request.
    GenerateEmbeddings(EmbeddingsCommand),
    /// Starts one decision request: typed questions about a state.
    GenerateDecisions(DecisionsCommand),
    /// Starts training the loaded decision model's final layers, a step at a time.
    TrainDecisionModel(DecisionTrainingCommand),
    /// Starts one speech request, spoken a segment at a time.
    GenerateSpeech(SpeechCommand),
    /// Starts one speech-to-text transcription request.
    TranscribeAudio(TranscriptionCommand),
    /// Stops the active generation with this request identifier.
    Cancel { request_id: RequestId },
    /// Swaps the loaded model to a different model directory.
    /// The worker unloads the current model, validates and loads the new one,
    /// then emits a ModelSwapped event with the new model_id and capabilities.
    SwapModel {
        /// Absolute path to the new model directory.
        model_directory: String,
        /// Fully resolved policy for this selected canonical model.
        model_configuration: WorkerModelConfiguration,
    },
    /// Requests one MLX memory observation from a ready idle worker.
    SampleMlxMemory,
    /// Replaces the worker's effective MLX process memory ceiling while idle.
    UpdateMlxMemoryLimit {
        /// Validated effective MLX ceiling in exact bytes.
        effective_mlx_memory_ceiling_bytes: u64,
        /// Configuration generation that owns the accepted memory policy.
        configuration_generation: String,
    },
    /// Requests the worker delete the persistent astro SSD prompt cache on SSD.
    ClearAstroSsdPromptCache {
        /// Optional scoped model identity. `None` clears everything.
        model_id: Option<String>,
        /// Which `astro_ssd_prompt_cache` artifacts to remove.
        #[serde(default)]
        clear_scope: AstroSsdPromptCacheClearScope,
    },
    /// Runs a Qwen4 Layer-1 PLE N-gram compilation, 360-degree X-ray probe,
    /// causal ablation, or zero-hint verification job (issue #3578).
    NgramDatabase {
        request_id: RequestId,
        job: ngram_database_contract::NgramWorkerJob,
    },
}
