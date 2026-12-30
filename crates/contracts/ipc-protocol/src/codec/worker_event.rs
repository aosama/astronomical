use audio_contract::{SpeechFailure, TranscriptionFailure};
use decision_contract::decision_training_job::{DecisionTrainingOutcome, DecisionTrainingStage};
use decision_contract::{DecisionFailure, QuestionOutcome};
use serde::{Deserialize, Serialize};

use crate::codec::protocol_message::{
    ExpertMemoryMode, PromptPreparationStage, RequestId, WorkerExpertResidencySnapshot,
    WorkerExpertStreamingStats, WorkerMlxMemorySnapshot, WorkerPromptLayerProgress,
    WorkerPromptProcessingPhase, WorkerPromptWorkReuse,
};
use crate::{
    ChatGenerationCompletionReason, ChatGenerationFailureReason, ChatGenerationOutput,
    EmbeddingsFailureReason, GeneratedImage, ImageGenerationFailureReason, ImageGenerationPhase,
    ImageGenerationResultMetadata, SpeechResultMetadata, SpokenAudioSegment,
    WorkerAstroSsdPromptCacheRequestDiagnostics, WorkerModelCapabilities,
    WorkerRuntimeFeatureConfiguration,
};

/// An event emitted by the inference worker.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum WorkerEvent {
    /// Confirms the feature settings applied by the currently running worker.
    ///
    /// A fresh idle worker emits this after its Idle event. A loaded model emits
    /// it again after applying the selected model's runtime configuration.
    RuntimeFeatureConfigurationApplied {
        worker_runtime_feature_configuration: WorkerRuntimeFeatureConfiguration,
    },
    /// Reports that the worker process is running without a model loaded.
    ///
    /// The daemon must send `SwapModel` before forwarding the first
    /// generation request.
    Idle {
        /// Immutable machine-derived MLX ceiling in bytes.
        machine_mlx_memory_ceiling_bytes: u64,
        /// Worker-configured effective MLX graph-evaluation ceiling in bytes.
        effective_mlx_memory_ceiling_bytes: u64,
        /// Positive no-model MLX minimum in bytes.
        minimum_mlx_memory_ceiling_bytes: u64,
        /// GPU memory macOS lets this worker keep wired, when a wired claim
        /// was granted at startup. `None` means pageable serving with no
        /// wired pool. The effective ceiling never exceeds this budget, so
        /// status consumers can name the operating-system bound whenever it
        /// clamps the configured ceiling (issue #1282).
        wired_residency_budget_bytes: Option<u64>,
    },
    /// Delivers an explicitly requested idle or model-load MLX observation.
    ///
    /// The residency snapshot is captured at the same instant as the memory
    /// snapshot so the public status can never pair a fresh measurement with a
    /// stale residency claim (issue #337).
    MlxMemorySample {
        mlx_memory_snapshot: Option<WorkerMlxMemorySnapshot>,
        expert_residency: Option<WorkerExpertResidencySnapshot>,
    },
    /// Reports one accepted live MLX memory-ceiling adjustment.
    MlxMemoryLimitChanged {
        effective_mlx_memory_ceiling_bytes: u64,
        minimum_mlx_memory_ceiling_bytes: u64,
        expert_memory_mode: ExpertMemoryMode,
        mlx_memory_snapshot: Option<WorkerMlxMemorySnapshot>,
        /// Sparse-expert ownership after the adjustment, when the model has experts.
        expert_residency: Option<WorkerExpertResidencySnapshot>,
    },
    /// Reports that an MLX memory-ceiling adjustment was rejected without mutation.
    MlxMemoryLimitRejected {
        requested_mlx_memory_ceiling_bytes: u64,
        minimum_mlx_memory_ceiling_bytes: u64,
        machine_mlx_memory_ceiling_bytes: u64,
        reason: String,
    },
    /// Reports a change in sparse-expert residency without affecting model output.
    ExpertMemoryModeChanged {
        expert_memory_mode: ExpertMemoryMode,
    },
    /// Reports what the loaded model's opt-in Neural Engine prefill is doing.
    /// Absent after a load means the setting was off.
    NeuralEnginePrefillChanged {
        neural_engine_prefill: crate::NeuralEnginePrefillStatus,
    },
    /// Reports what the loaded model's pre-baked Apple Neural Engine vision
    /// tower is doing and how much visual work it has offloaded from the GPU.
    NeuralEngineVisionChanged {
        neural_engine_vision: crate::NeuralEngineVisionStatus,
    },
    /// What drafting did for one reply; sent just before its `Completed`,
    /// and only when the reply drafted.
    DraftingReport {
        request_id: RequestId,
        drafting: crate::RequestDraftingStatistics,
    },
    /// Reports whether the loaded model drafts with a DFlash draft model.
    /// Sent once a load settles; absent for engines that never look for
    /// one.
    DraftModelChanged {
        draft_model: crate::DraftModelStatus,
    },
    /// Reports what the GPU's capability probes proved about Astronomical's
    /// own Metal kernels and which of them the loaded model holds. Sent once
    /// a load settles; absent for engines without custom kernels.
    CustomMetalKernelsChanged {
        custom_metal_kernels: crate::CustomMetalKernelReport,
    },
    /// Reports the prompt chunk the loaded model reads prompts in, and what
    /// decided it. Sent once a load settles; absent for engines that read
    /// prompts some other way.
    PromptProcessingChunkChanged {
        prompt_processing_chunk: crate::PromptProcessingChunkReport,
    },
    /// Reports live memory-governed multi-slot admission and active slot
    /// counts (`1..=8` slots, issue #3093).
    ParallelSlotsChanged {
        parallel_slots: crate::ParallelSlotsStatus,
    },
    /// Says where one prompt chunk ran. A fact about the model's programs rather than
    /// the request, so it stays meaningful if that request has since been cancelled.
    NeuralEngineChunkFinished {
        report: crate::NeuralEngineChunkReport,
    },
    /// Announces a model load, before readiness. The daemon keeps it and clears it
    /// when the load ends, however it ends.
    ModelLoadInFlight {
        model_load_in_flight: crate::ModelLoadInFlight,
    },
    /// Reports final engine residency and MLX memory after request cleanup.
    ///
    /// This is separate from prompt-progress telemetry because automatic expert
    /// retention can grow after the final prefill measurement.
    GenerationFinalized {
        request_id: RequestId,
        expert_memory_mode: Option<ExpertMemoryMode>,
        /// Present when post-cleanup MLX memory could be observed.
        mlx_memory_snapshot: Option<WorkerMlxMemorySnapshot>,
        expert_residency: Option<WorkerExpertResidencySnapshot>,
    },
    /// Reports session-scoped expert-streaming statistics after each
    /// generation finalizes.
    ///
    /// Emitted by the worker whenever the text engine completes a
    /// generation, so the daemon can expose astro expert cache benefits through
    /// `GET /v1/experts/stats` without touching worker-owned state itself.
    ExpertStreamingStats { stats: WorkerExpertStreamingStats },
    /// Reports image-generation phase and denoising-step progress.
    ImageGenerationProgress {
        request_id: RequestId,
        phase: ImageGenerationPhase,
        completed_steps: u16,
        total_steps: u16,
        elapsed_millis: u64,
        /// Present when the image engine could observe MLX memory at this step
        /// boundary, so the menu shows a measured footprint mid-render.
        mlx_memory_snapshot: Option<WorkerMlxMemorySnapshot>,
    },
    /// Delivers one completed encoded image and its reproducibility metadata.
    ImageGenerationCompleted {
        request_id: RequestId,
        generated_image: GeneratedImage,
        result_metadata: ImageGenerationResultMetadata,
    },
    /// Reports a request-scoped image failure that leaves the worker responsive.
    ImageGenerationFailed {
        request_id: RequestId,
        reason: ImageGenerationFailureReason,
    },
    /// Confirms that image request state has been released after any outcome.
    ImageGenerationFinalized {
        request_id: RequestId,
        elapsed_millis: u64,
        /// Present when the image engine observed MLX after releasing request arrays and the MLX buffer cache.
        mlx_memory_snapshot: Option<WorkerMlxMemorySnapshot>,
    },
    /// Delivers one completed embedding vector per input, in request order.
    EmbeddingsCompleted {
        request_id: RequestId,
        embeddings: Vec<Vec<f32>>,
        input_token_counts: Vec<u32>,
        elapsed_millis: u64,
    },
    /// Reports a request-scoped embeddings failure that leaves the worker responsive.
    EmbeddingsFailed {
        request_id: RequestId,
        reason: EmbeddingsFailureReason,
    },
    /// Confirms that embeddings request state has been released after any outcome.
    EmbeddingsFinalized {
        request_id: RequestId,
        elapsed_millis: u64,
        /// Present when the embedding engine observed MLX after releasing request arrays and the MLX buffer cache.
        mlx_memory_snapshot: Option<WorkerMlxMemorySnapshot>,
    },
    /// Delivers one outcome per question, in request order.
    DecisionsCompleted {
        request_id: RequestId,
        question_outcomes: Vec<QuestionOutcome>,
        /// The tokens the model read across all questions.
        input_token_count: u32,
        elapsed_millis: u64,
    },
    /// Reports how far a training has got while it continues.
    DecisionTrainingProgress {
        request_id: RequestId,
        stage: DecisionTrainingStage,
        completed: u64,
        total: u64,
    },
    /// Delivers a finished training: answers, trained scores and tensors.
    DecisionModelTrained {
        request_id: RequestId,
        outcome: Box<DecisionTrainingOutcome>,
        elapsed_millis: u64,
    },
    /// Reports a request-scoped decisions failure that leaves the worker responsive.
    DecisionsFailed {
        request_id: RequestId,
        reason: DecisionFailure,
    },
    /// Confirms that decisions request state has been released after any outcome.
    DecisionsFinalized {
        request_id: RequestId,
        elapsed_millis: u64,
        /// Present when the decision engine observed MLX after releasing request arrays and the MLX buffer cache.
        mlx_memory_snapshot: Option<WorkerMlxMemorySnapshot>,
    },
    /// Delivers one spoken segment's audio while its request continues.
    SpeechSegmentSpoken {
        request_id: RequestId,
        audio_segment: SpokenAudioSegment,
        completed_segments: u32,
        total_segments: u32,
        /// The model stopped before saying the segment to its end; the audio is kept.
        was_cut_short: bool,
        elapsed_millis: u64,
        mlx_memory_snapshot: Option<WorkerMlxMemorySnapshot>,
    },
    /// Reports that every segment was spoken; the audio was sent segment by segment.
    SpeechCompleted {
        request_id: RequestId,
        result_metadata: SpeechResultMetadata,
    },
    /// Reports a request-scoped speech failure that leaves the worker responsive.
    SpeechFailed {
        request_id: RequestId,
        reason: SpeechFailure,
    },
    /// Delivers the transcribed text for a completed speech-to-text request.
    TranscriptionCompleted {
        request_id: RequestId,
        text: String,
        detected_language: Option<String>,
        duration_seconds: f64,
        elapsed_millis: u64,
    },
    /// Reports a request-scoped transcription failure that leaves the worker responsive.
    TranscriptionFailed {
        request_id: RequestId,
        reason: TranscriptionFailure,
    },
    /// Confirms transcription request state was released after any outcome.
    TranscriptionFinalized {
        request_id: RequestId,
        elapsed_millis: u64,
        mlx_memory_snapshot: Option<WorkerMlxMemorySnapshot>,
    },
    /// Confirms that speech request state has been released after any outcome.
    SpeechFinalized {
        request_id: RequestId,
        elapsed_millis: u64,
        /// Present when the speech engine observed MLX after releasing request memory.
        mlx_memory_snapshot: Option<WorkerMlxMemorySnapshot>,
    },
    /// Reports that the configured model finished loading.
    Ready {
        model_id: String,
        capabilities: WorkerModelCapabilities,
    },
    /// Delivers one or more ordered model outputs in a single frame.
    Output {
        request_id: RequestId,
        sequence_number: u16,
        generated_token_count: u16,
        outputs: Vec<ChatGenerationOutput>,
        /// Present when this output follows a measured decode boundary.
        mlx_memory_snapshot: Option<WorkerMlxMemorySnapshot>,
        /// Sparse-expert ownership captured with the same decode observation.
        expert_residency: Option<WorkerExpertResidencySnapshot>,
    },
    /// Reports real pre-prefill preparation progress while `start_generation`
    /// is restoring `astro_ssd_prompt_cache` blocks or encoding vision images.
    PromptPreparationProgress {
        request_id: RequestId,
        stage: PromptPreparationStage,
        completed_units: u32,
        total_units: u32,
        elapsed_millis: u64,
    },
    /// Reports initial prompt-processing status or one completed prompt-processing chunk.
    PrefillProgress {
        request_id: RequestId,
        prompt_processing_phase: WorkerPromptProcessingPhase,
        processed_tokens: u32,
        total_tokens: u32,
        elapsed_millis: u64,
        /// Present with completed chunks; model evaluation time before allocator cleanup.
        forward_prefill_chunk_elapsed_millis: Option<u64>,
        /// Present only after the engine completes and measures a prefill chunk.
        completed_prefill_chunk_tokens: Option<u32>,
        /// Present with completed chunks; worker-owned MLX allocator observation.
        mlx_memory_snapshot: Option<WorkerMlxMemorySnapshot>,
        /// Current retained-expert ownership after this prompt-processing boundary.
        expert_residency: Option<WorkerExpertResidencySnapshot>,
        /// Present while a prompt is read one layer at a time: no token is
        /// finished until the last layer, so progress is counted in layers.
        prompt_layer_progress: Option<WorkerPromptLayerProgress>,
    },
    /// Reports the explicit barrier between final prompt processing and first decode.
    ///
    /// Sent as soon as the last prompt token is processed, before the engine
    /// reconciles expert residency for decoding, so the status leaves "prompt
    /// processing" the moment prompt work ends. The residency is then `None`:
    /// at this instant it is still the prefill policy, which must not be
    /// reported as the decode residency; the first decode observation
    /// carries the reconciled one.
    GenerationPreparationStarted {
        request_id: RequestId,
        /// Full residency at the preparation barrier, including the expert
        /// library size, when the engine has already reconciled it.
        expert_residency: Option<WorkerExpertResidencySnapshot>,
        /// Memory observation captured at the same owner-thread instant as the residency.
        mlx_memory_snapshot: Option<WorkerMlxMemorySnapshot>,
    },
    /// Reports generated-token progress that has not necessarily produced public output yet.
    GenerationProgress {
        request_id: RequestId,
        generated_token_count: u16,
        /// Caller- or config-supplied ceiling, or `None` when the request has no explicit cap.
        #[serde(default)]
        maximum_output_tokens: Option<u16>,
        elapsed_millis: u64,
        /// Present when generation advanced without public model output.
        mlx_memory_snapshot: Option<WorkerMlxMemorySnapshot>,
        /// Sparse-expert ownership captured with the same decode observation.
        expert_residency: Option<WorkerExpertResidencySnapshot>,
    },
    /// Reports the measured first decode forward independently from preparation and output.
    FirstDecodeCompleted {
        request_id: RequestId,
        elapsed_millis: u64,
    },
    /// Reports model-row work avoided through exact reusable prompt state.
    PromptWorkReuse {
        request_id: RequestId,
        prompt_work_reuse: WorkerPromptWorkReuse,
    },
    /// Reports normal completion, including cancellation.
    Completed {
        request_id: RequestId,
        prompt_token_count: u32,
        generated_token_count: u16,
        reasoning_token_count: u16,
        astro_ssd_prompt_cache_restored_token_count: u32,
        astro_ssd_prompt_cache_diagnostics: Option<WorkerAstroSsdPromptCacheRequestDiagnostics>,
        reason: ChatGenerationCompletionReason,
    },
    /// Reports a request-scoped failure that leaves the process responsive.
    Failed {
        request_id: RequestId,
        reason: ChatGenerationFailureReason,
    },
    /// Reports that a model swap completed successfully and the new model is loaded.
    /// Emitted after processing a SwapModel command, replacing the initial Ready event.
    ModelSwapped {
        model_id: String,
        capabilities: WorkerModelCapabilities,
        /// Expert-memory mode selected before the model became ready.
        expert_memory_mode: Option<ExpertMemoryMode>,
        /// Safe idle lower bound for the newly loaded model.
        minimum_mlx_memory_ceiling_bytes: u64,
    },
    /// Reports that a model swap failed while the worker process remained responsive.
    ModelSwapFailed {
        /// Whether the previously loaded model remains available after the failure.
        loaded_model_remains_ready: bool,
        /// Actionable model-load failure reason safe to return to the local API caller.
        model_load_failure_reason: String,
    },
    /// Reports cumulative persistent astro SSD prompt cache observability counters and disk footprint
    /// for `GET /v1/ssd-prompt-cache/stats`.
    AstroSsdPromptCacheStats {
        astro_ssd_prompt_cache_hits: u64,
        astro_ssd_prompt_cache_misses: u64,
        astro_ssd_prompt_cache_tokens_saved: u64,
        astro_ssd_prompt_cache_partial_tail_hits: u64,
        astro_ssd_prompt_cache_block_token_count: u64,
        astro_ssd_prompt_cache_sequence_state_block_count: u64,
        astro_ssd_prompt_cache_boundary_state_snapshot_count: u64,
        astro_ssd_prompt_cache_visual_embedding_count: u64,
        astro_ssd_prompt_cache_total_size_bytes: u64,
        astro_ssd_prompt_cache_visual_embedding_total_size_bytes: u64,
        astro_ssd_prompt_cache_maximum_size_bytes: u64,
        astro_ssd_prompt_cache_visual_embedding_hits: u64,
        astro_ssd_prompt_cache_visual_embedding_misses: u64,
        astro_ssd_prompt_cache_visual_embedding_rows_loaded: u64,
    },
    /// Confirms a persistent astro SSD prompt cache deletion completed.
    ///
    /// Emitted by the worker after processing `ClearAstroSsdPromptCache`. The daemon
    /// waits for this event before responding to the HTTP caller with the
    /// deletion outcome.
    AstroSsdPromptCacheCleared {
        /// The model identity scoped by the request. `None` means global clear.
        model_id: Option<String>,
        /// Number of astro SSD prompt cache block directories removed.
        blocks_removed: u64,
        /// Total bytes removed across all astro SSD prompt cache file types.
        bytes_freed: u64,
    },
    /// Streams one progress line from a running Qwen4 N-gram job, optionally
    /// accompanied by a live process-wide MLX allocator snapshot.
    NgramDatabaseProgress {
        request_id: RequestId,
        message: String,
        #[serde(default)]
        mlx_memory_snapshot: Option<WorkerMlxMemorySnapshot>,
    },
    /// Delivers the finished outcome of a Qwen4 N-gram worker job.
    NgramDatabaseCompleted {
        request_id: RequestId,
        outcome: Box<ngram_database_contract::NgramWorkerOutcome>,
        elapsed_millis: u64,
    },
    /// Reports a request-scoped Qwen4 N-gram worker failure.
    NgramDatabaseFailed {
        request_id: RequestId,
        reason: String,
    },
}
