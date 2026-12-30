//! Payload-safe summaries for logging worker events without generated text,
//! image bytes or audio.

use crate::exhaustive_table::exhaustive_table;
use crate::{RequestId, WorkerEvent};

impl WorkerEvent {
    /// Returns a bounded diagnostic summary without exposing model-generated payloads.
    ///
    /// The summary is the event's name followed by its request id, or by the
    /// model-scoped counters it carries; never by generated payload.
    #[must_use]
    pub fn diagnostic_summary(&self) -> String {
        let event_name = self.diagnostic_event_name();
        if let Some(request_id) = self.diagnostic_request_id() {
            return format!("{event_name} request_id={}", request_id.value());
        }
        match self {
            Self::ExpertStreamingStats { stats } => expert_streaming_summary(
                event_name,
                stats.model_id.as_deref(),
                stats.retained_route_assignment_count,
            ),
            Self::AstroSsdPromptCacheCleared { model_id, .. } => {
                format!("{event_name} model_id={model_id:?}")
            }
            _ => event_name.to_owned(),
        }
    }

    /// The event's snake-case name. Exhaustive on purpose: a new variant
    /// must be named here rather than fall into another event's label.
    fn diagnostic_event_name(&self) -> &'static str {
        exhaustive_table!(self, {
            Self::RuntimeFeatureConfigurationApplied => "runtime_feature_configuration_applied",
            Self::Idle => "idle",
            Self::MlxMemorySample => "mlx_memory_sample",
            Self::MlxMemoryLimitChanged => "mlx_memory_limit_changed",
            Self::MlxMemoryLimitRejected => "mlx_memory_limit_rejected",
            Self::ExpertMemoryModeChanged => "expert_memory_mode_changed",
            Self::NeuralEnginePrefillChanged => "neural_engine_prefill_changed",
            Self::NeuralEngineVisionChanged => "neural_engine_vision_changed",
            Self::DraftModelChanged => "draft_model_changed",
            Self::CustomMetalKernelsChanged => "custom_metal_kernels_changed",
            Self::PromptProcessingChunkChanged => "prompt_processing_chunk_changed",
            Self::ParallelSlotsChanged => "parallel_slots_changed",
            Self::DraftingReport => "drafting_report",
            Self::NeuralEngineChunkFinished => "neural_engine_chunk_finished",
            Self::ModelLoadInFlight => "model_load_in_flight",
            Self::GenerationFinalized => "generation_finalized",
            Self::ExpertStreamingStats => "expert_streaming_stats",
            Self::AstroSsdPromptCacheStats => "astro_ssd_prompt_cache_stats",
            Self::ImageGenerationProgress => "image_generation_progress",
            Self::ImageGenerationCompleted => "image_generation_completed",
            Self::ImageGenerationFailed => "image_generation_failed",
            Self::ImageGenerationFinalized => "image_generation_finalized",
            Self::EmbeddingsCompleted => "embeddings_completed",
            Self::EmbeddingsFailed => "embeddings_failed",
            Self::EmbeddingsFinalized => "embeddings_finalized",
            Self::DecisionsCompleted => "decisions_completed",
            Self::DecisionsFailed => "decisions_failed",
            Self::DecisionTrainingProgress => "decision_training_progress",
            Self::DecisionModelTrained => "decision_model_trained",
            Self::DecisionsFinalized => "decisions_finalized",
            Self::SpeechSegmentSpoken => "speech_segment_spoken",
            Self::SpeechCompleted => "speech_completed",
            Self::SpeechFailed => "speech_failed",
            Self::SpeechFinalized => "speech_finalized",
            Self::TranscriptionCompleted => "transcription_completed",
            Self::TranscriptionFailed => "transcription_failed",
            Self::TranscriptionFinalized => "transcription_finalized",
            Self::Ready => "ready",
            Self::Output => "output",
            Self::PromptPreparationProgress => "prompt_preparation_progress",
            Self::PrefillProgress => "prefill_progress",
            Self::GenerationPreparationStarted => "generation_preparation_started",
            Self::GenerationProgress => "generation_progress",
            Self::FirstDecodeCompleted => "first_decode_completed",
            Self::PromptWorkReuse => "prompt_work_reuse",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::ModelSwapped => "model_swapped",
            Self::ModelSwapFailed => "model_swap_failed",
            Self::AstroSsdPromptCacheCleared => "astro_ssd_prompt_cache_cleared",
            Self::NgramDatabaseProgress => "ngram_database_progress",
            Self::NgramDatabaseCompleted => "ngram_database_completed",
            Self::NgramDatabaseFailed => "ngram_database_failed",
        })
    }

    /// The request a request-scoped event belongs to. Exhaustive for the
    /// same reason as the name: a new request event must decide here.
    fn diagnostic_request_id(&self) -> Option<RequestId> {
        match self {
            Self::GenerationFinalized { request_id, .. }
            | Self::ImageGenerationProgress { request_id, .. }
            | Self::ImageGenerationCompleted { request_id, .. }
            | Self::ImageGenerationFailed { request_id, .. }
            | Self::ImageGenerationFinalized { request_id, .. }
            | Self::EmbeddingsCompleted { request_id, .. }
            | Self::EmbeddingsFailed { request_id, .. }
            | Self::EmbeddingsFinalized { request_id, .. }
            | Self::DecisionsCompleted { request_id, .. }
            | Self::DecisionsFailed { request_id, .. }
            | Self::DecisionTrainingProgress { request_id, .. }
            | Self::DecisionModelTrained { request_id, .. }
            | Self::DecisionsFinalized { request_id, .. }
            | Self::SpeechSegmentSpoken { request_id, .. }
            | Self::SpeechCompleted { request_id, .. }
            | Self::SpeechFailed { request_id, .. }
            | Self::SpeechFinalized { request_id, .. }
            | Self::TranscriptionCompleted { request_id, .. }
            | Self::TranscriptionFailed { request_id, .. }
            | Self::TranscriptionFinalized { request_id, .. }
            | Self::Output { request_id, .. }
            | Self::PromptPreparationProgress { request_id, .. }
            | Self::PrefillProgress { request_id, .. }
            | Self::GenerationPreparationStarted { request_id, .. }
            | Self::GenerationProgress { request_id, .. }
            | Self::FirstDecodeCompleted { request_id, .. }
            | Self::PromptWorkReuse { request_id, .. }
            | Self::DraftingReport { request_id, .. }
            | Self::Completed { request_id, .. }
            | Self::Failed { request_id, .. }
            | Self::NgramDatabaseProgress { request_id, .. }
            | Self::NgramDatabaseCompleted { request_id, .. }
            | Self::NgramDatabaseFailed { request_id, .. } => Some(*request_id),
            Self::RuntimeFeatureConfigurationApplied { .. }
            | Self::Idle { .. }
            | Self::MlxMemorySample { .. }
            | Self::MlxMemoryLimitChanged { .. }
            | Self::MlxMemoryLimitRejected { .. }
            | Self::ExpertMemoryModeChanged { .. }
            | Self::NeuralEnginePrefillChanged { .. }
            | Self::NeuralEngineVisionChanged { .. }
            | Self::DraftModelChanged { .. }
            | Self::CustomMetalKernelsChanged { .. }
            | Self::PromptProcessingChunkChanged { .. }
            | Self::ParallelSlotsChanged { .. }
            | Self::NeuralEngineChunkFinished { .. }
            | Self::ModelLoadInFlight { .. }
            | Self::ExpertStreamingStats { .. }
            | Self::AstroSsdPromptCacheStats { .. }
            | Self::Ready { .. }
            | Self::ModelSwapped { .. }
            | Self::ModelSwapFailed { .. }
            | Self::AstroSsdPromptCacheCleared { .. } => None,
        }
    }
}

/// The streaming-stats line names its model, or `<none>` before one is
/// loaded, and the assignments served from retained memory so far.
fn expert_streaming_summary(
    event_name: &str,
    model_id: Option<&str>,
    retained_route_assignment_count: u64,
) -> String {
    format!(
        "{event_name} model_id={} retained_assignments={retained_route_assignment_count}",
        model_id.unwrap_or("<none>")
    )
}

#[cfg(test)]
#[path = "worker_event_diagnostics_tests.rs"]
mod worker_event_diagnostics_tests;
