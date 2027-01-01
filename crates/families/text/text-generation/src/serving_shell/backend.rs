//! Family-neutral serving backend contract for 1-lane hybrid text families
//! (`qwen35-dense`, `prism-ternary`, and `qwen35-moe`).
//!
//! Keeps shared `TextExecutionCore` orchestration once in `text-generation`
//! while each family crate supplies its own explicit [`FamilyExecutionPolicy`],
//! artifact validation, vision encoding, shortlist hook, and optional
//! `astro_expert_cache` residency/ceiling governance without violating
//! `support-crate-dependency-ceiling`.

use std::path::Path;
use std::sync::Arc;

use engine_core::astro_ssd_prompt_cache::{
    AstroSsdPromptCacheCounters, AstroSsdPromptCacheDiskStore,
    PersistentVisualEmbeddingModelContract,
};
use engine_core::inference_engine::{InferenceEngineError, LoadProgressReporter};
use engine_core::speculative_decoding::dflash_drafter::StaticShortlistLookup;
use engine_core::{AstroDecoderStateCacheLayout, ExpertResidencyTelemetry};
use ipc_protocol::{
    ExpertLayerSeatingCounts, ExpertMemoryMode, PromptProcessingChunkReport, RequestId,
};
use memory_policy::placement::EnginePlacement;
use mlx_bridge::{MlxArray, MlxCompiledElementwiseGraphs};
use model_primitives::PerformanceAttribution;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};

use crate::decoder_state::RequestDecoderStateStack;
use crate::engine_errors::{fatal_runtime_error, invalid_request_error};
use crate::execution_error::TextExecutionError;
use crate::family_execution_policy::FamilyExecutionPolicy;
use crate::generation_loop::serving_artifact::TextServingArtifact;
use crate::layers::hybrid_model::HybridLayerForwardModel;
use crate::request::ProcessedImage;
use crate::speculative::draft_round_target::DraftRoundModel;

/// Per-engine settings passed across the MLX owner-thread boundary.
pub struct HybridEngineSettings<B> {
    pub backend: B,
    pub prompt_chunk_report: Option<PromptProcessingChunkReport>,
}

impl<B: Default> Default for HybridEngineSettings<B> {
    fn default() -> Self {
        Self {
            backend: B::default(),
            prompt_chunk_report: None,
        }
    }
}

/// Family-specific model, vision, shortlist, and memory-governance hooks
/// driving [`super::engine::HybridTextInferenceExecution`].
pub trait HybridServingBackend: Default + Send + 'static {
    type Artifact: TextServingArtifact + Send + 'static;
    type Model: HybridLayerForwardModel + DraftRoundModel + 'static;

    const FAMILY_LABEL: &'static str;
    const VISUAL_BLOCK_CAUSAL_DOMAIN: &'static [u8];

    /// Resolves the explicit [`FamilyExecutionPolicy`] for `artifact`.
    fn execution_policy(artifact: &Self::Artifact) -> FamilyExecutionPolicy;

    /// Returns captured `tokenizer.json` bytes when the artifact ships one.
    fn tokenizer_json_bytes(artifact: &Self::Artifact) -> Option<&[u8]>;

    /// Resolves pre-load [`EnginePlacement`] before the MLX owner thread starts.
    fn startup_engine_placement(
        art: &Self::Artifact,
        dir: &Path,
        limit_bytes: usize,
        pol: FamilyExecutionPolicy,
    ) -> Result<EnginePlacement, InferenceEngineError> {
        let _ = (art, dir, limit_bytes, pol);
        Ok(EnginePlacement::CompleteResidencyFits)
    }

    /// Loads and binds the family's model on the MLX owner thread.
    #[allow(clippy::too_many_arguments)]
    fn load_model(
        &self,
        rt: MlxRuntime,
        art: &mut Self::Artifact,
        dir: &Path,
        limit_bytes: usize,
        kv_growth: usize,
        pol: FamilyExecutionPolicy,
        attr: &mut PerformanceAttribution,
    ) -> Result<Self::Model, InferenceEngineError>;

    /// Builds and installs the family's optional two-tier `DraftVocabulary`
    /// shortlist after a paired DFlash drafter is loaded.
    fn install_draft_shortlist_vocabulary(
        m: &mut Self::Model,
        tok_bytes: Option<&[u8]>,
        limit_bytes: usize,
        reg_order: bool,
    ) -> Result<(), TextExecutionError> {
        let _ = (m, tok_bytes, limit_bytes, reg_order);
        Ok(())
    }

    /// Returns the loaded `StaticShortlistLookup` when two-tier shortlist
    /// scoring is active on `model`.
    fn static_shortlist_lookup(model: &Self::Model) -> Option<Arc<StaticShortlistLookup>> {
        let _ = model;
        None
    }

    fn astro_decoder_state_cache_layout(model: &Self::Model) -> &AstroDecoderStateCacheLayout;

    fn empty_decoder_state(
        model: &Self::Model,
        kv_growth_tokens: i32,
    ) -> Result<RequestDecoderStateStack, TextExecutionError>;

    /// Encodes uncached suffix images (and restores cached image embeddings
    /// from `astro_ssd_prompt_cache` when open) for a multimodal request.
    #[allow(clippy::too_many_arguments)]
    fn encode_visual_images(
        m: &Self::Model,
        cache: Option<&AstroSsdPromptCacheDiskStore>,
        counters: &mut AstroSsdPromptCacheCounters,
        contract: &PersistentVisualEmbeddingModelContract,
        graphs: &MlxCompiledElementwiseGraphs,
        req_id: RequestId,
        images: &[ProcessedImage],
        tokens: &[u32],
        restored: usize,
        pad_id: u32,
        attr: &mut PerformanceAttribution,
        prog: &LoadProgressReporter,
    ) -> Result<Option<MlxArray>, InferenceEngineError>;

    /// Replaces `<|image_pad|>` positions in `text_embeddings` with rows from
    /// `visual_embeddings`, returning `(spliced_embeddings, consumed_rows)`.
    fn inject_visual_embeddings(
        rt: &MlxRuntime,
        text_emb: &MlxArray,
        tokens: &[u32],
        vis_emb: &MlxArray,
        start_row: usize,
        pad_id: u32,
    ) -> Result<(MlxArray, usize), TextExecutionError>;

    fn vision_tower_resident_payload_bytes(model: &Self::Model) -> u64;

    fn release_vision_tower_after_image_request(model: &mut Self::Model);

    fn expert_count(model: &Self::Model) -> u32 {
        let _ = model;
        0
    }

    fn expert_memory_mode(model: &Self::Model) -> ExpertMemoryMode {
        let _ = model;
        ExpertMemoryMode::Resident
    }

    fn engine_placement(model: &Self::Model, active_memory_limit_bytes: u64) -> EnginePlacement {
        let _ = (model, active_memory_limit_bytes);
        EnginePlacement::CompleteResidencyFits
    }

    fn held_model_core_payload_bytes(model: &Self::Model, artifact_payload_bytes: u64) -> u64 {
        let _ = model;
        artifact_payload_bytes
    }

    fn held_expert_payload_bytes(model: &Self::Model) -> u64 {
        let _ = model;
        0
    }

    fn minimum_mlx_memory_ceiling_bytes(model: &Self::Model, artifact_payload_bytes: u64) -> u64 {
        let _ = model;
        artifact_payload_bytes.max(1)
    }

    fn expert_residency_telemetry(model: &Self::Model) -> ExpertResidencyTelemetry {
        let _ = model;
        ExpertResidencyTelemetry {
            total_layer_count: 0,
            resident_expert_count: 0,
            resident_expert_payload_bytes: 0,
            complete_expert_payload_byte_count: 0,
            expert_capacity: 0,
            layer_seating: ExpertLayerSeatingCounts::default(),
            dense_layers: None,
        }
    }

    fn resize_mlx_memory_ceiling(
        model: &mut Self::Model,
        requested_ceiling_bytes: u64,
        artifact_payload_bytes: u64,
    ) -> Result<(u64, MlxMemoryLimits), InferenceEngineError> {
        let floor_bytes = Self::minimum_mlx_memory_ceiling_bytes(model, artifact_payload_bytes);
        if requested_ceiling_bytes < floor_bytes {
            return Err(invalid_request_error(format!(
                "{} requires at least {floor_bytes} bytes of MLX active memory (requested {requested_ceiling_bytes} bytes)",
                Self::FAMILY_LABEL
            )));
        }
        let requested_limit =
            usize::try_from(requested_ceiling_bytes).map_err(fatal_runtime_error)?;
        let current_buffer_cache = HybridLayerForwardModel::runtime(model)
            .memory_limits()
            .mlx_buffer_cache_limit_bytes();
        let next_limits =
            MlxMemoryLimits::new(requested_limit, current_buffer_cache.min(requested_limit))
                .map_err(fatal_runtime_error)?;
        HybridLayerForwardModel::runtime_mut(model)
            .update_memory_limits(next_limits)
            .map_err(fatal_runtime_error)?;
        Ok((floor_bytes, next_limits))
    }

    fn begin_decode_forward_of_rows(model: &Self::Model, row_count: usize) {
        let _ = (model, row_count);
    }

    fn end_decode_forward(model: &Self::Model) {
        let _ = model;
    }

    fn reclaim_before_prompt_cache_retry(model: &Self::Model, deficit_bytes: usize) {
        let _ = (model, deficit_bytes);
    }
}
