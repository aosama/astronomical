//! Preparing visual embeddings for a Qwen 3.5 / Qwen 4 request at its start
//! and advancing multi-image Apple Neural Engine vision <-> GPU prompt-prefill
//! frontiers (issue #3689).

use engine_core::inference_engine::LoadProgressReporter;
use mlx_bridge::MlxArray;
use text_generation::TextInferenceRequest;
use text_generation::engine_errors::{fatal_engine_error, invalid_request_error};
use text_generation::generation_loop::execution_core::TextExecutionCoreOwner;
use text_generation::model::TextServingModel;

use crate::qwen3_5_core::model::Qwen3_5VisionTowerOwner;
use crate::qwen3_5_core::vision::{
    PipelinedVisualPlacement, PipelinedVisualPrefillState, PreparedSessionVisualEmbeddings,
    VisualEmbeddingEngineContext, VisualEmbeddingResolutionInputs,
    plan_qwen3_5_visual_embedding_suffix, prepare_pipelined_or_resolved_visual_embeddings,
};
use crate::qwen3_5_core::{InferenceEngineError, PerformanceAttribution};

/// Where in the prompt a session's visual embeddings go.
pub struct SessionVisualEmbeddingPlacement<'a> {
    pub prompt_token_ids: &'a [u32],
    pub prefill_cursor: usize,
    pub ordered_image_visual_embedding_row_counts: &'a [usize],
    pub image_pad_token_id: u32,
}

/// Prepares the session's visual embeddings: precomputed caller rows, upfront
/// single-image/GPU encoding, or background ANE vision <-> GPU prompt-prefill
/// pipelining when multiple visual spans can overlap (#3689).
pub fn prepare_session_visual_embeddings_with_progress<Engine>(
    engine: &mut Engine,
    inference_request: &TextInferenceRequest,
    precomputed_visual_embeddings: Option<MlxArray>,
    has_processed_visual_images: bool,
    placement: SessionVisualEmbeddingPlacement<'_>,
    performance_attribution: &mut PerformanceAttribution,
    progress_reporter: &LoadProgressReporter,
) -> Result<PreparedSessionVisualEmbeddings, InferenceEngineError>
where
    Engine: TextExecutionCoreOwner<Model: Qwen3_5VisionTowerOwner>,
{
    if let Some(precomputed_visual_embeddings) = precomputed_visual_embeddings {
        return Ok(PreparedSessionVisualEmbeddings {
            initial_visual_embeddings: Some(precomputed_visual_embeddings),
            pipelined_visual_prefill: None,
        });
    }
    if !has_processed_visual_images {
        return Ok(PreparedSessionVisualEmbeddings {
            initial_visual_embeddings: None,
            pipelined_visual_prefill: None,
        });
    }
    let visual_embedding_suffix_plan = plan_qwen3_5_visual_embedding_suffix(
        placement.prompt_token_ids,
        placement.prefill_cursor,
        placement.ordered_image_visual_embedding_row_counts,
        placement.image_pad_token_id,
    )
    .map_err(|visual_embedding_suffix_plan_error| {
        invalid_request_error(format!(
            "visual embedding suffix planning failed: {visual_embedding_suffix_plan_error}"
        ))
    })?;
    let execution_core = engine.execution_core_mut();
    let visual_embedding_context = build_visual_embedding_context(
        execution_core.model.as_ref(),
        execution_core
            .persistent_visual_embedding_model_contract
            .as_ref(),
        execution_core.astro_ssd_prompt_cache.as_deref(),
    )?;
    let prepared = prepare_pipelined_or_resolved_visual_embeddings(
        visual_embedding_context,
        &mut execution_core.astro_ssd_prompt_cache_counters,
        VisualEmbeddingResolutionInputs {
            request_id: inference_request.request_id(),
            processed_visual_images: inference_request.processed_visual_images(),
            visual_embedding_suffix_plan: &visual_embedding_suffix_plan,
            placement: Some(PipelinedVisualPlacement {
                prompt_token_ids: placement.prompt_token_ids,
                prefill_cursor: placement.prefill_cursor,
                image_pad_token_id: placement.image_pad_token_id,
            }),
        },
        performance_attribution,
        progress_reporter,
    )?;
    if prepared.pipelined_visual_prefill.is_none()
        && let Some(model) = execution_core.model.as_mut()
    {
        model.release_vision_tower_after_image_request();
        if let Some(neural_engine_vision_status) = model
            .vision_model()
            .and_then(|vision_encoder| vision_encoder.neural_engine_vision_status())
        {
            let _ = progress_reporter.report_neural_engine_vision(neural_engine_vision_status);
        }
    }
    Ok(prepared)
}

/// Joins the active request's in-flight background ANE vision encode at a span
/// frontier, publishes it to `astro_ssd_prompt_cache`, dispatches the next
/// missing image if any remain, and returns the next span's visual embeddings.
pub fn advance_session_pipelined_visual_embeddings<Engine>(
    engine: &mut Engine,
    pipeline: &mut PipelinedVisualPrefillState,
    performance_attribution: &mut PerformanceAttribution,
) -> Result<(Option<MlxArray>, bool), InferenceEngineError>
where
    Engine: TextExecutionCoreOwner<Model: Qwen3_5VisionTowerOwner>,
{
    let execution_core = engine.execution_core_mut();
    let visual_embedding_context = build_visual_embedding_context(
        execution_core.model.as_ref(),
        execution_core
            .persistent_visual_embedding_model_contract
            .as_ref(),
        execution_core.astro_ssd_prompt_cache.as_deref(),
    )?;
    pipeline.advance_to_next_frontier(&visual_embedding_context, performance_attribution)
}

fn build_visual_embedding_context<'context, Model>(
    model: Option<&'context Model>,
    persistent_visual_embedding_model_contract: Option<
        &'context engine_core::astro_ssd_prompt_cache::PersistentVisualEmbeddingModelContract,
    >,
    astro_ssd_prompt_cache: Option<
        &'context engine_core::astro_ssd_prompt_cache::AstroSsdPromptCacheDiskStore,
    >,
) -> Result<VisualEmbeddingEngineContext<'context>, InferenceEngineError>
where
    Model: Qwen3_5VisionTowerOwner + TextServingModel,
{
    let visual_embedding_model =
        model.ok_or_else(|| fatal_engine_error("Qwen3.5 engine lost its loaded model"))?;
    let visual_embedding_model_contract =
        persistent_visual_embedding_model_contract.ok_or_else(|| {
            fatal_engine_error("Qwen3.5 persistent visual embedding model contract is not loaded")
        })?;
    Ok(VisualEmbeddingEngineContext {
        runtime: visual_embedding_model.runtime(),
        vision_model: visual_embedding_model.vision_model(),
        compiled_elementwise_graphs: visual_embedding_model.compiled_elementwise_graphs(),
        visual_embedding_model_contract,
        astro_ssd_prompt_cache,
    })
}
