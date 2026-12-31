//! Visual-embedding resolution for the Qwen3.5 engine.
//!
//! The function owns the `astro_ssd_prompt_cache` hit/miss policy and the vision-forward path;
//! the engine supplies its loaded state through `VisualEmbeddingEngineContext`.
//! The `astro_ssd_prompt_cache` store and counters stay in this module (issue #1132).

use super::ProcessedImage;
use super::vision_encoder::Qwen3_5VisionEncoder;
use super::visual_embeddings::Qwen3_5VisualEmbeddingRequiredImage;
use super::visual_embeddings::Qwen3_5VisualEmbeddingSuffixPlan;
use crate::{
    InferenceEngineError, PerformanceAttribution, PerformanceOperation,
    PersistentVisualEmbeddingKey,
};
use engine_core::astro_ssd_prompt_cache::{
    AstroSsdPromptCacheCounters, AstroSsdPromptCacheDiskStore,
    PersistentVisualEmbeddingModelContract,
};
use engine_core::inference_engine::LoadProgressReporter;
use ipc_protocol::{PromptPreparationStage, RequestId};
use mlx_bridge::{MlxArray, MlxCompiledElementwiseGraphs, MlxDtype};
use runtime_integration::MlxRuntime;

/// The loaded-model facts one engine contributes to visual-embedding resolution.
pub struct VisualEmbeddingEngineContext<'context> {
    pub runtime: &'context MlxRuntime,
    /// Present only when the artifact carries a vision tower (MLX GPU or Apple
    /// Neural Engine sidecar); required once a suffix plan demands image rows
    /// not held in the `astro_ssd_prompt_cache`.
    pub vision_model: Option<&'context dyn Qwen3_5VisionEncoder>,
    pub compiled_elementwise_graphs: &'context MlxCompiledElementwiseGraphs,
    pub visual_embedding_model_contract: &'context PersistentVisualEmbeddingModelContract,
    pub astro_ssd_prompt_cache: Option<&'context AstroSsdPromptCacheDiskStore>,
}

/// Resolves the visual-embedding suffix tensor for the images one request plans.
///
/// Full-image embeddings restored from the `astro_ssd_prompt_cache` are sliced per required image; missing images
/// run the vision forward once and publish their embeddings back to the
/// persistent store. Returns the suffix rows concatenated in plan order, or
/// `None` when the plan needs no visual rows.
#[allow(clippy::too_many_arguments)]
pub fn resolve_visual_embeddings_for_processed_images(
    visual_embedding_context: VisualEmbeddingEngineContext<'_>,
    astro_ssd_prompt_cache_counters: &mut AstroSsdPromptCacheCounters,
    request_id: RequestId,
    processed_visual_images: &[ProcessedImage],
    visual_embedding_suffix_plan: &Qwen3_5VisualEmbeddingSuffixPlan,
    performance_attribution: &mut PerformanceAttribution,
) -> Result<Option<MlxArray>, InferenceEngineError> {
    resolve_visual_embeddings_for_processed_images_with_progress(
        visual_embedding_context,
        astro_ssd_prompt_cache_counters,
        request_id,
        processed_visual_images,
        visual_embedding_suffix_plan,
        performance_attribution,
        &LoadProgressReporter::default(),
    )
}

/// Collected cache-hit arrays and uncached misses for a request's required
/// images, shared by upfront and pipelined visual embedding resolution.
pub(super) struct CollectedVisualEmbeddingCacheState {
    pub(super) visual_embedding_hidden_size: usize,
    pub(super) visual_embeddings_by_required_image: Vec<Option<MlxArray>>,
    pub(super) missing_required_image_indexes: Vec<usize>,
    pub(super) missing_processed_visual_images: Vec<ProcessedImage>,
    pub(super) hit_row_counts: Vec<usize>,
    pub(super) miss_count: u64,
}

/// Resolves every required image against `astro_ssd_prompt_cache` and verifies
/// missing row counts do not overflow.
pub(super) fn collect_visual_embedding_cache_state(
    visual_embedding_context: &VisualEmbeddingEngineContext<'_>,
    required_images: &[Qwen3_5VisualEmbeddingRequiredImage],
    processed_visual_images: &[ProcessedImage],
    request_id: RequestId,
) -> Result<CollectedVisualEmbeddingCacheState, InferenceEngineError> {
    let visual_embedding_hidden_size = visual_embedding_context
        .visual_embedding_model_contract
        .visual_embedding_hidden_size();
    let mut visual_embeddings_by_required_image = Vec::with_capacity(required_images.len());
    visual_embeddings_by_required_image.resize_with(required_images.len(), || None);
    let mut missing_required_image_indexes = Vec::new();
    let mut missing_processed_visual_images = Vec::new();
    let mut hit_row_counts = Vec::new();
    let mut miss_count = 0_u64;

    collect_astro_ssd_prompt_cache_visual_embeddings(
        visual_embedding_context,
        required_images,
        processed_visual_images,
        request_id,
        visual_embedding_hidden_size,
        &mut visual_embeddings_by_required_image,
        &mut missing_required_image_indexes,
        &mut missing_processed_visual_images,
        &mut hit_row_counts,
        &mut miss_count,
    )?;
    if !missing_required_image_indexes.is_empty() {
        let _total_missing_rows = fold_missing_visual_embedding_row_count(
            required_images,
            &missing_required_image_indexes,
        )?;
    }
    Ok(CollectedVisualEmbeddingCacheState {
        visual_embedding_hidden_size,
        visual_embeddings_by_required_image,
        missing_required_image_indexes,
        missing_processed_visual_images,
        hit_row_counts,
        miss_count,
    })
}

/// Completes upfront (non-pipelined) visual embedding resolution from
/// `collected`: encodes any misses sequentially, slices/concatenates all
/// required images, records cache counters, and clears `mlx_buffer_cache`.
#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_collected_visual_embeddings_upfront(
    visual_embedding_context: &VisualEmbeddingEngineContext<'_>,
    astro_ssd_prompt_cache_counters: &mut AstroSsdPromptCacheCounters,
    request_id: RequestId,
    processed_visual_images: &[ProcessedImage],
    required_images: &[Qwen3_5VisualEmbeddingRequiredImage],
    mut collected: CollectedVisualEmbeddingCacheState,
    performance_attribution: &mut PerformanceAttribution,
    progress_reporter: &LoadProgressReporter,
) -> Result<Option<MlxArray>, InferenceEngineError> {
    if !collected.missing_processed_visual_images.is_empty() {
        encode_and_publish_missing_visual_images(
            visual_embedding_context,
            processed_visual_images,
            required_images,
            &collected.missing_required_image_indexes,
            &collected.missing_processed_visual_images,
            collected.visual_embedding_hidden_size,
            request_id,
            performance_attribution,
            progress_reporter,
            &mut collected.visual_embeddings_by_required_image,
        )?;
    }
    let suffix_visual_embedding_arrays = assemble_suffix_visual_embeddings(
        visual_embedding_context.runtime,
        required_images,
        0..required_images.len(),
        &mut collected.visual_embeddings_by_required_image,
        collected.visual_embedding_hidden_size,
    )?;
    record_astro_ssd_prompt_cache_visual_counters(
        astro_ssd_prompt_cache_counters,
        &collected.hit_row_counts,
        collected.miss_count,
    );
    concatenate_and_reclaim_visual_embeddings(
        visual_embedding_context.runtime,
        suffix_visual_embedding_arrays,
    )
}

/// Same as [`resolve_visual_embeddings_for_processed_images`], emitting real
/// per-image `EncodingImages` progress when uncached images run through the
/// vision tower and saving each image's visual embedding immediately so peak
/// vision activation memory stays bounded to one image at a time.
#[allow(clippy::too_many_arguments)]
pub fn resolve_visual_embeddings_for_processed_images_with_progress(
    visual_embedding_context: VisualEmbeddingEngineContext<'_>,
    astro_ssd_prompt_cache_counters: &mut AstroSsdPromptCacheCounters,
    request_id: RequestId,
    processed_visual_images: &[ProcessedImage],
    visual_embedding_suffix_plan: &Qwen3_5VisualEmbeddingSuffixPlan,
    performance_attribution: &mut PerformanceAttribution,
    progress_reporter: &LoadProgressReporter,
) -> Result<Option<MlxArray>, InferenceEngineError> {
    let prepared =
        super::pipelined_visual_embeddings::prepare_pipelined_or_resolved_visual_embeddings(
            visual_embedding_context,
            astro_ssd_prompt_cache_counters,
            super::pipelined_visual_embeddings::VisualEmbeddingResolutionInputs {
                request_id,
                processed_visual_images,
                visual_embedding_suffix_plan,
                placement: None,
            },
            performance_attribution,
            progress_reporter,
        )?;
    Ok(prepared.initial_visual_embeddings)
}

/// Loads every required image's full-image embedding from the
/// `astro_ssd_prompt_cache`, recording hit rows and miss counts and collecting the images the
/// `astro_ssd_prompt_cache` could not serve.
#[allow(clippy::too_many_arguments)]
pub(super) fn collect_astro_ssd_prompt_cache_visual_embeddings(
    visual_embedding_context: &VisualEmbeddingEngineContext<'_>,
    required_images: &[Qwen3_5VisualEmbeddingRequiredImage],
    processed_visual_images: &[ProcessedImage],
    request_id: RequestId,
    visual_embedding_hidden_size: usize,
    visual_embeddings_by_required_image: &mut [Option<MlxArray>],
    missing_required_image_indexes: &mut Vec<usize>,
    missing_processed_visual_images: &mut Vec<ProcessedImage>,
    astro_ssd_prompt_cache_visual_embedding_hit_row_counts: &mut Vec<usize>,
    astro_ssd_prompt_cache_visual_embedding_miss_count: &mut u64,
) -> Result<(), InferenceEngineError> {
    // A projected embedding is ordinary inference work when the `astro_ssd_prompt_cache` is
    // disabled, not an `astro_ssd_prompt_cache` miss. Emit `astro_ssd_prompt_cache` diagnostics only for a
    // real lookup attempt.
    let astro_ssd_prompt_cache_visual_embedding_lookup_was_attempted =
        visual_embedding_context.astro_ssd_prompt_cache.is_some();
    for (required_image_index, required_image) in required_images.iter().enumerate() {
        let processed_visual_image = processed_visual_images
            .get(required_image.image_index())
            .ok_or_else(|| {
                visual_embedding_fatal_error("visual suffix plan refers to a missing image")
            })?;
        let loaded_visual_embeddings = load_astro_ssd_prompt_cache_visual_embedding_for_image(
            visual_embedding_context,
            processed_visual_image,
            required_image,
            request_id,
            visual_embedding_hidden_size,
        );
        if let Some(loaded_visual_embeddings) = loaded_visual_embeddings {
            astro_ssd_prompt_cache_visual_embedding_hit_row_counts
                .push(required_image.image_visual_embedding_row_count());
            visual_embeddings_by_required_image[required_image_index] =
                Some(loaded_visual_embeddings);
        } else {
            if astro_ssd_prompt_cache_visual_embedding_lookup_was_attempted {
                *astro_ssd_prompt_cache_visual_embedding_miss_count =
                    astro_ssd_prompt_cache_visual_embedding_miss_count.saturating_add(1);
                tracing::debug!(
                    request_id = request_id.value(),
                    image_ordinal = required_image.image_index(),
                    visual_embedding_row_count = required_image.image_visual_embedding_row_count(),
                    "persistent astro_ssd_prompt_cache visual embedding miss"
                );
            }
            missing_required_image_indexes.push(required_image_index);
            missing_processed_visual_images.push(processed_visual_image.clone());
        }
    }
    Ok(())
}

fn persistent_visual_embedding_key(
    visual_embedding_context: &VisualEmbeddingEngineContext<'_>,
    processed_visual_image: &ProcessedImage,
) -> PersistentVisualEmbeddingKey {
    PersistentVisualEmbeddingKey::for_image(
        processed_visual_image.encoded_image_sha256,
        visual_embedding_context
            .visual_embedding_model_contract
            .model_id(),
        visual_embedding_context
            .visual_embedding_model_contract
            .model_revision(),
    )
}

/// Loads one required image's embedding from the `astro_ssd_prompt_cache`. Misses, stale shapes, and load failures all resolve to `None` so the
/// caller recomputes through the vision forward.
fn load_astro_ssd_prompt_cache_visual_embedding_for_image(
    visual_embedding_context: &VisualEmbeddingEngineContext<'_>,
    processed_visual_image: &ProcessedImage,
    required_image: &Qwen3_5VisualEmbeddingRequiredImage,
    request_id: RequestId,
    visual_embedding_hidden_size: usize,
) -> Option<MlxArray> {
    let astro_ssd_prompt_cache = visual_embedding_context.astro_ssd_prompt_cache.as_ref()?;
    // Construct disk identity only after proving an `astro_ssd_prompt_cache` owner exists. The
    // path with the `astro_ssd_prompt_cache` disabled proceeds directly to projection without
    // model/revision key construction.
    let visual_embedding_key =
        persistent_visual_embedding_key(visual_embedding_context, processed_visual_image);
    match astro_ssd_prompt_cache.load_visual_embedding(
        visual_embedding_context.runtime,
        &visual_embedding_key,
        visual_embedding_context.visual_embedding_model_contract,
    ) {
        Ok(Some(loaded_visual_embeddings))
            if visual_embedding_array_has_expected_layout(
                &loaded_visual_embeddings,
                required_image.image_visual_embedding_row_count(),
                visual_embedding_hidden_size,
            ) =>
        {
            tracing::debug!(
                request_id = request_id.value(),
                image_ordinal = required_image.image_index(),
                visual_embedding_row_count = required_image.image_visual_embedding_row_count(),
                "persistent astro_ssd_prompt_cache visual embedding hit"
            );
            Some(loaded_visual_embeddings)
        }
        Ok(Some(_stale_visual_embeddings)) => {
            tracing::warn!(
                request_id = request_id.value(),
                image_ordinal = required_image.image_index(),
                expected_visual_embedding_row_count =
                    required_image.image_visual_embedding_row_count(),
                "persistent visual embedding shape mismatch; recomputing"
            );
            None
        }
        Ok(None) => None,
        Err(visual_embedding_load_error) => {
            tracing::warn!(
                request_id = request_id.value(),
                image_ordinal = required_image.image_index(),
                "persistent visual embedding load failed; recomputing: \
                 {visual_embedding_load_error}"
            );
            None
        }
    }
}

/// Runs the vision forward for one image the `astro_ssd_prompt_cache` could not
/// serve and synchronizes the evaluation under attribution.
pub(super) fn compute_missing_visual_embeddings(
    visual_embedding_context: &VisualEmbeddingEngineContext<'_>,
    missing_processed_visual_image: &ProcessedImage,
    performance_attribution: &mut PerformanceAttribution,
    progress_reporter: &LoadProgressReporter,
) -> Result<MlxArray, InferenceEngineError> {
    let vision_model = visual_embedding_context.vision_model.ok_or_else(|| {
        visual_embedding_fatal_error("Qwen3.5 image request lost the loaded vision model")
    })?;
    let runtime = visual_embedding_context.runtime;
    let computed_missing_visual_embeddings = performance_attribution
        .measure_operation(
            PerformanceOperation::VisionEmbeddingGraphConstruction,
            |_performance_attribution| {
                vision_model.encode_single_image(
                    runtime,
                    visual_embedding_context.compiled_elementwise_graphs,
                    missing_processed_visual_image,
                    Some(progress_reporter),
                )
            },
        )
        .map_err(visual_embedding_runtime_error)?;
    performance_attribution
        .measure_operation(
            PerformanceOperation::VisionEmbeddingEvaluationSynchronizationWait,
            |_performance_attribution| {
                runtime.evaluate_arrays(&[&computed_missing_visual_embeddings])
            },
        )
        .map_err(visual_embedding_runtime_error)?;
    Ok(computed_missing_visual_embeddings)
}

/// Pure: folds the missing images' visual row counts, rejecting overflow
/// instead of wrapping silently.
pub(super) fn fold_missing_visual_embedding_row_count(
    required_images: &[Qwen3_5VisualEmbeddingRequiredImage],
    missing_required_image_indexes: &[usize],
) -> Result<usize, InferenceEngineError> {
    missing_required_image_indexes
        .iter()
        .try_fold(
            0_usize,
            |total_missing_visual_embedding_row_count, required_image_index| {
                total_missing_visual_embedding_row_count.checked_add(
                    required_images[*required_image_index].image_visual_embedding_row_count(),
                )
            },
        )
        .ok_or_else(|| {
            visual_embedding_fatal_error("missing visual embedding row count overflowed")
        })
}

/// Encodes each uncached image through the vision tower one image at a time,
/// publishes it to `astro_ssd_prompt_cache` immediately, and emits live
/// `EncodingImages` progress ticks.
///
/// Vision blocks segment self-attention strictly per image, so encoding one
/// image at a time preserves exact numerical equivalence while reducing peak
/// vision activation memory by N× and letting status UIs report per-image ETA.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_and_publish_missing_visual_images(
    visual_embedding_context: &VisualEmbeddingEngineContext<'_>,
    processed_visual_images: &[ProcessedImage],
    required_images: &[Qwen3_5VisualEmbeddingRequiredImage],
    missing_required_image_indexes: &[usize],
    missing_processed_visual_images: &[ProcessedImage],
    visual_embedding_hidden_size: usize,
    request_id: RequestId,
    performance_attribution: &mut PerformanceAttribution,
    progress_reporter: &LoadProgressReporter,
    visual_embeddings_by_required_image: &mut [Option<MlxArray>],
) -> Result<(), InferenceEngineError> {
    let total_missing_images =
        u32::try_from(missing_processed_visual_images.len()).unwrap_or(u32::MAX);
    progress_reporter.report_prompt_preparation(
        PromptPreparationStage::EncodingImages,
        0,
        total_missing_images,
    );
    for (missing_ordinal, (required_image_index, missing_processed_image)) in
        missing_required_image_indexes
            .iter()
            .zip(missing_processed_visual_images.iter())
            .enumerate()
    {
        let required_image = &required_images[*required_image_index];
        let image_visual_embeddings = encode_validate_and_publish_single_image(
            visual_embedding_context,
            processed_visual_images,
            required_image,
            missing_processed_image,
            visual_embedding_hidden_size,
            request_id,
            performance_attribution,
            progress_reporter,
        )?;
        visual_embeddings_by_required_image[*required_image_index] = Some(image_visual_embeddings);
        let completed_images = u32::try_from(missing_ordinal.saturating_add(1)).unwrap_or(u32::MAX);
        progress_reporter.report_prompt_preparation(
            PromptPreparationStage::EncodingImages,
            completed_images,
            total_missing_images,
        );
    }
    Ok(())
}

/// Runs vision encoding for one uncached image, validates its layout, and
/// publishes it to `astro_ssd_prompt_cache` when configured.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_validate_and_publish_single_image(
    visual_embedding_context: &VisualEmbeddingEngineContext<'_>,
    processed_visual_images: &[ProcessedImage],
    required_image: &Qwen3_5VisualEmbeddingRequiredImage,
    missing_processed_image: &ProcessedImage,
    visual_embedding_hidden_size: usize,
    request_id: RequestId,
    performance_attribution: &mut PerformanceAttribution,
    progress_reporter: &LoadProgressReporter,
) -> Result<MlxArray, InferenceEngineError> {
    let image_visual_embeddings = compute_missing_visual_embeddings(
        visual_embedding_context,
        missing_processed_image,
        performance_attribution,
        progress_reporter,
    )?;
    validate_and_publish_single_missing_visual_embedding(
        visual_embedding_context,
        processed_visual_images,
        required_image,
        &image_visual_embeddings,
        visual_embedding_hidden_size,
        request_id,
    )?;
    Ok(image_visual_embeddings)
}

/// Validates one computed image's `[rows, hidden]` `BFloat16` layout and
/// persists it to `astro_ssd_prompt_cache` when configured.
pub(super) fn validate_and_publish_single_missing_visual_embedding(
    visual_embedding_context: &VisualEmbeddingEngineContext<'_>,
    processed_visual_images: &[ProcessedImage],
    required_image: &Qwen3_5VisualEmbeddingRequiredImage,
    image_visual_embeddings: &MlxArray,
    visual_embedding_hidden_size: usize,
    request_id: RequestId,
) -> Result<(), InferenceEngineError> {
    if !visual_embedding_array_has_expected_layout(
        image_visual_embeddings,
        required_image.image_visual_embedding_row_count(),
        visual_embedding_hidden_size,
    ) {
        return Err(visual_embedding_fatal_error(format!(
            "computed visual embeddings do not match expected Qwen3.5 layout: \
             actual dtype={:?} shape={:?}, expected dtype=BFloat16 shape=[{}, {}]",
            image_visual_embeddings.dtype(),
            image_visual_embeddings.shape(),
            required_image.image_visual_embedding_row_count(),
            visual_embedding_hidden_size,
        )));
    }
    publish_single_missing_visual_embedding(
        visual_embedding_context,
        processed_visual_images,
        required_image,
        image_visual_embeddings,
        request_id,
    )
}

fn publish_single_missing_visual_embedding(
    visual_embedding_context: &VisualEmbeddingEngineContext<'_>,
    processed_visual_images: &[ProcessedImage],
    required_image: &Qwen3_5VisualEmbeddingRequiredImage,
    image_visual_embeddings: &MlxArray,
    request_id: RequestId,
) -> Result<(), InferenceEngineError> {
    let Some(astro_ssd_prompt_cache) = visual_embedding_context.astro_ssd_prompt_cache.as_ref()
    else {
        return Ok(());
    };
    let processed_visual_image = processed_visual_images
        .get(required_image.image_index())
        .ok_or_else(|| {
            visual_embedding_fatal_error("visual suffix plan refers to a missing image")
        })?;
    let visual_embedding_key =
        persistent_visual_embedding_key(visual_embedding_context, processed_visual_image);
    if let Err(visual_embedding_save_error) = astro_ssd_prompt_cache.save_visual_embedding(
        visual_embedding_context.runtime,
        &visual_embedding_key,
        image_visual_embeddings,
    ) {
        tracing::warn!(
            request_id = request_id.value(),
            image_ordinal = required_image.image_index(),
            "persistent visual embedding save failed: {visual_embedding_save_error}"
        );
    }
    Ok(())
}

/// Slices each required image's suffix rows in `required_image_range` out of
/// its full-image embedding; a suffix spanning the whole image keeps the
/// loaded array untouched.
pub(super) fn assemble_suffix_visual_embeddings(
    runtime: &MlxRuntime,
    required_images: &[Qwen3_5VisualEmbeddingRequiredImage],
    required_image_range: std::ops::Range<usize>,
    visual_embeddings_by_required_image: &mut [Option<MlxArray>],
    visual_embedding_hidden_size: usize,
) -> Result<Vec<MlxArray>, InferenceEngineError> {
    let mut suffix_visual_embedding_arrays = Vec::with_capacity(required_image_range.len());
    for required_image_index in required_image_range {
        let required_image = &required_images[required_image_index];
        let full_image_visual_embeddings = visual_embeddings_by_required_image
            [required_image_index]
            .take()
            .ok_or_else(|| {
                visual_embedding_fatal_error("visual embedding resolution lost an image")
            })?;
        let suffix_visual_embeddings = if required_image.suffix_start_row() == 0
            && required_image.suffix_row_count()
                == required_image.image_visual_embedding_row_count()
        {
            full_image_visual_embeddings
        } else {
            slice_visual_embedding_rows(
                runtime,
                &full_image_visual_embeddings,
                required_image.suffix_start_row(),
                required_image
                    .suffix_start_row()
                    .checked_add(required_image.suffix_row_count())
                    .ok_or_else(|| {
                        visual_embedding_fatal_error("visual suffix row end overflowed")
                    })?,
                visual_embedding_hidden_size,
            )?
        };
        suffix_visual_embedding_arrays.push(suffix_visual_embeddings);
    }
    Ok(suffix_visual_embedding_arrays)
}

/// Records `astro_ssd_prompt_cache` visual embedding hit row counts and misses.
pub(super) fn record_astro_ssd_prompt_cache_visual_counters(
    astro_ssd_prompt_cache_counters: &mut AstroSsdPromptCacheCounters,
    astro_ssd_prompt_cache_visual_embedding_hit_row_counts: &[usize],
    astro_ssd_prompt_cache_visual_embedding_miss_count: u64,
) {
    for &astro_ssd_prompt_cache_visual_embedding_hit_row_count in
        astro_ssd_prompt_cache_visual_embedding_hit_row_counts
    {
        astro_ssd_prompt_cache_counters.record_astro_ssd_prompt_cache_visual_embedding_hit(
            astro_ssd_prompt_cache_visual_embedding_hit_row_count,
        );
    }
    for _astro_ssd_prompt_cache_visual_embedding_miss_index in
        0..astro_ssd_prompt_cache_visual_embedding_miss_count
    {
        astro_ssd_prompt_cache_counters.record_astro_ssd_prompt_cache_visual_embedding_miss();
    }
}

/// Concatenates the suffix arrays in plan order (a single image needs no
/// concatenation) and clears `mlx_buffer_cache`.
pub(super) fn concatenate_and_reclaim_visual_embeddings(
    runtime: &MlxRuntime,
    mut suffix_visual_embedding_arrays: Vec<MlxArray>,
) -> Result<Option<MlxArray>, InferenceEngineError> {
    let resolved_visual_embeddings = match suffix_visual_embedding_arrays.len() {
        0 => None,
        1 => suffix_visual_embedding_arrays.pop(),
        _ => {
            let suffix_visual_embedding_references =
                suffix_visual_embedding_arrays.iter().collect::<Vec<_>>();
            Some(
                runtime
                    .concatenate_axis(&suffix_visual_embedding_references, 0)
                    .map_err(visual_embedding_runtime_error)?,
            )
        }
    };
    runtime
        .clear_mlx_buffer_cache()
        .map_err(visual_embedding_runtime_error)?;
    Ok(resolved_visual_embeddings)
}

pub(super) fn visual_embedding_fatal_error(reason: impl Into<String>) -> InferenceEngineError {
    InferenceEngineError::Fatal {
        reason: reason.into(),
    }
}

pub(super) fn visual_embedding_runtime_error(
    runtime_error: impl std::fmt::Display,
) -> InferenceEngineError {
    visual_embedding_fatal_error(runtime_error.to_string())
}

fn visual_embedding_array_has_expected_layout(
    visual_embeddings: &MlxArray,
    visual_embedding_row_count: usize,
    visual_embedding_hidden_size: usize,
) -> bool {
    let Ok(visual_embedding_row_count) = i32::try_from(visual_embedding_row_count) else {
        return false;
    };
    let Ok(visual_embedding_hidden_size) = i32::try_from(visual_embedding_hidden_size) else {
        return false;
    };
    visual_embeddings.dtype() == MlxDtype::BFloat16
        && visual_embeddings.shape() == [visual_embedding_row_count, visual_embedding_hidden_size]
}

fn slice_visual_embedding_rows(
    runtime: &MlxRuntime,
    visual_embeddings: &MlxArray,
    visual_embedding_start_row: usize,
    visual_embedding_end_row: usize,
    visual_embedding_hidden_size: usize,
) -> Result<MlxArray, InferenceEngineError> {
    let visual_embedding_hidden_size =
        i32::try_from(visual_embedding_hidden_size).map_err(|_| {
            visual_embedding_fatal_error("visual embedding hidden size exceeds the i32 range")
        })?;
    runtime
        .slice(
            visual_embeddings,
            &[
                i32::try_from(visual_embedding_start_row).map_err(|_| {
                    visual_embedding_fatal_error("visual embedding start row exceeds the i32 range")
                })?,
                0,
            ],
            &[
                i32::try_from(visual_embedding_end_row).map_err(|_| {
                    visual_embedding_fatal_error("visual embedding end row exceeds the i32 range")
                })?,
                visual_embedding_hidden_size,
            ],
            &[1, 1],
        )
        .map_err(visual_embedding_runtime_error)
}

#[cfg(test)]
#[path = "visual_embeddings_runtime_tests.rs"]
mod visual_embeddings_runtime_tests;
