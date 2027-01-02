//! Decisions made before a stretch of a prompt is read.
//!
//! This module computes the spans, astro SSD prompt cache eligibility, checkpoint
//! boundaries and the token count the forward is measured under, without
//! side effects.

use crate::astro_ssd_prompt_cache_boundary_completed_prefill_chunk_tokens;

use crate::qwen3_5_text::inference_execution::Qwen3_5EngineState;
use crate::qwen3_5_text::inference_execution::engine_request::Qwen3_5EngineRequest;
use crate::qwen3_5_text::inference_execution::layer_major_span_plan::LayerMajorSpanPlan;
use crate::qwen3_5_text::inference_execution::prompt_prefill_errors::PromptPrefillChunkAttemptError;
/// Immutable decisions computed before a prompt forward runs.
///
/// Every field is a pure function of the request state and the model config.
/// Nothing here triggers GPU work or mutable engine state.
pub(in crate::qwen3_5_text::inference_execution) struct PrefillChunkPlan {
    /// Token count of this chunk (`prefill_end - prefill_start`).
    pub(in crate::qwen3_5_text::inference_execution) prefill_token_count: usize,

    /// Completed chunk-end offsets (relative to chunk start) where a prompt
    /// astro SSD prompt cache boundary checkpoint should be captured after the forward.
    pub(in crate::qwen3_5_text::inference_execution) all_completed_prefill_chunk_tokens: Vec<usize>,

    /// Block token count from the persistent astro SSD prompt cache contract, if
    /// applicable.
    pub(in crate::qwen3_5_text::inference_execution) astro_ssd_prompt_cache_block_token_count:
        Option<usize>,

    /// The tokens the completed forward's memory is measured under: the
    /// largest span's, whose MLX working buffers the peak is; never the whole
    /// stretch's.
    pub(in crate::qwen3_5_text::inference_execution) measured_forward_token_count: usize,

    /// The spans the stretch is read in.
    pub(in crate::qwen3_5_text::inference_execution) layer_major_span_plan: LayerMajorSpanPlan,
}

impl Qwen3_5EngineState {
    /// The spans the prompt is read in from `prefill_start`.
    pub(in crate::qwen3_5_text::inference_execution) fn layer_major_span_plan_for(
        &self,
        active_request: &Qwen3_5EngineRequest,
        prefill_start: usize,
        prefill_end_exclusive: usize,
    ) -> Option<LayerMajorSpanPlan> {
        let capture_block_token_count = self
            .core
            .astro_ssd_prompt_cache
            .as_ref()
            .filter(|_| active_request.can_use_astro_ssd_prompt_cache)
            .map(|astro_ssd_prompt_cache| {
                astro_ssd_prompt_cache
                    .model_contract_ref()
                    .block_token_count()
            });
        let ready_token_frontier = active_request
            .engine_extension
            .pipelined_visual_prefill
            .as_ref()
            .map_or(prefill_end_exclusive, |pipeline| {
                pipeline.ready_token_frontier().min(prefill_end_exclusive)
            });
        crate::qwen3_5_text::inference_execution::layer_major_span_plan::layer_major_span_plan_up_to_frontier(
            prefill_start,
            prefill_end_exclusive,
            ready_token_frontier,
            self.core
                .prompt_processing_chunk_sizer
                .maximum_prompt_processing_chunk_size_tokens(),
            capture_block_token_count,
            &active_request.pinned_prefix_token_offsets,
        )
        .map(|whole_stretch_plan| {
            let neural_engine_bounded_plan = self
                .one_span_while_neural_engine_programs_are_attached(
                    whole_stretch_plan,
                    prefill_start,
                );
            let memory_bounded_plan = self.bound_layer_major_span_plan_to_memory_budget(
                neural_engine_bounded_plan,
                prefill_start,
                capture_block_token_count.is_some(),
            );
            self.split_single_span_when_ane_lookahead_active(
                memory_bounded_plan,
                prefill_start,
                capture_block_token_count,
            )
        })
    }

    /// Splits a single `>= 2 * tile_token_count` span into two ANE-tile-aligned
    /// sub-spans when pipelined `Attention-IN` lookahead is active so `~2K–4K`
    /// prompts unlock Cross-Span + Cross-Layer `100%` ANE lookahead without
    /// changing multi-span (`>= 8K`) full-chunk spans.
    fn split_single_span_when_ane_lookahead_active(
        &self,
        span_plan: LayerMajorSpanPlan,
        prefill_start: usize,
        capture_block_token_count: Option<usize>,
    ) -> LayerMajorSpanPlan {
        if span_plan.spans.len() != 1 {
            return span_plan;
        }
        let Some(model) = self.core.model.as_ref() else {
            return span_plan;
        };
        let Some(attn_engine) = model.optional_accelerators.attention_in_engine.as_deref() else {
            return span_plan;
        };
        let span_tokens = i32::try_from(span_plan.largest_span_token_count()).unwrap_or(0);
        if !attn_engine.handles_async_full_attention_in(0, span_tokens) {
            return span_plan;
        }
        span_plan.split_single_span_for_ane_lookahead(
            prefill_start,
            attn_engine.tile_token_count(),
            capture_block_token_count,
        )
    }

    /// Cuts a multi-span layer-major group to the longest prefix whose peak
    /// buffered hidden-state and `astro_ssd_prompt_cache` boundary-checkpoint
    /// workspace fits the memory governor's group budget.
    fn bound_layer_major_span_plan_to_memory_budget(
        &self,
        span_plan: LayerMajorSpanPlan,
        prefill_start: usize,
        captures_astro_ssd_prompt_cache_boundaries: bool,
    ) -> LayerMajorSpanPlan {
        let Some(model) = self.core.model.as_ref() else {
            return span_plan;
        };
        let Some(workspace_budget_bytes) = model.layer_major_group_workspace_budget_bytes() else {
            return span_plan;
        };
        let hidden_state_bytes_per_token =
            u64::try_from(model.hidden_state_bytes_per_token()).unwrap_or(u64::MAX);
        let boundary_snapshot_bytes = if captures_astro_ssd_prompt_cache_boundaries {
            model.astro_ssd_prompt_cache_boundary_snapshot_bytes()
        } else {
            0
        };
        span_plan.bounded_to_workspace_budget(
            prefill_start,
            hidden_state_bytes_per_token,
            boundary_snapshot_bytes,
            workspace_budget_bytes,
        )
    }

    /// Compute every decision a prompt-processing chunk needs before it runs.
    ///
    /// Returns a plan that feeds into `execute_prompt_prefill_chunk`. This
    /// method performs no GPU work and no mutable engine state changes.
    pub(in crate::qwen3_5_text::inference_execution) fn plan_prompt_prefill_chunk(
        &self,
        active_request: &Qwen3_5EngineRequest,
        prefill_start: usize,
        prefill_end: usize,
        layer_major_span_plan: LayerMajorSpanPlan,
    ) -> Result<PrefillChunkPlan, PromptPrefillChunkAttemptError> {
        let prefill_token_count = prefill_end - prefill_start;
        let (all_completed_prefill_chunk_tokens, astro_ssd_prompt_cache_block_token_count) = self
            .planned_astro_ssd_prompt_cache_boundaries(
            active_request,
            prefill_start,
            prefill_end,
        )?;

        let measured_forward_token_count = layer_major_span_plan.largest_span_token_count();

        Ok(PrefillChunkPlan {
            prefill_token_count,
            all_completed_prefill_chunk_tokens,
            astro_ssd_prompt_cache_block_token_count,
            measured_forward_token_count,
            layer_major_span_plan,
        })
    }

    /// The astro SSD prompt cache boundaries this forward captures, relative to its
    /// start, and the block size they fall on.
    ///
    /// Paths with the `astro_ssd_prompt_cache` disabled and request-ineligible paths plan none: they do not
    /// derive a synthetic block length or reserve checkpoint and publication
    /// memory. Execution with the `astro_ssd_prompt_cache` enabled uses the one contract the open store
    /// owns.
    fn planned_astro_ssd_prompt_cache_boundaries(
        &self,
        active_request: &Qwen3_5EngineRequest,
        prefill_start: usize,
        prefill_end: usize,
    ) -> Result<(Vec<usize>, Option<usize>), PromptPrefillChunkAttemptError> {
        if self.core.astro_ssd_prompt_cache.is_none()
            || !active_request.can_use_astro_ssd_prompt_cache
        {
            return Ok((Vec::new(), None));
        }
        let astro_ssd_prompt_cache_block_token_count = self
            .core
            .astro_ssd_prompt_cache
            .as_ref()
            .ok_or_else(|| {
                crate::qwen3_5_text::inference_execution::fatal_engine_error(
                    "eligible astro-ssd-prompt-cache capture has no astro-ssd-prompt-cache owner",
                )
            })?
            .model_contract_ref()
            .block_token_count();
        Ok((
            astro_ssd_prompt_cache_boundary_completed_prefill_chunk_tokens(
                prefill_start,
                prefill_end,
                astro_ssd_prompt_cache_block_token_count,
            ),
            Some(astro_ssd_prompt_cache_block_token_count),
        ))
    }
}
