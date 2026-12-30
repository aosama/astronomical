//! A prompt read one layer at a time, advanced one layer per engine step.
//!
//! This is the one way the engine reads a prompt: short or long, with or
//! without images, on a dense or an expert model. One layer runs over every
//! span of the prompt before the next layer is read (issues #1985 and
//! #2221). The
//! whole prompt is one forward as far as the `astro_ssd_prompt_cache` and the request's
//! cursor are concerned, so no token is finished until the last layer has
//! run. Advancing one layer per step lets the engine report how many layers
//! are done after each one, and lets a request be cancelled between layers
//! instead of only when the whole prompt has been read.

use std::time::Instant;
use text_generation::generation_loop::prompt_reading_steps;

use ipc_protocol::WorkerPromptLayerProgress;

use crate::qwen3_5_text::inference_execution::Qwen3_5EngineState;
use crate::qwen3_5_text::inference_execution::engine_request::Qwen3_5EngineRequest;
use crate::qwen3_5_text::inference_execution::forward_memory_baseline::ForwardMemoryBaseline;
use crate::qwen3_5_text::inference_execution::layer_major_span_plan::LayerMajorSpanPlan;
use crate::qwen3_5_text::inference_execution::prefill_chunk_planning::PrefillChunkPlan;
use crate::qwen3_5_text::inference_execution::prefill_memory_recovery::{
    PrefillAttemptFailure, ran_out_of_memory,
};
use crate::qwen3_5_text::inference_execution::prompt_prefill_errors::{
    self, PromptPrefillChunkAttemptError,
};
use crate::qwen3_5_text::model::layer_major_prefill::{
    LayerMajorCheckpointContract, LayerMajorPrefillRequest, LayerMajorPrefillRun,
    LayerMajorVisualInputs,
};
use crate::{GeneratedToken, InferenceEngineError, PerformanceCounter};
use ipc_protocol::RequestId;

/// A layer-at-a-time prompt between its first layer and its last.
pub(in crate::qwen3_5_text) struct LayerAtATimePrefillInFlight {
    layer_major_prefill_run: LayerMajorPrefillRun,
    plan: PrefillChunkPlan,
    prefill_start: usize,
    prefill_end: usize,
    memory_baseline: ForwardMemoryBaseline,
    started_at: Instant,
    /// Up to when the prompt's time has been reported. Every finished layer
    /// reports the time since, so whoever shows a reading speed has real
    /// time to divide by while the prompt is still being read, and the last
    /// step reports only the remainder so the total is counted once.
    time_reported_until: Instant,
}

impl LayerAtATimePrefillInFlight {
    /// The report of a finished layer with more to come: the layers done
    /// and the prompt time since the last report, which this one now covers.
    fn layer_finished_step(&mut self, layer_count: u32) -> LayerAtATimePrefillStep {
        let unreported_elapsed_millis =
            u64::try_from(self.time_reported_until.elapsed().as_millis()).unwrap_or(u64::MAX);
        // Advance by exactly the whole milliseconds reported, not to now: the
        // sub-millisecond rest stays unreported and is counted by the next
        // report, so forty layers do not drop up to forty milliseconds.
        self.time_reported_until += std::time::Duration::from_millis(unreported_elapsed_millis);
        LayerAtATimePrefillStep::LayerFinished {
            prompt_layer_progress: WorkerPromptLayerProgress {
                completed_layer_count: u32::try_from(
                    self.layer_major_prefill_run.completed_layer_count(),
                )
                .unwrap_or(u32::MAX),
                layer_count,
                group_token_count: u32::try_from(self.prefill_token_count()).unwrap_or(u32::MAX),
            },
            unreported_elapsed_millis,
        }
    }

    pub(in crate::qwen3_5_text::inference_execution) const fn prefill_start(&self) -> usize {
        self.prefill_start
    }

    pub(in crate::qwen3_5_text::inference_execution) const fn prefill_token_count(&self) -> usize {
        self.prefill_end - self.prefill_start
    }
}

/// The request's image embeddings, when these prompt tokens hold image-pad
/// tokens that stand for them.
///
/// The artifact's image-pad vocabulary ID can occur in ordinary text, so it
/// counts as an image row only when the request supplied an image. A text
/// suffix of an image request, after every pad has been read, needs none.
fn visual_inputs_for_prompt<'request>(
    active_request: &'request Qwen3_5EngineRequest,
    prompt_token_ids: &[u32],
) -> Result<Option<LayerMajorVisualInputs<'request>>, PromptPrefillChunkAttemptError> {
    if !active_request.has_visual_inputs
        || !prompt_token_ids.contains(&active_request.image_pad_token_id)
    {
        return Ok(None);
    }
    let visual_embeddings = active_request.visual_embeddings.as_ref().ok_or_else(|| {
        crate::qwen3_5_text::inference_execution::fatal_engine_error(
            "the prompt contains image-pad tokens but the request's image embeddings are missing",
        )
    })?;
    Ok(Some(LayerMajorVisualInputs {
        visual_embeddings,
        consumed_visual_embedding_count: active_request.consumed_visual_embedding_count,
        image_pad_token_id: active_request.image_pad_token_id,
    }))
}

fn clear_taps_on_err<T>(
    model: &crate::qwen3_5_text::model::Qwen3_5Model,
    attempt: Result<T, PromptPrefillChunkAttemptError>,
) -> Result<T, PromptPrefillChunkAttemptError> {
    if attempt.is_err() {
        model.clear_draft_tap_capture();
    }
    attempt
}

/// Drops `active_request.visual_embeddings` as soon as every visual row has
/// been embedded or the prompt reaches its end so multimodal sessions do not
/// pin hundreds of megabytes of dead MLX arrays through decode.
fn release_consumed_visual_embeddings(
    active_request: &mut Qwen3_5EngineRequest,
    prefill_end: usize,
) {
    let all_rows_consumed =
        active_request
            .visual_embeddings
            .as_ref()
            .is_some_and(|visual_embeddings| {
                let total_rows = visual_embeddings
                    .shape()
                    .first()
                    .copied()
                    .and_then(|rows| usize::try_from(rows).ok())
                    .unwrap_or(0);
                active_request.consumed_visual_embedding_count >= total_rows
            });
    if all_rows_consumed || prefill_end >= active_request.input_token_ids.len() {
        active_request.visual_embeddings = None;
    }
}

/// What a finished prompt forward measured.
pub(in crate::qwen3_5_text::inference_execution) struct PromptPrefillChunkOutcome {
    /// What MLX held when the forward began.
    pub(in crate::qwen3_5_text::inference_execution) active_memory_bytes_before_forward: usize,
    pub(in crate::qwen3_5_text::inference_execution) forward_chunk_elapsed_millis: u64,
    /// The tokens the forward's memory is measured under: one span's,
    /// whose MLX working buffers the peak is.
    pub(in crate::qwen3_5_text::inference_execution) measured_forward_token_count: usize,
    pub(in crate::qwen3_5_text::inference_execution) boundary_checkpoints:
        Vec<crate::AstroSsdPromptCacheBoundaryCheckpoint>,
}

/// What one step of a layer-at-a-time prompt left.
pub(in crate::qwen3_5_text::inference_execution) enum LayerAtATimePrefillStep {
    /// A layer finished and more remain.
    LayerFinished {
        prompt_layer_progress: WorkerPromptLayerProgress,
        /// The prompt time since the last report.
        unreported_elapsed_millis: u64,
    },
    /// The last layer finished: the prompt's tokens are read.
    PromptFinished {
        prompt_prefill_chunk_outcome: PromptPrefillChunkOutcome,
        prefill_start: usize,
        prefill_end: usize,
        /// Up to when earlier layer reports already counted the prompt's time.
        time_reported_until: Instant,
    },
}

impl Qwen3_5EngineState {
    /// Plans the prompt's spans, samples what is held, and embeds the spans,
    /// leaving the request ready to run its first layer.
    pub(in crate::qwen3_5_text::inference_execution) fn begin_layer_at_a_time_prefill(
        &mut self,
        active_request: &mut Qwen3_5EngineRequest,
        prefill_start: usize,
        prefill_end: usize,
        layer_major_span_plan: LayerMajorSpanPlan,
    ) -> Result<(), PromptPrefillChunkAttemptError> {
        let plan = self.plan_prompt_prefill_chunk(
            active_request,
            prefill_start,
            prefill_end,
            layer_major_span_plan,
        )?;
        active_request
            .performance_attribution
            .record_counter(PerformanceCounter::PrefillChunkCount, 1);
        let memory_baseline = self.begin_forward_memory_measurement()?;
        self.ready_neural_engine_programs_for_span(plan.measured_forward_token_count);
        self.begin_draft_taps_for_prompt_stretch(active_request, prefill_start, prefill_end);
        let span_to_fail_once = self.prompt_span_to_fail_once_for_tests.take();
        let model = self.core.loaded_model()?;
        let spans = plan.layer_major_span_plan.spans.as_slice();
        let checkpoint_contract =
            plan.astro_ssd_prompt_cache_block_token_count
                .map(|block_token_count| LayerMajorCheckpointContract {
                    boundary_tensor_count: model
                        .astro_ssd_prompt_cache_persistence_layout()
                        .boundary_tensor_count(),
                    block_token_count,
                });
        let prompt_token_ids = &active_request.input_token_ids[prefill_start..prefill_end];
        let visual_inputs = clear_taps_on_err(
            model,
            visual_inputs_for_prompt(active_request, prompt_token_ids),
        )?;
        let mut layer_major_prefill_run = clear_taps_on_err(
            model,
            model
                .begin_layer_major_prefill(
                    prompt_token_ids,
                    active_request.next_position_tokens,
                    LayerMajorPrefillRequest {
                        spans,
                        checkpoint_contract,
                        should_materialize_logits: prefill_end
                            == active_request.input_token_ids.len(),
                        visual_inputs,
                    },
                )
                .map_err(prompt_prefill_errors::prefill_execution_error),
        )?;
        if let Some((layer_index, span_index)) = span_to_fail_once {
            layer_major_prefill_run.fail_span_once_for_tests(layer_index, span_index);
        }
        active_request.engine_extension.layer_at_a_time_prefill =
            Some(LayerAtATimePrefillInFlight {
                layer_major_prefill_run,
                plan,
                prefill_start,
                prefill_end,
                memory_baseline,
                started_at: Instant::now(),
                time_reported_until: Instant::now(),
            });
        Ok(())
    }

    /// Runs the prompt's next layer. A layer that ran out of memory and was
    /// put back to its failed span stays in flight, so a redo runs that
    /// span again; any other failure drops the prompt in flight.
    pub(in crate::qwen3_5_text::inference_execution) fn advance_layer_at_a_time_prefill(
        &mut self,
        active_request: &mut Qwen3_5EngineRequest,
    ) -> Result<LayerAtATimePrefillStep, PromptPrefillChunkAttemptError> {
        let mut prefill_in_flight = active_request
            .engine_extension
            .layer_at_a_time_prefill
            .take()
            .ok_or_else(|| {
                crate::qwen3_5_text::inference_execution::fatal_engine_error(
                    "no layer-at-a-time prompt is in flight to advance",
                )
            })?;
        let model = self.core.loaded_model()?;
        let advance_outcome = model
            .advance_layer_major_prefill(
                &mut prefill_in_flight.layer_major_prefill_run,
                &mut active_request.request_decoder_state,
                &mut active_request.performance_attribution,
            )
            .map_err(prompt_prefill_errors::prefill_execution_error);
        let layer_major_prefill_outcome = match advance_outcome {
            Ok(layer_major_prefill_outcome) => layer_major_prefill_outcome,
            Err(prompt_prefill_chunk_attempt_error) => {
                if ran_out_of_memory(&prompt_prefill_chunk_attempt_error)
                    && prefill_in_flight
                        .layer_major_prefill_run
                        .can_run_failed_span_again()
                {
                    active_request.engine_extension.layer_at_a_time_prefill =
                        Some(prefill_in_flight);
                } else {
                    model.govern_layer_major_prefill_workspace_end();
                }
                return Err(prompt_prefill_chunk_attempt_error);
            }
        };
        let Some(layer_major_prefill_outcome) = layer_major_prefill_outcome else {
            let layer_finished_step =
                prefill_in_flight.layer_finished_step(model.config.layer_count());
            active_request.engine_extension.layer_at_a_time_prefill = Some(prefill_in_flight);
            return Ok(layer_finished_step);
        };
        active_request.consumed_visual_embedding_count +=
            layer_major_prefill_outcome.consumed_visual_embedding_count;
        release_consumed_visual_embeddings(active_request, prefill_in_flight.prefill_end);
        if let Some(final_prompt_logits) = layer_major_prefill_outcome.final_logits.as_ref() {
            let first_generated_token =
                active_request.build_generated_token(model, final_prompt_logits)?;
            active_request.set_pending_generated_token(first_generated_token);
        }
        let LayerAtATimePrefillInFlight {
            plan,
            prefill_start,
            prefill_end,
            memory_baseline,
            started_at,
            time_reported_until,
            ..
        } = prefill_in_flight;
        let mut boundary_checkpoints = layer_major_prefill_outcome.boundary_checkpoints;
        text_generation::astro_ssd_prompt_cache_capture::record_astro_ssd_prompt_cache_boundary_checkpoint(
            model.runtime(),
            active_request,
            plan.prefill_token_count,
            &plan.all_completed_prefill_chunk_tokens,
            &mut boundary_checkpoints,
        )?;
        Ok(LayerAtATimePrefillStep::PromptFinished {
            prompt_prefill_chunk_outcome: PromptPrefillChunkOutcome {
                active_memory_bytes_before_forward: memory_baseline.active_memory_bytes,
                forward_chunk_elapsed_millis: u64::try_from(started_at.elapsed().as_millis())
                    .unwrap_or(u64::MAX),
                measured_forward_token_count: plan.measured_forward_token_count,
                boundary_checkpoints,
            },
            prefill_start,
            prefill_end,
            time_reported_until,
        })
    }

    /// Runs the next layer of the prompt in flight and reports it: how many
    /// layers are done, or, after the last, the prompt's tokens as read.
    pub(in crate::qwen3_5_text::inference_execution) fn continue_layer_at_a_time_prefill(
        &mut self,
        request_id: RequestId,
        active_request: &mut crate::qwen3_5_text::inference_execution::engine_request::Qwen3_5EngineRequest,
    ) -> Result<Option<GeneratedToken>, InferenceEngineError> {
        let prefill_attempt_failure = active_request
            .engine_extension
            .layer_at_a_time_prefill
            .as_ref()
            .map(|prefill_in_flight| PrefillAttemptFailure {
                prefill_start: prefill_in_flight.prefill_start(),
                attempted_prefill_chunk_token_count: prefill_in_flight.prefill_token_count(),
            })
            .ok_or_else(|| {
                crate::qwen3_5_text::inference_execution::fatal_engine_error(
                    "no layer-at-a-time prompt is in flight",
                )
            })?;
        match self.advance_layer_at_a_time_prefill(active_request) {
            Ok(LayerAtATimePrefillStep::LayerFinished {
                prompt_layer_progress,
                unreported_elapsed_millis,
            }) => Ok(Some(self.prompt_layer_progress_token(
                active_request,
                prompt_layer_progress,
                unreported_elapsed_millis,
            )?)),
            Ok(LayerAtATimePrefillStep::PromptFinished {
                prompt_prefill_chunk_outcome,
                prefill_start,
                prefill_end,
                time_reported_until,
            }) => self.complete_prefill_attempt(
                request_id,
                active_request,
                prefill_start,
                prefill_end,
                prompt_prefill_chunk_outcome,
                // The finished prompt reports the time since the last layer's
                // report; the layers before reported their own.
                time_reported_until,
            ),
            Err(prompt_prefill_chunk_attempt_error) => self.recover_failed_prefill_attempt(
                request_id,
                active_request,
                prefill_attempt_failure,
                prompt_prefill_chunk_attempt_error,
            ),
        }
    }

    /// Reports a finished layer: how many are done, the prompt time it
    /// took, and what MLX holds now. No token is finished yet, so none is
    /// reported as read.
    fn prompt_layer_progress_token(
        &self,
        active_request: &Qwen3_5EngineRequest,
        prompt_layer_progress: WorkerPromptLayerProgress,
        unreported_elapsed_millis: u64,
    ) -> Result<GeneratedToken, InferenceEngineError> {
        let model = self.core.loaded_model()?;
        let mlx_memory_telemetry = match model.memory_snapshot_with_forward_peak().ok() {
            Some(mlx_memory_snapshot) => Some(
                prompt_reading_steps::prefill_mlx_memory_telemetry_from_snapshot(
                    model,
                    &active_request.request_decoder_state,
                    mlx_memory_snapshot,
                )?,
            ),
            None => None,
        };
        let expert_residency_telemetry = mlx_memory_telemetry
            .as_ref()
            .and_then(|telemetry| telemetry.expert_residency_telemetry());
        Ok(GeneratedToken::PrefillProgress {
            processed_token_count: 0,
            elapsed_millis: unreported_elapsed_millis,
            forward_prefill_chunk_elapsed_millis: 0,
            completed_prefill_chunk_tokens: 0,
            mlx_memory_telemetry,
            expert_residency_telemetry,
            expert_memory_mode: Some(model.observed_expert_memory_mode()),
            prompt_work_reuse: active_request.prompt_work_reuse,
            astro_ssd_prompt_cache_diagnostics: active_request
                .astro_ssd_prompt_cache_diagnostics
                .clone(),
            neural_engine_chunk: None,
            prompt_layer_progress: Some(prompt_layer_progress),
        })
    }
}
