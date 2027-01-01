//! The model's part of the target forward graph: its decoder-layer
//! loop. The steps around it live in
//! `qwen3_5_core::model::target_forward_graph`.

use mlx_bridge::{MlxArray, MlxDtype};

use crate::qwen3_5_core::model::target_forward_graph::{
    Qwen3_5ForwardPositions, Qwen3_5TargetForwardGraph, Qwen3_5TargetForwardOutput,
};
use crate::qwen3_5_text::Qwen3_5MoEPagedExecutionMode;
use crate::qwen3_5_text::Qwen4ExpModelBaseExt as _;
use crate::qwen3_5_text::{AstroDecoderStateCacheState, PerformanceAttribution};
use crate::qwen4_exp::request_state::layer_and_qwen4_exp_state;
use text_generation::AstroSsdPromptCacheBoundaryCheckpointCollector;

use crate::qwen3_5_text::model::Qwen3_5Model;
use crate::qwen3_5_text::model::layer_submission::{
    CompletedLayerRoots, LayerGroupSubmission, LayerSubmission,
};
use crate::qwen3_5_text::model::{RequestDecoderStateStack, TextExecutionError};

impl Qwen3_5Model {
    /// Executes a target forward and retains pre-final-normalization rows for specialized consumers.
    pub fn forward_chunk_with_pre_final_normalization_hidden_states(
        &self,
        token_ids: &[u32],
        starting_position_tokens: u32,
        request_decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<Qwen3_5TargetForwardOutput, TextExecutionError> {
        let mut disabled_performance_attribution = PerformanceAttribution::disabled();
        let target_forward_output = self.build_target_forward_graph(
            token_ids,
            starting_position_tokens,
            request_decoder_state,
            None,
            Qwen3_5MoEPagedExecutionMode::ProductionDefault,
            &mut disabled_performance_attribution,
        )?;
        self.evaluate_forward_state(target_forward_output.final_logits(), request_decoder_state)?;
        self.runtime
            .evaluate_arrays(&[target_forward_output.pre_final_normalization_hidden_states()])?;
        Ok(target_forward_output)
    }

    /// Vocabulary logits at every position of a forward, for the
    /// quantization probe's KL divergence, which averages over positions:
    /// the same final normalization and head as `final_vocabulary_logits`
    /// without its last-row slice.
    ///
    /// The head runs in Float32 and the result is stored as Float16.
    /// bf16 logits were measured to put a KL floor of about 5e-4 under every
    /// probe (at logit magnitudes of 16 to 32 bf16 resolves 0.125, and the
    /// reference and the probe round independently), which buried the
    /// 4-bit versus 8-bit signal. Float16 keeps three more mantissa bits,
    /// cutting that floor about 64-fold, at half the memory of Float32 for
    /// the reference logits the sweep holds across every module.
    pub fn all_position_vocabulary_logits(
        &self,
        pre_final_normalization_hidden_states: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        let normalized_states = self.runtime.rms_norm(
            pre_final_normalization_hidden_states,
            &self.weights.final_normalization_weight,
            f32::from_bits(self.config.rms_norm_epsilon_bits()),
        )?;
        let float32_states = self.runtime.astype(&normalized_states, MlxDtype::Float32)?;
        let float32_logits =
            self.quantized_linear(&float32_states, &self.weights.language_model_head_weights)?;
        Ok(self.runtime.astype(&float32_logits, MlxDtype::Float16)?)
    }

    /// Each forward owns one deferred missing-route collection. Clears any
    /// leftover roots from a cancelled or failed previous attempt.
    pub(in crate::qwen3_5_text::model) fn discard_previous_forward_leftovers(&self) {
        self.clear_paged_forward_missing_route_roots();
        self.route_observation
            .borrow_mut()
            .discard_pending_layer_route_arrays();
        self.deferred_expert_demand
            .borrow_mut()
            .discard_pending_layer_routes();
        self.discard_prefill_complete_layer_prefetch();
    }
    /// Synchronizes `NgramTable`'s `macos_file_cache` policy and dispatches
    /// Qwen4 / Flash-Next's n-gram shard reads asynchronously before Layer 0
    /// builds or executes so Layer 1's NVMe I/O overlaps with Layer 0 on
    /// decode, speculative verification, and chunked prefill.
    pub(in crate::qwen3_5_text::model) fn ready_ngram_table_for_prefetch(
        &self,
    ) -> Option<&std::sync::Arc<crate::qwen4_exp::ngram_table::NgramTable>> {
        let architecture = self.config.qwen4_exp_architecture()?;
        let ngram_table =
            crate::qwen4_exp::accelerators::FlashNextModelAcceleratorsExt::ngram_table(&self.base)?;
        self.sync_ngram_macos_file_cache_policy();
        if architecture.ngram_layer_index == 0 {
            return None;
        }
        Some(ngram_table)
    }

    fn issue_forward_ngram_prefetch(
        &self,
        token_count: i32,
        request_decoder_state: &mut RequestDecoderStateStack,
    ) {
        let Some(ngram_table) = self.ready_ngram_table_for_prefetch() else {
            return;
        };
        let Ok(expected_token_count) = usize::try_from(token_count) else {
            return;
        };
        let Some(qwen4_state) = request_decoder_state
            .family_state_mut::<crate::qwen4_exp::request_state::Qwen4ExpRequestState>(
        ) else {
            return;
        };
        qwen4_state.pending_ngram_read = None;
        if !qwen4_state.prefetched_ngram_buffers.is_empty()
            || qwen4_state.forward_token_ids.len() != expected_token_count
        {
            return;
        }
        let row_ids = ngram_table
            .hash_tables()
            .row_ids(&qwen4_state.ngram_context, &qwen4_state.forward_token_ids);
        match ngram_table.issue_rows_on_host(&row_ids, token_count) {
            Ok(pending_read) => qwen4_state.pending_ngram_read = Some(pending_read),
            Err(prefetch_error) => tracing::warn!(
                error = %prefetch_error,
                "failed to issue asynchronous n-gram prefetch; Layer 1 will read synchronously"
            ),
        }
    }

    /// Early post-tap `async_eval` is only sound when layers build lazily as a
    /// configured group without an open `InGraphRouteLookup` CPU-stream window
    /// (which borrows `astro_expert_cache` through a non-`Sync` `RefCell`),
    /// without `PromptLayer` per-layer memory pacing, and without a
    /// whole-pass measurement capture.
    fn allows_early_draft_tap_overlap(&self, submission: LayerSubmission) -> bool {
        submission == LayerSubmission::ConfiguredGroup
            && !self.in_graph_table_serving().is_serving_forward()
            && !self
                .optional_accelerators
                .tree_pass_built_whole_for_measurement
    }

    /// Flash-Next captures its single-stream attention hyper-connection output
    /// (`attention_read.block_input`) inside the layer; single-stream models
    /// capture the post-layer hidden states here.
    fn maybe_keep_single_stream_tap_rows(
        &self,
        layer_index: usize,
        rope_offset_tokens: i32,
        hidden_states: &MlxArray,
        submission: LayerSubmission,
    ) {
        if self.config.qwen4_exp_architecture().is_some() {
            return;
        }
        let capture = &self.paged_forward_missing_route_collector.draft_tap_capture;
        if self.allows_early_draft_tap_overlap(submission) {
            let _ = capture.keep_layer_rows_and_overlap_taps(
                &self.runtime,
                layer_index,
                rope_offset_tokens,
                hidden_states,
            );
        } else {
            capture.keep_layer_rows(
                &self.runtime,
                layer_index,
                rope_offset_tokens,
                hidden_states,
            );
        }
    }
    /// Runs one Flash-Next decoder layer with deferred end-of-layer write-back,
    /// materializing the write-back only at submission boundaries or the last layer.
    fn advance_flash_next_decoder_layer(
        &self,
        lane_state: crate::qwen3_5_text::model::lane_mixing_decoder_layer::FlashNextLaneState,
        forward_layer_weights: &crate::qwen3_5_text::model::forward_layer_weights::ForwardLayerWeights<'_>,
        flash_next: &crate::qwen4_exp::layer_weights::FlashNextLayerWeights,
        layer_index: usize,
        layer_group_submission: LayerGroupSubmission,
        step_context: &mut ForwardLayerStepContext<'_>,
    ) -> Result<
        crate::qwen3_5_text::model::lane_mixing_decoder_layer::FlashNextLaneState,
        TextExecutionError,
    > {
        let submission = forward_layer_weights.submission(layer_group_submission);
        let allow_early_tap_overlap = self.allows_early_draft_tap_overlap(submission);
        let (layer_model_state, qwen4_exp_state) =
            layer_and_qwen4_exp_state(step_context.request_decoder_state, layer_index)?;
        let deferred = self.forward_flash_next_decoder_layer_deferring_write_back(
            lane_state,
            crate::qwen3_5_text::model::lane_mixing_decoder_layer::FlashNextLayerStep {
                decoder_layer_weights: forward_layer_weights.decoder_layer_weights(),
                flash_next,
                layer_model_state,
                inputs:
                    crate::qwen3_5_text::model::lane_mixing_decoder_layer::LaneMixingLayerInputs {
                        token_count: step_context.forward_positions.token_count,
                        rope_offset_tokens: step_context.rope_offset_tokens,
                        layer_index,
                        paged_execution_mode: step_context.paged_execution_mode,
                        request_state: qwen4_exp_state,
                        boundary_checkpoint_collector: step_context
                            .boundary_checkpoint_collector
                            .as_deref_mut(),
                        allow_early_tap_overlap,
                    },
                performance_attribution: step_context.performance_attribution,
            },
        )?;
        let next_lane_state = if self.should_defer_flash_next_write_back(
            layer_index,
            layer_group_submission.decoder_layer_count,
        ) {
            crate::qwen3_5_text::model::lane_mixing_decoder_layer::FlashNextLaneState::PendingWriteBack(deferred)
        } else {
            let materialized =
                crate::qwen3_5_text::model::lane_mixing_decoder_layer::FlashNextLaneState::PendingWriteBack(
                    deferred,
                )
                .into_materialized(self)?;
            crate::qwen3_5_text::model::lane_mixing_decoder_layer::FlashNextLaneState::Materialized(
                materialized,
            )
        };
        if submission != LayerSubmission::ConfiguredGroup || layer_group_submission.is_due() {
            self.submit_completed_layer(
                forward_layer_weights,
                completed_layer_roots(
                    next_lane_state.primary_evaluation_root(),
                    next_lane_state.extra_evaluation_roots(),
                    layer_index,
                    step_context.request_decoder_state,
                    step_context.boundary_checkpoint_collector.as_deref(),
                ),
                &mut step_context.previous_layer_output,
                layer_group_submission,
                step_context.performance_attribution,
            )?;
        }
        Ok(next_lane_state)
    }

    fn submit_layer_output(
        &self,
        forward_layer_weights: &crate::qwen3_5_text::model::forward_layer_weights::ForwardLayerWeights<'_>,
        layer_output: &MlxArray,
        layer_index: usize,
        layer_group_submission: LayerGroupSubmission,
        step_context: &mut ForwardLayerStepContext<'_>,
    ) -> Result<(), TextExecutionError> {
        self.submit_completed_layer(
            forward_layer_weights,
            completed_layer_roots(
                layer_output,
                Vec::new(),
                layer_index,
                step_context.request_decoder_state,
                step_context.boundary_checkpoint_collector.as_deref(),
            ),
            &mut step_context.previous_layer_output,
            layer_group_submission,
            step_context.performance_attribution,
        )
    }

    fn advance_single_stream_decoder_layer(
        &self,
        lane_state: crate::qwen3_5_text::model::lane_mixing_decoder_layer::FlashNextLaneState,
        forward_layer_weights: &crate::qwen3_5_text::model::forward_layer_weights::ForwardLayerWeights<'_>,
        layer_index: usize,
        layer_group_submission: LayerGroupSubmission,
        step_context: &mut ForwardLayerStepContext<'_>,
    ) -> Result<
        crate::qwen3_5_text::model::lane_mixing_decoder_layer::FlashNextLaneState,
        TextExecutionError,
    > {
        let hidden_states = lane_state.into_materialized(self)?;
        let (layer_model_state, qwen4_exp_state) =
            layer_and_qwen4_exp_state(step_context.request_decoder_state, layer_index)?;
        let updated = self.forward_decoder_layer(
            &hidden_states,
            step_context.forward_positions.token_count,
            step_context.rope_offset_tokens,
            layer_index,
            forward_layer_weights.decoder_layer_weights(),
            layer_model_state,
            step_context.forward_positions.token_position_offsets,
            step_context.boundary_checkpoint_collector.as_deref_mut(),
            step_context.paged_execution_mode,
            qwen4_exp_state,
            step_context.performance_attribution,
        )?;
        let submission = forward_layer_weights.submission(layer_group_submission);
        self.maybe_keep_single_stream_tap_rows(
            layer_index,
            step_context.rope_offset_tokens,
            &updated,
            submission,
        );
        self.submit_layer_output(
            forward_layer_weights,
            &updated,
            layer_index,
            layer_group_submission,
            step_context,
        )?;
        Ok(
            crate::qwen3_5_text::model::lane_mixing_decoder_layer::FlashNextLaneState::Materialized(
                updated,
            ),
        )
    }

    /// Materializes the final decoder layer state and captures the optional
    /// Flash-Next final-mixer tap when requested by an active draft capture.
    fn finish_decoder_layers(
        &self,
        lane_state: super::lane_mixing_decoder_layer::FlashNextLaneState,
        decoder_layer_count: usize,
        rope_offset_tokens: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        let final_lanes = lane_state.into_materialized(self)?;
        self.maybe_keep_flash_next_final_tap_rows(
            decoder_layer_count,
            rope_offset_tokens,
            &final_lanes,
        )?;
        Ok(final_lanes)
    }

    /// Captures the post-final-layer single-stream `hc_mix` tap (`capture_id ==
    /// decoder_layer_count`) for Flash-Next / Qwen4 models when a drafter
    /// requests the final `hyper_connection_mixer` output. Skips the mixer
    /// entirely when no active capture asks for `decoder_layer_count`.
    fn maybe_keep_flash_next_final_tap_rows(
        &self,
        decoder_layer_count: usize,
        rope_offset_tokens: i32,
        final_lanes: &MlxArray,
    ) -> Result<(), TextExecutionError> {
        if self.config.qwen4_exp_architecture().is_none() {
            return Ok(());
        }
        let capture = &self.paged_forward_missing_route_collector.draft_tap_capture;
        if !capture.wants_layer(decoder_layer_count) {
            return Ok(());
        }
        let Some((effective_first_position, in_window_lanes)) =
            capture.slice_in_window_span_rows(&self.runtime, rope_offset_tokens, final_lanes)?
        else {
            return Ok(());
        };
        let mixed_final_lanes = self.flash_next().mix_final_lanes(&in_window_lanes)?;
        capture.keep_layer_rows(
            &self.runtime,
            decoder_layer_count,
            effective_first_position,
            &mixed_final_lanes,
        );
        Ok(())
    }

    /// Computes the post-final-layer `hc_mix` tap before the last decoder
    /// layer's span submission so it evaluates alongside `span_output` and lets
    /// the 4-lane `span_output` be freed immediately after the span finishes.
    /// Out-of-window spans skip `mix_final_lanes` completely; straddling spans
    /// slice only their trailing in-window rows before mixing (#3645).
    pub(in crate::qwen3_5_text::model) fn prepare_final_mixer_tap_for_span(
        &self,
        layer_index: usize,
        decoder_layer_count: usize,
        first_position: i32,
        span_output: &MlxArray,
    ) -> Result<Option<(i32, MlxArray)>, TextExecutionError> {
        let capture = &self.paged_forward_missing_route_collector.draft_tap_capture;
        if self.config.qwen4_exp_architecture().is_none()
            || layer_index + 1 != decoder_layer_count
            || !capture.wants_layer(decoder_layer_count)
        {
            return Ok(None);
        }
        let Some((effective_first_position, in_window_lanes)) =
            capture.slice_in_window_span_rows(&self.runtime, first_position, span_output)?
        else {
            return Ok(None);
        };
        let mixed = self.flash_next().mix_final_lanes(&in_window_lanes)?;
        Ok(Some((effective_first_position, mixed)))
    }

    /// Keeps either the single-stream layer output or the pre-evaluated
    /// Flash-Next final-mixer tap rows for a completed layer-major span.
    pub(in crate::qwen3_5_text::model) fn record_span_draft_taps(
        &self,
        layer_index: usize,
        decoder_layer_count: usize,
        first_position: i32,
        span_output: &MlxArray,
        pending_final_mixer_tap: Option<&(i32, MlxArray)>,
    ) {
        let capture = &self.paged_forward_missing_route_collector.draft_tap_capture;
        if self.config.qwen4_exp_architecture().is_none() {
            capture.keep_layer_rows(&self.runtime, layer_index, first_position, span_output);
        } else if let Some((tap_first_position, mixed_final_lanes)) = pending_final_mixer_tap {
            capture.keep_layer_rows(
                &self.runtime,
                decoder_layer_count,
                *tap_first_position,
                mixed_final_lanes,
            );
        }
    }
}

struct ForwardLayerStepContext<'step> {
    forward_positions: Qwen3_5ForwardPositions<'step>,
    rope_offset_tokens: i32,
    paged_execution_mode: Qwen3_5MoEPagedExecutionMode,
    request_decoder_state: &'step mut RequestDecoderStateStack,
    boundary_checkpoint_collector:
        Option<&'step mut AstroSsdPromptCacheBoundaryCheckpointCollector>,
    previous_layer_output: Option<MlxArray>,
    performance_attribution: &'step mut PerformanceAttribution,
}

impl Qwen3_5TargetForwardGraph for Qwen3_5Model {
    type ForwardMode = Qwen3_5MoEPagedExecutionMode;

    /// Runs every layer, reading a dense model's streamed layers and a sparse
    /// model's expert pages, and submits each finished layer itself.
    fn build_decoder_layers(
        &self,
        initial_hidden_states: MlxArray,
        forward_positions: Qwen3_5ForwardPositions<'_>,
        request_decoder_state: &mut RequestDecoderStateStack,
        boundary_checkpoint_collector: Option<&mut AstroSsdPromptCacheBoundaryCheckpointCollector>,
        paged_execution_mode: Qwen3_5MoEPagedExecutionMode,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        self.discard_previous_forward_leftovers();
        let rope_offset_tokens = forward_positions.rope_offset_tokens()?;
        let token_count = forward_positions.token_count;
        self.issue_forward_ngram_prefetch(token_count, request_decoder_state);
        let decoder_layer_count = self.config.layer_count() as usize;
        // A multi-token forward finishes each layer before the next
        // (`LayerSubmission::PromptLayer`), so the interval resolved here
        // only ever paces a one-token forward's command buffers.
        let pacing_token_count = self
            .paged_forward_missing_route_collector
            .pacing_token_count(token_count);
        let graph_submission_layer_interval =
            self.reply_graph_submission_layer_interval(pacing_token_count);
        let mut step_context = ForwardLayerStepContext {
            forward_positions,
            rope_offset_tokens,
            paged_execution_mode,
            request_decoder_state,
            boundary_checkpoint_collector,
            previous_layer_output: None,
            performance_attribution,
        };
        let mut lane_state =
            crate::qwen3_5_text::model::lane_mixing_decoder_layer::FlashNextLaneState::Materialized(
                initial_hidden_states,
            );
        for layer_index in 0..decoder_layer_count {
            let forward_layer_weights =
                self.forward_layer_weights_for_streaming_pass(layer_index)?;
            let layer_group_submission = LayerGroupSubmission {
                completed_layer_count: layer_index + 1,
                decoder_layer_count,
                graph_submission_layer_interval,
                forward_token_count: pacing_token_count,
            };
            lane_state = if let Some(flash_next) =
                crate::qwen4_exp::layer_weights::flash_next_layer_weights(
                    forward_layer_weights.decoder_layer_weights(),
                ) {
                self.advance_flash_next_decoder_layer(
                    lane_state,
                    &forward_layer_weights,
                    flash_next,
                    layer_index,
                    layer_group_submission,
                    &mut step_context,
                )?
            } else {
                self.advance_single_stream_decoder_layer(
                    lane_state,
                    &forward_layer_weights,
                    layer_index,
                    layer_group_submission,
                    &mut step_context,
                )?
            };
            if pacing_token_count > 1
                && matches!(
                    paged_execution_mode,
                    Qwen3_5MoEPagedExecutionMode::ProductionDefault
                )
            {
                self.read_next_chunk_layer_ahead(
                    layer_index,
                    token_count,
                    step_context.performance_attribution,
                );
            }
        }
        self.discard_prefill_complete_layer_prefetch();
        self.finish_decoder_layers(
            lane_state,
            decoder_layer_count,
            step_context.rope_offset_tokens,
        )
    }
}

/// The arrays one completed layer leaves to evaluate: its output, plus the
/// convolution state and `astro_ssd_prompt_cache` boundary snapshots it does
/// not reach.
fn completed_layer_roots<'layer>(
    layer_output: &'layer MlxArray,
    extra_layer_outputs: Vec<&'layer MlxArray>,
    layer_index: usize,
    request_decoder_state: &'layer RequestDecoderStateStack,
    boundary_checkpoint_collector: Option<&'layer AstroSsdPromptCacheBoundaryCheckpointCollector>,
) -> CompletedLayerRoots<'layer> {
    CompletedLayerRoots {
        layer_output,
        extra_layer_outputs,
        convolution_state: request_decoder_state
            .layer(layer_index)
            .and_then(AstroDecoderStateCacheState::convolution_state_array),
        boundary_checkpoint_states: boundary_checkpoint_collector
            .map(|collector| collector.layer_evaluation_arrays(layer_index))
            .unwrap_or_default(),
    }
}
