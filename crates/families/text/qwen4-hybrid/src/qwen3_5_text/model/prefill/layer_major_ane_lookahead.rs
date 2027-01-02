//! Zero-bubble Cross-Span and Cross-Layer `100%` `Attention-IN` lookahead
//! paired with back-to-back `CB1 -> CB2` Metal command-queue pipelining for
//! Qwen4 layer-major prompt prefill.
//!
//! Why `CB1` must NOT be evaluated synchronously before `Routed MoE` builds its
//! MLX graph:
//! Calling blocking `evaluate_arrays(&cb1_roots)` before constructing and
//! `async_eval`-ing `Routed MoE` (`CB2`) drains the GPU command queue to zero
//! on every layer, idling the GPU for ~3–5 ms per layer while the host wakes,
//! dispatches ANE, builds the MoE routing/expert graph, and encodes a new Metal
//! command buffer.
//!
//! Instead:
//! 1. Right after `(layer_index, span_index)` builds its attention + FFN HC
//!    read (`CB1`), we prepare BOTH `(layer_index, span_index)`'s FP16
//!    `Shared Expert` tiles AND `(next_layer_index, next_span_index)`'s
//!    zero-padded `100%` `PreScaledW8A8` `Attention-IN` tiles, and flush all
//!    `CB1` roots via **non-blocking** `async_eval_arrays`.
//! 2. While the GPU executes `CB1`, the host immediately constructs `(layer_index,
//!    span_index)`'s `Routed MoE` graph and calls `async_eval_arrays(&[&sparse_expert_output])`
//!    (`CB2`), queuing `CB2` directly behind `CB1` in Metal with `0.00 us` gap.
//! 3. With `CB2` already queued in Metal, [`QueuedPreMoeBatch::evaluate_cb1_and_dispatch`]
//!    waits only for `CB1` (so the GPU transitions straight into `CB2` without
//!    host latency) and dispatches Ticket 0 (`Shared Expert`) followed by
//!    Ticket 1 (`100%` Lookahead `Attention-IN`) onto the background ANE
//!    workers. Both finish inside `Routed MoE`'s GPU window.

use std::cell::RefCell;
use std::rc::Rc;
use std::time::Instant;

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_core::model::attention::attention_in_engine::{
    FullAttentionInOverlapRequest, PreparedLinearOutputGateTiles, slice_or_pad_ane_tiles,
};
use crate::qwen3_5_core::model::attention::mixer_out_engine::{
    InFlightAneOverlapJob, PendingAneOverlapOutput,
};
use crate::qwen3_5_core::model::gated_delta_layers::gated_delta_ane_prefill::{
    PendingAneOverlapPlan, PendingAneOverlapStage, handle_ane_prefill_error,
};
use crate::qwen3_5_core::model::loading::optional_accelerators::QueuedPreMoeAneDispatch;
use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5DecoderLayerWeights;
use crate::qwen3_5_text::Qwen4ExpModelBaseExt as _;
use crate::qwen3_5_text::model::Qwen3_5Model;
use crate::qwen3_5_text::model::held_prompt_expert_layer::ExpertPagesInHandBytes;
use crate::qwen3_5_text::model::lane_mixing_decoder_layer::{
    FlashNextLaneState, LaneMixingLayerInputs,
};
use crate::qwen3_5_text::model::layer_major_prefill::LayerMajorSpan;
use crate::qwen3_5_text::model::layer_major_span_state::SpanState;
use crate::qwen3_5_text::{
    PerformanceAttribution, Qwen3_5MoEPagedExecutionMode, RequestDecoderStateStack,
};
use crate::qwen4_exp::hyper_connection::LaneRead;
use crate::qwen4_exp::layer_weights::{FlashNextLayerWeights, flash_next_layer_weights};
use crate::qwen4_exp::request_state::Qwen4ExpRequestState;

/// Pre-dispatched `100%` `Attention-IN` ANE job and hyper-connection `LaneRead`
/// prepared during the previous span's `Routed MoE`.
pub(in crate::qwen3_5_text::model) struct PreDispatchedSpanAttentionIn {
    pub layer_index: usize,
    pub span_index: usize,
    pub attention_read: LaneRead,
    pub in_flight: InFlightAneOverlapJob,
}

/// Identifies the next `(layer_index, span_index)` whose `Attention-IN` can be
/// pre-computed on ANE behind `(current_layer, current_span)`'s `Routed MoE`.
#[must_use]
pub(in crate::qwen3_5_text::model) const fn next_lookahead_span_target(
    current_layer: usize,
    decoder_layer_count: usize,
    current_span: usize,
    first_span_index: usize,
    span_count: usize,
) -> Option<(usize, usize)> {
    if current_span + 1 < span_count {
        return Some((current_layer, current_span + 1));
    }
    if span_count >= 2 && first_span_index == 0 && current_layer + 1 < decoder_layer_count {
        return Some((current_layer + 1, 0));
    }
    None
}

struct PreparedLookaheadAttentionIn {
    target_layer: usize,
    target_span: usize,
    attention_read: LaneRead,
    prepared_tiles: Box<dyn PreparedLinearOutputGateTiles>,
    offloaded_tokens: i32,
    token_count: i32,
    is_fail_closed: bool,
}

#[derive(Default)]
struct CompletedPreMoeOutcome {
    cb1_evaluated: bool,
    dispatched_lookahead: Option<PreDispatchedSpanAttentionIn>,
}

struct QueuedPreMoeBatch {
    layer_index: usize,
    ffn_block_input: MlxArray,
    shared_expert_plan: Option<PendingAneOverlapPlan>,
    lookahead: Option<PreparedLookaheadAttentionIn>,
    outcome_slot: Rc<RefCell<CompletedPreMoeOutcome>>,
}

impl std::fmt::Debug for QueuedPreMoeBatch {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("QueuedPreMoeBatch")
            .field("layer_index", &self.layer_index)
            .field("has_shared_expert", &self.shared_expert_plan.is_some())
            .field("has_lookahead", &self.lookahead.is_some())
            .finish()
    }
}

impl QueuedPreMoeAneDispatch for QueuedPreMoeBatch {
    fn layer_index(&self) -> usize {
        self.layer_index
    }

    fn shared_expert_metadata(&self) -> Option<(i32, i32, bool)> {
        self.shared_expert_plan
            .as_ref()
            .map(|plan| (plan.offloaded_tokens, plan.token_count, plan.is_fail_closed))
    }

    fn evaluate_cb1_and_dispatch(
        self: Box<Self>,
        runtime: &MlxRuntime,
    ) -> Result<Option<Box<dyn PendingAneOverlapOutput>>, String> {
        let mut eval_roots: Vec<&MlxArray> = Vec::with_capacity(6);
        eval_roots.push(&self.ffn_block_input);
        if let Some(plan) = self.shared_expert_plan.as_ref()
            && let PendingAneOverlapStage::Prepared(prepared) = &plan.stage
        {
            prepared.append_evaluation_arrays(&mut eval_roots);
        }
        if let Some(next) = self.lookahead.as_ref() {
            eval_roots.push(&next.attention_read.block_input);
            next.prepared_tiles
                .append_evaluation_arrays(&mut eval_roots);
        }
        let eval_started = Instant::now();
        runtime
            .evaluate_arrays(&eval_roots)
            .map_err(|error| error.to_string())?;
        let cb1_wait_us = u64::try_from(eval_started.elapsed().as_micros()).unwrap_or(u64::MAX);
        self.outcome_slot.borrow_mut().cb1_evaluated = true;

        // Dispatch Ticket 0 (`Shared Expert` for the current span) FIRST so it
        // completes in ~1.7-3.4 ms ahead of Ticket 1 (`Lookahead Attention-IN`).
        let se_pending = match self.shared_expert_plan {
            Some(PendingAneOverlapPlan {
                stage: PendingAneOverlapStage::Prepared(prepared),
                ..
            }) => Some(prepared.dispatch_evaluated_tiles(cb1_wait_us)?),
            _ => None,
        };

        // Dispatch Ticket 1 (`100%` Lookahead `Attention-IN` for the upcoming
        // span) SECOND while the GPU is already executing `CB2` (`Routed MoE`).
        if let Some(next) = self.lookahead {
            match next.prepared_tiles.dispatch_evaluated_tiles(0) {
                Ok(pending) => {
                    self.outcome_slot.borrow_mut().dispatched_lookahead =
                        Some(PreDispatchedSpanAttentionIn {
                            layer_index: next.target_layer,
                            span_index: next.target_span,
                            attention_read: next.attention_read,
                            in_flight: InFlightAneOverlapJob {
                                pending,
                                offloaded_tokens: next.offloaded_tokens,
                                token_count: next.token_count,
                                is_fail_closed: next.is_fail_closed,
                            },
                        });
                }
                Err(error) if next.is_fail_closed => {
                    return Err(format!(
                        "fail-closed ANE lookahead Attention-IN dispatch failed at layer {}: {error}",
                        next.target_layer
                    ));
                }
                Err(error) => {
                    tracing::warn!(
                        layer_index = next.target_layer,
                        %error,
                        "ANE lookahead Attention-IN dispatch failed; upcoming span will run on GPU"
                    );
                }
            }
        }
        Ok(se_pending)
    }
}

#[derive(Clone, Copy)]
pub(in crate::qwen3_5_text::model) struct SpanPassContext<'a> {
    pub layer_index: usize,
    pub starting_position_tokens: u32,
    pub span_index: usize,
    pub first_span_index: usize,
    pub span_count: usize,
    pub decoder_layer_weights: &'a Qwen3_5DecoderLayerWeights,
}

impl Qwen3_5Model {
    /// Executes `(ctx.layer_index, ctx.span_index)` through attention,
    /// zero-bubble non-blocking `CB1` flush, immediate `CB2` (`Routed MoE`)
    /// enqueue, and dual-ticket ANE dispatch (`Shared Expert` + next-span
    /// `100%` `Attention-IN` lookahead).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen3_5_text::model) fn run_layer_major_span_with_ane_pipeline(
        &self,
        ctx: SpanPassContext<'_>,
        spans: &[LayerMajorSpan],
        span_states: &mut [SpanState],
        pre_dispatched_attention_in: &mut Option<PreDispatchedSpanAttentionIn>,
        previous_layer_output: &mut Option<MlxArray>,
        request_decoder_state: &mut RequestDecoderStateStack,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<FlashNextLaneState, TextExecutionError> {
        let span = &spans[ctx.span_index];
        let token_count = i32::try_from(span.token_count()).unwrap_or(i32::MAX);
        let rope_offset_tokens =
            i32::try_from(u64::from(ctx.starting_position_tokens) + span.start_token as u64)
                .map_err(|_| TextExecutionError::InvalidInput {
                    description: "a layer-major span starts beyond the MLX int32 range",
                })?;

        let matching_pre_dispatched = match pre_dispatched_attention_in.take() {
            Some(pre) if pre.layer_index == ctx.layer_index && pre.span_index == ctx.span_index => {
                Some((pre.attention_read, pre.in_flight))
            }
            _ => None,
        };
        let Some(flash_next) = flash_next_layer_weights(ctx.decoder_layer_weights) else {
            return self.run_non_flash_next_layer_major_span(
                ctx,
                token_count,
                rope_offset_tokens,
                &mut span_states[ctx.span_index],
                request_decoder_state,
                performance_attribution,
            );
        };

        let had_pre_dispatched = matching_pre_dispatched.is_some();
        let feed_forward_read = self.prepare_layer_major_flash_next_span_feed_forward(
            ctx,
            token_count,
            rope_offset_tokens,
            flash_next,
            matching_pre_dispatched,
            &mut span_states[ctx.span_index],
            request_decoder_state,
            performance_attribution,
        )?;
        if !had_pre_dispatched
            && self
                .optional_accelerators
                .attention_in_engine
                .as_ref()
                .is_some_and(|e| e.handles_async_full_attention_in(ctx.layer_index, token_count))
        {
            *previous_layer_output = None;
        }

        let decoder_layer_count = self.config.layer_count() as usize;
        let next_lookahead = next_lookahead_span_target(
            ctx.layer_index,
            decoder_layer_count,
            ctx.span_index,
            ctx.first_span_index,
            ctx.span_count,
        )
        .map(|(target_layer, target_span)| {
            self.try_prepare_lookahead_attention_in(target_layer, target_span, spans, span_states)
        })
        .transpose()?
        .flatten();
        let outcome_slot = self.queue_zero_bubble_pre_moe_cb1_flush(
            ctx.layer_index,
            &feed_forward_read,
            next_lookahead,
        )?;
        self.finish_layer_major_flash_next_feed_forward(
            ctx,
            token_count,
            decoder_layer_count,
            feed_forward_read,
            outcome_slot,
            pre_dispatched_attention_in,
            previous_layer_output,
            performance_attribution,
        )
    }

    fn take_span_input_and_layer_states<'a>(
        &self,
        layer_index: usize,
        span_state: &mut SpanState,
        request_decoder_state: &'a mut RequestDecoderStateStack,
    ) -> Result<
        (
            FlashNextLaneState,
            &'a mut engine_core::AstroDecoderStateCacheState,
            Option<&'a mut Qwen4ExpRequestState>,
        ),
        TextExecutionError,
    > {
        let span_input = span_state
            .lane_state
            .take()
            .ok_or(TextExecutionError::InvalidInput {
                description: "a layer-major span lost its hidden states",
            })?;
        let (layer_model_state, qwen4_exp_state) = self.flash_next().layer_states_for_tokens(
            request_decoder_state,
            layer_index,
            &span_state.token_ids,
        )?;
        Ok((span_input, layer_model_state, qwen4_exp_state))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_non_flash_next_layer_major_span(
        &self,
        ctx: SpanPassContext<'_>,
        token_count: i32,
        rope_offset_tokens: i32,
        span_state: &mut SpanState,
        request_decoder_state: &mut RequestDecoderStateStack,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<FlashNextLaneState, TextExecutionError> {
        let (span_input, layer_model_state, qwen4_exp_state) = self
            .take_span_input_and_layer_states(ctx.layer_index, span_state, request_decoder_state)?;
        self.forward_layer_major_span_lane_state(
            span_input,
            token_count,
            rope_offset_tokens,
            ctx.layer_index,
            ctx.decoder_layer_weights,
            layer_model_state,
            qwen4_exp_state,
            span_state.collector.as_mut(),
            performance_attribution,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_layer_major_flash_next_span_feed_forward(
        &self,
        ctx: SpanPassContext<'_>,
        token_count: i32,
        rope_offset_tokens: i32,
        flash_next: &FlashNextLayerWeights,
        matching_pre_dispatched: Option<(LaneRead, InFlightAneOverlapJob)>,
        span_state: &mut SpanState,
        request_decoder_state: &mut RequestDecoderStateStack,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<LaneRead, TextExecutionError> {
        let (span_input, layer_model_state, qwen4_exp_state) = self
            .take_span_input_and_layer_states(ctx.layer_index, span_state, request_decoder_state)?;
        self.prepare_flash_next_feed_forward_read_with_pre_dispatched_attention(
            span_input,
            matching_pre_dispatched,
            ctx.decoder_layer_weights,
            flash_next,
            layer_model_state,
            LaneMixingLayerInputs {
                token_count,
                rope_offset_tokens,
                layer_index: ctx.layer_index,
                paged_execution_mode: Qwen3_5MoEPagedExecutionMode::ProductionDefault,
                request_state: qwen4_exp_state,
                boundary_checkpoint_collector: span_state.collector.as_mut(),
                allow_early_tap_overlap: false,
            },
            performance_attribution,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_layer_major_flash_next_feed_forward(
        &self,
        ctx: SpanPassContext<'_>,
        token_count: i32,
        decoder_layer_count: usize,
        feed_forward_read: LaneRead,
        outcome_slot: Option<Rc<RefCell<CompletedPreMoeOutcome>>>,
        pre_dispatched_attention_in: &mut Option<PreDispatchedSpanAttentionIn>,
        previous_layer_output: &mut Option<MlxArray>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<FlashNextLaneState, TextExecutionError> {
        let forward_result = self.forward_flash_next_layer_feed_forward_deferring_write_back(
            feed_forward_read,
            ctx.decoder_layer_weights,
            ctx.layer_index,
            token_count,
            Qwen3_5MoEPagedExecutionMode::ProductionDefault,
            performance_attribution,
        );
        // Always drain any unconsumed batch (e.g. when `Shared Expert` is not
        // attached in `AttentionIN`-only mode, or on early MoE error).
        let unconsumed_batch = self
            .optional_accelerators
            .queued_pre_moe_ane_dispatch
            .borrow_mut()
            .take();
        let deferred = forward_result?;
        if let Some(batch) = unconsumed_batch {
            self.runtime.async_eval_arrays(&[&deferred.block_output])?;
            if let Err(error) = batch.evaluate_cb1_and_dispatch(&self.runtime) {
                return Err(TextExecutionError::TextModelForward { description: error });
            }
        }
        if let Some(slot) = outcome_slot {
            let mut outcome = slot.borrow_mut();
            if outcome.cb1_evaluated {
                *previous_layer_output = None;
            }
            if let Some(dispatched) = outcome.dispatched_lookahead.take() {
                *pre_dispatched_attention_in = Some(dispatched);
            }
        }
        let pending = FlashNextLaneState::PendingWriteBack(deferred);
        if self.should_defer_flash_next_write_back(ctx.layer_index, decoder_layer_count) {
            Ok(pending)
        } else {
            Ok(FlashNextLaneState::Materialized(
                pending.into_materialized(self)?,
            ))
        }
    }

    /// Defers resident layer-`L` route demand recording across Cross-Layer ANE
    /// Lookahead handoffs so the Metal command queue is not drained at the end
    /// of layer `L`; flushes immediately when experts are streamed or no
    /// cross-layer lookahead is in flight.
    pub(super) fn finish_completed_layer_routes(
        &self,
        pages_in_hand: ExpertPagesInHandBytes,
        layer_major_prefill_run: &mut super::layer_major_prefill_run::LayerMajorPrefillRun,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(), TextExecutionError> {
        let can_pipeline_across_layer_boundary = pages_in_hand.held_bytes == 0
            && pages_in_hand.read_ahead_bytes == 0
            && pages_in_hand.operation_local_streamed_bytes == 0
            && layer_major_prefill_run
                .pre_dispatched_attention_in
                .is_some();
        if can_pipeline_across_layer_boundary {
            let layer_routes = self
                .deferred_expert_demand
                .borrow_mut()
                .take_pending_layer_routes();
            layer_major_prefill_run
                .deferred_previous_layer_routes
                .extend(layer_routes);
        } else {
            self.record_finished_expert_layer_routes(
                &mut layer_major_prefill_run.previous_layer_output,
                performance_attribution,
            )?;
            let prior_routes =
                std::mem::take(&mut layer_major_prefill_run.deferred_previous_layer_routes);
            self.record_pending_layer_routes(prior_routes, performance_attribution);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen3_5_text::model) fn resolve_attention_read_for_layer(
        &self,
        lane_state: FlashNextLaneState,
        pre_dispatched_attention: Option<(LaneRead, InFlightAneOverlapJob)>,
        decoder_layer_weights: &Qwen3_5DecoderLayerWeights,
        flash_next: &FlashNextLayerWeights,
        request_state: &mut Qwen4ExpRequestState,
        architecture: &crate::qwen3_5_core::configuration::Qwen4ExpArchitecture,
        inputs: &mut LaneMixingLayerInputs<'_>,
    ) -> Result<(LaneRead, Option<InFlightAneOverlapJob>), TextExecutionError> {
        if let Some((pre_read, in_flight_job)) = pre_dispatched_attention {
            return Ok((pre_read, Some(in_flight_job)));
        }
        let attention_ane_spec = self
            .optional_accelerators
            .attention_in_engine
            .as_deref()
            .and_then(|engine| {
                engine
                    .async_full_attention_in_tile_emission_spec(
                        inputs.layer_index,
                        inputs.token_count,
                    )
                    .or_else(|| {
                        engine.async_linear_gate_tile_emission_spec(
                            inputs.layer_index,
                            inputs.token_count,
                        )
                    })
            });
        let read = self.read_attention_lanes_for_layer(
            lane_state,
            decoder_layer_weights,
            flash_next,
            request_state,
            architecture,
            inputs.boundary_checkpoint_collector.as_deref_mut(),
            attention_ane_spec,
        )?;
        Ok((read, None))
    }

    fn try_prepare_lookahead_attention_in(
        &self,
        target_layer: usize,
        target_span: usize,
        spans: &[LayerMajorSpan],
        span_states: &[SpanState],
    ) -> Result<Option<PreparedLookaheadAttentionIn>, TextExecutionError> {
        let Some(attn_engine) = self.optional_accelerators.attention_in_engine.as_deref() else {
            return Ok(None);
        };
        let target_token_count = i32::try_from(spans[target_span].token_count()).unwrap_or(0);
        if !attn_engine.handles_async_full_attention_in(target_layer, target_token_count) {
            return Ok(None);
        }
        let Some(architecture) = self.config.qwen4_exp_architecture() else {
            return Ok(None);
        };
        let Some(target_weights) = self.weights.decoder_layer_weights.get(target_layer) else {
            return Ok(None);
        };
        let Some(target_flash_next) = flash_next_layer_weights(target_weights) else {
            return Ok(None);
        };
        if target_flash_next.ngram_layer.is_some() {
            return Ok(None);
        }
        let Some(retained_lane_state) = span_states[target_span]
            .lane_state
            .as_ref()
            .map(FlashNextLaneState::retained)
            .transpose()?
        else {
            return Ok(None);
        };
        let ane_spec = attn_engine
            .async_full_attention_in_tile_emission_spec(target_layer, target_token_count);
        let attention_read = retained_lane_state.read_lanes_for_block(
            self,
            &target_weights.input_normalization_weight,
            &target_flash_next.lane_connections.attention,
            &architecture,
            ane_spec,
        )?;
        let Some((tile_count, offloaded_tokens, ane_input)) =
            slice_or_pad_ane_tiles(&attention_read.block_input, attn_engine.tile_token_count())?
        else {
            return Ok(None);
        };
        let expected_output_channels =
            self.expected_attention_in_output_channels(&target_weights.attention_weights);
        let is_fail_closed = attn_engine.is_fail_closed();
        let prepared_tiles =
            match attn_engine.prepare_async_full_attention_in(FullAttentionInOverlapRequest {
                runtime: &self.runtime,
                layer_index: target_layer,
                hidden_states: &ane_input,
                tile_count,
                expected_output_channels,
                pre_prepared_tiles: attention_read.pre_prepared_ane_tiles.as_ref(),
                should_flush_cb1: false,
            }) {
                Ok(prepared) => prepared,
                Err(error) => {
                    handle_ane_prefill_error(
                        "ANE lookahead Attention-IN prepare",
                        target_layer,
                        is_fail_closed,
                        &error,
                    )?;
                    return Ok(None);
                }
            };
        Ok(Some(PreparedLookaheadAttentionIn {
            target_layer,
            target_span,
            attention_read,
            prepared_tiles,
            offloaded_tokens,
            token_count: target_token_count,
            is_fail_closed,
        }))
    }

    fn queue_zero_bubble_pre_moe_cb1_flush(
        &self,
        layer_index: usize,
        feed_forward_read: &LaneRead,
        lookahead: Option<PreparedLookaheadAttentionIn>,
    ) -> Result<Option<Rc<RefCell<CompletedPreMoeOutcome>>>, TextExecutionError> {
        let se_plan = self.try_prepare_shared_expert_overlap_with_flush_choice(
            layer_index,
            &feed_forward_read.block_input,
            feed_forward_read.pre_prepared_ane_tiles.as_ref(),
            false,
        )?;
        if se_plan.is_none() && lookahead.is_none() {
            return Ok(None);
        }

        let mut cb1_eval_roots: Vec<&MlxArray> = Vec::with_capacity(6);
        cb1_eval_roots.push(&feed_forward_read.block_input);
        if let Some(plan) = se_plan.as_ref()
            && let PendingAneOverlapStage::Prepared(prepared) = &plan.stage
        {
            prepared.append_evaluation_arrays(&mut cb1_eval_roots);
        }
        if let Some(next) = lookahead.as_ref() {
            cb1_eval_roots.push(&next.attention_read.block_input);
            next.prepared_tiles
                .append_evaluation_arrays(&mut cb1_eval_roots);
        }
        // Flush `CB1` non-blocking right now so the GPU executes `Attention +
        // Mixer-OUT + FFN HC Norm + Lookahead tile prep` while the CPU builds
        // `Routed MoE` (`CB2`).
        self.runtime.async_eval_arrays(&cb1_eval_roots)?;

        let outcome_slot = Rc::new(RefCell::new(CompletedPreMoeOutcome::default()));
        let batch = QueuedPreMoeBatch {
            layer_index,
            ffn_block_input: feed_forward_read.block_input.retain()?,
            shared_expert_plan: se_plan,
            lookahead,
            outcome_slot: Rc::clone(&outcome_slot),
        };
        *self
            .optional_accelerators
            .queued_pre_moe_ane_dispatch
            .borrow_mut() = Some(Box::new(batch));
        Ok(Some(outcome_slot))
    }
}

#[cfg(test)]
mod tests {
    use super::next_lookahead_span_target;

    #[test]
    fn should_select_intra_layer_and_cross_layer_lookahead_targets_accurately() {
        assert_eq!(next_lookahead_span_target(0, 40, 0, 0, 1), None);

        assert_eq!(next_lookahead_span_target(5, 40, 0, 0, 3), Some((5, 1)));
        assert_eq!(next_lookahead_span_target(5, 40, 1, 0, 3), Some((5, 2)));
        assert_eq!(next_lookahead_span_target(5, 40, 2, 0, 3), Some((6, 0)));
        assert_eq!(next_lookahead_span_target(39, 40, 2, 0, 3), None);

        assert_eq!(next_lookahead_span_target(5, 40, 2, 1, 3), None);
    }
}
