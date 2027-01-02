//! Reading a prompt one layer at a time: each decoder layer runs over
//! every span of the prompt before the next layer (issues #1985 and #2221).
//!
//! A layer read from storage is then read once for the whole prompt, not
//! once per span. The spans are cut at the configured size and at the
//! `astro_ssd_prompt_cache` boundaries, with the same checkpoints a span-by-span
//! forward would leave, and only the loop order differs: one layer runs
//! over every span, then the next is read. Within a layer each span still
//! sees the previous span's state, and across layers each span sees its
//! own input, so every kernel runs on the same tokens with the same inputs
//! and the result is bit-identical to running each span through all the
//! layers in turn, which the parity contracts hold it to.

use mlx_bridge::MlxArray;

use crate::qwen3_5_text::model::Qwen3_5Model;
use crate::qwen3_5_text::model::forward_layer_weights::ForwardLayerWeights;
use crate::qwen3_5_text::model::lane_mixing_decoder_layer::FlashNextLaneState;
pub use crate::qwen3_5_text::model::layer_major_prefill_run::LayerMajorPrefillRun;
use crate::qwen3_5_text::model::layer_major_prefill_run::{
    decoder_hidden_state_width, even_layer_major_spans, rewind_to_failed_span,
    validate_layer_major_spans,
};
use crate::qwen3_5_text::model::layer_major_span_redo::UnconfirmedSpans;
use crate::qwen3_5_text::model::layer_major_span_state::{
    SpanState, completed_checkpoints, layer_snapshot_arrays, record_end_state_snapshot,
    record_qwen4_end_state_snapshot,
};
use crate::qwen3_5_text::model::layer_submission::{CompletedLayerRoots, LayerGroupSubmission};
use crate::qwen3_5_text::{
    AstroDecoderStateCacheState, PerformanceAttribution, RequestDecoderStateStack,
};
use text_generation::AstroSsdPromptCacheBoundaryCheckpoint;
use text_generation::execution_error::TextExecutionError;

/// One span of a layer-major prefill: the tokens one chunk would have run.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LayerMajorSpan {
    /// Start, relative to the first span.
    pub start_token: usize,
    /// Exclusive end, relative to the first span.
    pub end_token: usize,
    /// `astro_ssd_prompt_cache` boundaries strictly inside the span, relative to its
    /// start, captured the way a chunk captures them.
    pub interior_boundary_tokens: Vec<usize>,
    /// Whether the span ends on an astro SSD prompt cache boundary short of the last
    /// span; a chunk publishes that boundary from its final state.
    pub ends_at_inner_boundary: bool,
}

impl LayerMajorSpan {
    pub(in crate::qwen3_5_text::model) const fn token_count(&self) -> usize {
        self.end_token - self.start_token
    }
}

/// The shape of a layer-major prefill's astro SSD prompt cache checkpoints: how many
/// tensors each holds, and the block size boundaries fall on.
#[derive(Clone, Copy, Debug)]
pub struct LayerMajorCheckpointContract {
    pub boundary_tensor_count: usize,
    pub block_token_count: usize,
}

/// The spans one layer-major prefill runs and what it must leave behind.
#[derive(Clone, Copy)]
pub struct LayerMajorPrefillRequest<'spans> {
    pub spans: &'spans [LayerMajorSpan],
    /// The astro SSD prompt cache contract when this request captures checkpoints.
    pub checkpoint_contract: Option<LayerMajorCheckpointContract>,
    /// Whether the last span ends the prompt, so its logits seed the first
    /// generated token.
    pub should_materialize_logits: bool,
    /// The request's images, when it has any.
    pub visual_inputs: Option<LayerMajorVisualInputs<'spans>>,
}

/// The projected image embeddings a prompt's image-pad tokens stand for.
#[derive(Clone, Copy)]
pub struct LayerMajorVisualInputs<'request> {
    pub visual_embeddings: &'request MlxArray,
    /// Embedding rows earlier forwards of this request already consumed.
    pub consumed_visual_embedding_count: usize,
    pub image_pad_token_id: u32,
}

/// What a layer-major prefill leaves for the engine.
pub struct LayerMajorPrefillOutcome {
    /// Image embedding rows the prompt's spans consumed.
    pub consumed_visual_embedding_count: usize,
    /// Float32 logits of the last token when the caller asked for them.
    pub final_logits: Option<MlxArray>,
    /// Checkpoints at boundaries before the last span's end, in order, with
    /// positions relative to the first span.
    pub boundary_checkpoints: Vec<AstroSsdPromptCacheBoundaryCheckpoint>,
}

/// Bytes per element of the widest floating activation MLX produces, used
/// only if the model's own hidden-state dtype cannot be read.
const WIDEST_ACTIVATION_ELEMENT_BYTES: usize = 4;

impl Qwen3_5Model {
    /// Bytes one token's hidden state occupies between decoder layers, read
    /// from the shape and dtype of a one-token array, which MLX sizes
    /// without allocating it.
    #[doc(hidden)]
    pub fn hidden_state_bytes_per_token(&self) -> usize {
        let hidden_width = decoder_hidden_state_width(&self.config);
        crate::qwen3_5_core::model::bound_weight_dtype_flow::embedded_hidden_state_dtype(
            &self.weights,
        )
        .ok()
        .and_then(|hidden_state_dtype| {
            self.runtime
                .zeros(&[1, 1, hidden_width as i32], hidden_state_dtype)
                .ok()
        })
        .map_or(
            hidden_width.saturating_mul(WIDEST_ACTIVATION_ELEMENT_BYTES),
            |one_token_hidden_state| one_token_hidden_state.byte_count(),
        )
    }

    /// Runs `token_ids` from `starting_position_tokens` through every decoder
    /// layer, one layer over all `spans` at a time.
    pub fn prefill_layer_major(
        &self,
        token_ids: &[u32],
        starting_position_tokens: u32,
        layer_major_prefill_request: LayerMajorPrefillRequest<'_>,
        request_decoder_state: &mut RequestDecoderStateStack,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<LayerMajorPrefillOutcome, TextExecutionError> {
        let mut layer_major_prefill_run = self.begin_layer_major_prefill(
            token_ids,
            starting_position_tokens,
            layer_major_prefill_request,
        )?;
        let prefill_outcome = loop {
            match self.advance_layer_major_prefill(
                &mut layer_major_prefill_run,
                request_decoder_state,
                performance_attribution,
            ) {
                Ok(Some(layer_major_prefill_outcome)) => break Ok(layer_major_prefill_outcome),
                Ok(None) => {}
                Err(execution_error) => break Err(execution_error),
            }
        };
        self.govern_layer_major_prefill_workspace_end();
        prefill_outcome
    }

    /// Embeds the spans and leaves the prefill ready to run its first layer.
    ///
    /// The prefill then advances one layer per call, so whoever drives it
    /// can report progress and stop between layers.
    pub fn begin_layer_major_prefill(
        &self,
        token_ids: &[u32],
        starting_position_tokens: u32,
        layer_major_prefill_request: LayerMajorPrefillRequest<'_>,
    ) -> Result<LayerMajorPrefillRun, TextExecutionError> {
        let LayerMajorPrefillRequest {
            spans,
            checkpoint_contract,
            should_materialize_logits,
            visual_inputs,
        } = layer_major_prefill_request;
        validate_layer_major_spans(token_ids.len(), spans)?;
        self.discard_expert_state_of_an_unfinished_prompt();
        self.reserve_layer_major_prefill_workspace(spans, checkpoint_contract.is_some());
        let (span_states, consumed_visual_embedding_count) = match self.embed_layer_major_spans(
            token_ids,
            spans,
            checkpoint_contract,
            visual_inputs,
        ) {
            Ok(embedded) => embedded,
            Err(embed_error) => {
                self.govern_layer_major_prefill_workspace_end();
                return Err(embed_error);
            }
        };
        self.begin_prompt_layer_measurement();
        Ok(LayerMajorPrefillRun {
            spans: spans.to_vec(),
            checkpoint_contract,
            should_materialize_logits,
            starting_position_tokens,
            span_states,
            consumed_visual_embedding_count,
            previous_layer_output: None,
            completed_layer_count: 0,
            next_span_index: 0,
            unconfirmed_spans: UnconfirmedSpans::default(),
            is_rewound_to_failed_span: false,
            span_to_fail_once: None,
            ngram_prefetch: None,
            pre_dispatched_attention_in: None,
            deferred_previous_layer_routes: Vec::new(),
        })
    }

    /// Runs the next layer over every span. `Ok(None)` while layers remain;
    /// the outcome once the last layer has run and the prompt's state has
    /// been evaluated. A failure leaves no expert page in hand and no route
    /// pending: a failed prompt's routes are not demand. An expert model's
    /// failed layer is also put back to where its oldest unconfirmed span
    /// began, so advancing again runs that span again and nothing before it
    /// (`LayerMajorPrefillRun::can_run_failed_span_again`).
    pub fn advance_layer_major_prefill(
        &self,
        layer_major_prefill_run: &mut LayerMajorPrefillRun,
        request_decoder_state: &mut RequestDecoderStateStack,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Option<LayerMajorPrefillOutcome>, TextExecutionError> {
        let advance_outcome = self.advance_layer_major_prefill_unguarded(
            layer_major_prefill_run,
            request_decoder_state,
            performance_attribution,
        );
        if advance_outcome.is_err() {
            self.discard_expert_state_of_an_unfinished_prompt();
            rewind_to_failed_span(layer_major_prefill_run, request_decoder_state);
        }
        advance_outcome
    }

    fn advance_layer_major_prefill_unguarded(
        &self,
        layer_major_prefill_run: &mut LayerMajorPrefillRun,
        request_decoder_state: &mut RequestDecoderStateStack,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Option<LayerMajorPrefillOutcome>, TextExecutionError> {
        let layer_count = self.config.layer_count() as usize;
        if std::mem::take(&mut layer_major_prefill_run.is_rewound_to_failed_span) {
            // The failure ended the measurement of the layer in flight.
            self.begin_prompt_layer_measurement();
        }
        if layer_major_prefill_run.completed_layer_count < layer_count {
            let current_layer = layer_major_prefill_run.completed_layer_count;
            if current_layer == 0 && layer_major_prefill_run.ngram_prefetch.is_none() {
                self.start_layer_major_ngram_prefetch(
                    layer_major_prefill_run,
                    request_decoder_state,
                );
            }
            self.run_layer_over_remaining_spans(
                LayerPass {
                    layer_index: layer_major_prefill_run.completed_layer_count,
                    starting_position_tokens: layer_major_prefill_run.starting_position_tokens,
                    last_span_ends_the_prompt: layer_major_prefill_run.should_materialize_logits,
                },
                layer_major_prefill_run,
                request_decoder_state,
                performance_attribution,
            )?;
            layer_major_prefill_run.completed_layer_count += 1;
            if layer_major_prefill_run.completed_layer_count < layer_count {
                return Ok(None);
            }
        }
        self.finish_layer_major_prefill(
            layer_major_prefill_run,
            request_decoder_state,
            performance_attribution,
        )
        .map(Some)
    }

    /// After the last layer: lets the expert pages go, builds the logits
    /// the caller asked for, and evaluates the prompt's state.
    fn finish_layer_major_prefill(
        &self,
        layer_major_prefill_run: &mut LayerMajorPrefillRun,
        request_decoder_state: &mut RequestDecoderStateStack,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<LayerMajorPrefillOutcome, TextExecutionError> {
        self.end_prompt_layer_measurement();
        self.release_held_prompt_expert_layer();
        self.discard_prefill_complete_layer_prefetch();
        let spans = &layer_major_prefill_run.spans;
        let final_logits = match (
            layer_major_prefill_run.should_materialize_logits,
            layer_major_prefill_run.span_states.last(),
        ) {
            (
                true,
                Some(SpanState {
                    lane_state: Some(lane_state),
                    ..
                }),
            ) => {
                let hidden_states =
                    lane_state
                        .materialized_ref()
                        .ok_or(TextExecutionError::InvalidInput {
                            description: "the final layer-major span left a deferred write-back",
                        })?;
                let last_span_token_count = spans.last().map_or(0, LayerMajorSpan::token_count);
                Some(self.final_vocabulary_logits(
                    hidden_states,
                    i32::try_from(last_span_token_count).unwrap_or(i32::MAX),
                )?)
            }
            _ => None,
        };
        let mut evaluation_roots =
            crate::qwen3_5_text::model::forward_contract::decoder_state_arrays(
                request_decoder_state,
            )?;
        evaluation_roots.extend(final_logits.as_ref());
        // An expert model's layers recorded their routes as they finished;
        // this wait also writes the experts they queued for the `astro_expert_cache` and
        // records any route still pending, so none is left for the first
        // reply token to record as reply demand.
        self.evaluate_arrays_resolving_paged_routes(&evaluation_roots, performance_attribution)?;
        let trailing_deferred_routes =
            std::mem::take(&mut layer_major_prefill_run.deferred_previous_layer_routes);
        self.record_pending_layer_routes(trailing_deferred_routes, performance_attribution);
        Ok(LayerMajorPrefillOutcome {
            consumed_visual_embedding_count: layer_major_prefill_run
                .consumed_visual_embedding_count,
            final_logits,
            boundary_checkpoints: completed_checkpoints(
                spans,
                std::mem::take(&mut layer_major_prefill_run.span_states),
                layer_major_prefill_run.checkpoint_contract,
            )?,
        })
    }

    /// Runs a whole prompt layer by layer over spans of `span_token_count`
    /// tokens, without astro SSD prompt cache checkpoints, and returns the last token's
    /// Float32 logits: the prefill the engine runs, for parity and speed
    /// measurements.
    #[doc(hidden)]
    pub fn prefill_prompt_layer_major(
        &self,
        token_ids: &[u32],
        starting_position_tokens: u32,
        span_token_count: usize,
        request_decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<MlxArray, TextExecutionError> {
        let spans = even_layer_major_spans(token_ids.len(), span_token_count);
        let layer_major_outcome = self.prefill_layer_major(
            token_ids,
            starting_position_tokens,
            LayerMajorPrefillRequest {
                spans: &spans,
                checkpoint_contract: None,
                should_materialize_logits: true,
                visual_inputs: None,
            },
            request_decoder_state,
            &mut PerformanceAttribution::disabled(),
        )?;
        layer_major_outcome
            .final_logits
            .ok_or(TextExecutionError::InvalidInput {
                description: "a layer-major prefill of a prompt produced no logits",
            })
    }

    /// Drops the expert pages in hand and the routes not yet recorded: what
    /// a failed or cancelled attempt leaves behind. Recording such a route
    /// would count a discarded forward as demand, and reading it would
    /// evaluate a graph that already failed.
    pub fn discard_expert_state_of_an_unfinished_prompt(&self) {
        let _ = self
            .optional_accelerators
            .queued_pre_moe_ane_dispatch
            .borrow_mut()
            .take();
        self.end_prompt_layer_measurement();
        self.release_held_prompt_expert_layer();
        self.reset_layer_operation_local_streamed_bytes();
        self.discard_prefill_complete_layer_prefetch();
        self.deferred_expert_demand
            .borrow_mut()
            .discard_pending_layer_routes();
    }

    /// Runs one decoder layer over its remaining spans in order, reading a
    /// streamed layer once for all of them. Every span remains, except
    /// after a failure put the layer back to the span that failed.
    fn run_layer_over_remaining_spans(
        &self,
        layer_pass: LayerPass,
        layer_major_prefill_run: &mut LayerMajorPrefillRun,
        request_decoder_state: &mut RequestDecoderStateStack,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(), TextExecutionError> {
        let forward_layer_weights =
            self.forward_layer_weights_for_streaming_pass(layer_pass.layer_index)?;
        let span_count = layer_major_prefill_run.spans.len();
        let spans_token_count = i32::try_from(
            layer_major_prefill_run
                .spans
                .last()
                .map_or(0, |last_span| last_span.end_token),
        )
        .unwrap_or(i32::MAX);
        self.reset_layer_operation_local_streamed_bytes();
        self.hold_prompt_expert_layer(
            layer_pass.layer_index,
            spans_token_count,
            performance_attribution,
        );
        let first_span_index = layer_major_prefill_run.next_span_index;
        for span_index in first_span_index..span_count {
            self.begin_span_operation_local_streamed_bytes();
            self.set_prefill_demand_assignment_weight_for_residency(span_demand_weight(
                layer_pass,
                &layer_major_prefill_run.spans[span_index],
                span_index + 1 == span_count,
            ));
            self.remember_span_start(
                layer_pass.layer_index,
                span_index,
                layer_major_prefill_run,
                request_decoder_state,
            )?;
            self.deliver_next_layer_major_ngram_span(
                layer_pass.layer_index,
                layer_major_prefill_run,
                request_decoder_state,
            )?;
            self.run_and_submit_span_in_run(
                layer_pass,
                &forward_layer_weights,
                span_index,
                first_span_index,
                span_count,
                layer_major_prefill_run,
                request_decoder_state,
                performance_attribution,
            )?;
            layer_major_prefill_run.fail_marked_span_once(layer_pass.layer_index, span_index)?;
            // Submitting this span waited for the one before it.
            layer_major_prefill_run
                .unconfirmed_spans
                .confirm_all_but_newest();
            layer_major_prefill_run.next_span_index = span_index + 1;
            self.read_next_expert_layer_ahead_after_first_span(
                span_index - first_span_index,
                layer_pass.layer_index,
                spans_token_count,
                performance_attribution,
            );
        }
        let pages_in_hand = self.expert_pages_in_hand_bytes();
        self.release_held_prompt_expert_layer();
        self.finish_completed_layer_routes(
            pages_in_hand,
            layer_major_prefill_run,
            performance_attribution,
        )?;
        layer_major_prefill_run.unconfirmed_spans.confirm_all();
        layer_major_prefill_run.next_span_index = 0;
        let live_prefill_workspace_bytes = layer_major_prefill_run
            .live_workspace_bytes()
            .saturating_add(self.draft_tap_capture_live_payload_bytes());
        self.govern_completed_prompt_layer(
            pages_in_hand,
            request_decoder_state.payload_byte_count(),
            live_prefill_workspace_bytes,
        );
        Ok(())
    }

    /// Keeps what a span finds as it begins, so the span can be run again
    /// if MLX cannot fit it. Only for an expert model: it waits for every
    /// layer, so a failure is reported inside the layer that caused it and
    /// what the span found is still evaluated state.
    fn remember_span_start(
        &self,
        layer_index: usize,
        span_index: usize,
        layer_major_prefill_run: &mut LayerMajorPrefillRun,
        request_decoder_state: &RequestDecoderStateStack,
    ) -> Result<(), TextExecutionError> {
        if self.astro_expert_cache.is_none() {
            return Ok(());
        }
        layer_major_prefill_run
            .unconfirmed_spans
            .remember_span_start(
                layer_index,
                span_index,
                &layer_major_prefill_run.span_states,
                request_decoder_state,
                layer_major_prefill_run.previous_layer_output.as_ref(),
            )
    }

    /// Runs one span through one layer (with Cross-Span / Cross-Layer ANE
    /// `Attention-IN` lookahead + unified pre-MoE single-barrier dispatch when
    /// active) and submits it with the state and astro SSD prompt cache snapshots
    /// it leaves.
    #[allow(clippy::too_many_arguments)]
    fn run_and_submit_span_in_run(
        &self,
        layer_pass: LayerPass,
        forward_layer_weights: &ForwardLayerWeights<'_>,
        span_index: usize,
        first_span_index: usize,
        span_count: usize,
        layer_major_prefill_run: &mut LayerMajorPrefillRun,
        request_decoder_state: &mut RequestDecoderStateStack,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(), TextExecutionError> {
        let span_output = self.run_layer_major_span_with_ane_pipeline(
            crate::qwen3_5_text::model::layer_major_ane_lookahead::SpanPassContext {
                layer_index: layer_pass.layer_index,
                starting_position_tokens: layer_pass.starting_position_tokens,
                span_index,
                first_span_index,
                span_count,
                decoder_layer_weights: forward_layer_weights.decoder_layer_weights(),
            },
            &layer_major_prefill_run.spans,
            &mut layer_major_prefill_run.span_states,
            &mut layer_major_prefill_run.pre_dispatched_attention_in,
            &mut layer_major_prefill_run.previous_layer_output,
            request_decoder_state,
            performance_attribution,
        )?;
        // Once `CB1` of `(L + 1, 0)` completed (clearing `previous_layer_output`),
        // every GPU command buffer from layer `L` has finished, so layer `L`'s
        // stashed route arrays are ready to read without blocking the GPU.
        if layer_major_prefill_run.previous_layer_output.is_none()
            && !layer_major_prefill_run
                .deferred_previous_layer_routes
                .is_empty()
        {
            let completed_routes =
                std::mem::take(&mut layer_major_prefill_run.deferred_previous_layer_routes);
            self.record_pending_layer_routes(completed_routes, performance_attribution);
        }
        let span = &layer_major_prefill_run.spans[span_index];
        let span_state = &mut layer_major_prefill_run.span_states[span_index];
        let previous_layer_output = &mut layer_major_prefill_run.previous_layer_output;
        let layer_state = request_decoder_state.layer(layer_pass.layer_index);
        if let (Some(end_state_snapshot), Some(layer_state)) =
            (span_state.end_state_snapshot.as_mut(), layer_state)
        {
            record_end_state_snapshot(end_state_snapshot, layer_pass.layer_index, layer_state)?;
            if let Some(qwen4_state) = request_decoder_state
                .family_state::<crate::qwen4_exp::request_state::Qwen4ExpRequestState>(
            ) {
                record_qwen4_end_state_snapshot(
                    &self.runtime,
                    end_state_snapshot,
                    layer_pass.layer_index,
                    qwen4_state,
                )?;
            }
        }
        let mut boundary_checkpoint_states = span_state
            .collector
            .as_ref()
            .map(|collector| collector.layer_evaluation_arrays(layer_pass.layer_index))
            .unwrap_or_default();
        boundary_checkpoint_states.extend(
            span_state
                .end_state_snapshot
                .as_ref()
                .map(|snapshot| layer_snapshot_arrays(snapshot, layer_pass.layer_index))
                .unwrap_or_default(),
        );
        self.submit_span_and_record_taps(
            layer_pass,
            forward_layer_weights,
            span,
            &span_output,
            layer_state,
            &boundary_checkpoint_states,
            previous_layer_output,
            performance_attribution,
        )?;
        span_state.lane_state = Some(span_output);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_span_and_record_taps(
        &self,
        layer_pass: LayerPass,
        forward_layer_weights: &ForwardLayerWeights<'_>,
        span: &LayerMajorSpan,
        span_output: &FlashNextLaneState,
        layer_state: Option<&AstroDecoderStateCacheState>,
        boundary_checkpoint_states: &[&MlxArray],
        previous_layer_output: &mut Option<MlxArray>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(), TextExecutionError> {
        let decoder_layer_count = self.config.layer_count() as usize;
        let first_position = span_first_position(layer_pass, span);
        let primary_output = span_output.primary_evaluation_root();
        let pending_final_mixer_tap = match span_output.materialized_ref() {
            Some(materialized) => self.prepare_final_mixer_tap_for_span(
                layer_pass.layer_index,
                decoder_layer_count,
                first_position,
                materialized,
            )?,
            None => None,
        };
        let evaluation_states: Vec<&MlxArray> = boundary_checkpoint_states
            .iter()
            .copied()
            .chain(pending_final_mixer_tap.as_ref().map(|(_, tap)| tap))
            .collect();
        self.submit_completed_layer(
            forward_layer_weights,
            CompletedLayerRoots {
                layer_output: primary_output,
                extra_layer_outputs: span_output.extra_evaluation_roots(),
                convolution_state: layer_state
                    .and_then(AstroDecoderStateCacheState::convolution_state_array),
                boundary_checkpoint_states: evaluation_states,
            },
            previous_layer_output,
            LayerGroupSubmission {
                completed_layer_count: layer_pass.layer_index + 1,
                decoder_layer_count,
                graph_submission_layer_interval: 0,
                forward_token_count: i32::try_from(span.token_count()).unwrap_or(i32::MAX),
            },
            performance_attribution,
        )?;
        self.record_span_draft_taps(
            layer_pass.layer_index,
            decoder_layer_count,
            first_position,
            primary_output,
            pending_final_mixer_tap.as_ref(),
        );
        Ok(())
    }
}

/// Which layer one pass over the spans runs, and where the prompt starts.
#[derive(Clone, Copy)]
struct LayerPass {
    layer_index: usize,
    starting_position_tokens: u32,
    /// Whether the last span ends the prompt, which makes it the span whose
    /// expert routes best predict the reply's.
    last_span_ends_the_prompt: bool,
}

/// Where a span's first token sits in the prompt, saturating past the
/// int32 range, which no served context reaches.
fn span_first_position(layer_pass: LayerPass, span: &LayerMajorSpan) -> i32 {
    i32::try_from(u64::from(layer_pass.starting_position_tokens) + span.start_token as u64)
        .unwrap_or(i32::MAX)
}

/// The weight one span's expert routes are recorded under as prompt demand.
///
/// The span that ends the prompt records under the final-chunk weight, as
/// the chunk that ends a prompt does; every other span records plainly.
fn span_demand_weight(layer_pass: LayerPass, span: &LayerMajorSpan, is_last_span: bool) -> u64 {
    if !(is_last_span && layer_pass.last_span_ends_the_prompt) {
        return 1;
    }
    crate::qwen3_5_text::last_prefill_chunk_demand_weight(
        u64::from(layer_pass.starting_position_tokens).saturating_add(span.start_token as u64),
        span.token_count() as u64,
    )
}

#[cfg(test)]
#[path = "layer_major_prefill_tests.rs"]
mod tests;
