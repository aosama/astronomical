//! Putting a layer-at-a-time prompt back to where a span began, so a span
//! that ran out of memory is run again and nothing else is (issue #2221).
//!
//! A span's work is submitted and the engine moves on; MLX reports a
//! failure only when the next span, or the layer's end, waits for it. Until
//! that wait succeeds the span is unconfirmed. At most two spans are ever
//! unconfirmed: the one being built and the one before it. Each keeps what
//! it found when it began: its input, the layer's state, and the output the
//! next wait was going to be for. All three are handles to arrays that are
//! alive anyway, so a redo point costs one span's input held one span
//! longer.
//!
//! Redoing a whole layer instead would hold every span's input until the
//! layer ended, a quarter to a half of the prompt's stored state on the
//! models measured; redoing the whole prompt, which is what this replaces,
//! read every layer again.

use mlx_bridge::MlxArray;

use crate::qwen3_5_text::model::lane_mixing_decoder_layer::FlashNextLaneState;
use crate::qwen3_5_text::model::layer_major_span_state::{SpanState, forget_layer_end_state};
use crate::qwen3_5_text::{
    AstroDecoderStateCacheStateAllocationCheckpoint, RequestDecoderStateStack,
};
use text_generation::decoder_state::family_decoder_state::FamilyDecoderState;
use text_generation::execution_error::TextExecutionError;

/// What one span found when it began to run through one layer.
struct SpanRedoPoint {
    span_index: usize,
    span_input: FlashNextLaneState,
    layer_state: AstroDecoderStateCacheStateAllocationCheckpoint,
    /// The family's extra state (Flash-Next's n-gram window and
    /// sparse-attention keys), which a layer's forward also advances.
    family_state: Option<Box<dyn FamilyDecoderState>>,
    previous_layer_output: Option<MlxArray>,
}

/// The redo points of the spans MLX has not confirmed yet, oldest first.
#[derive(Default)]
pub(in crate::qwen3_5_text::model) struct UnconfirmedSpans {
    redo_points: Vec<SpanRedoPoint>,
}

impl UnconfirmedSpans {
    /// Remembers what span `span_index` finds as it begins layer
    /// `layer_index`.
    pub(in crate::qwen3_5_text::model) fn remember_span_start(
        &mut self,
        layer_index: usize,
        span_index: usize,
        span_states: &[SpanState],
        request_decoder_state: &RequestDecoderStateStack,
        previous_layer_output: Option<&MlxArray>,
    ) -> Result<(), TextExecutionError> {
        let span_input = span_states
            .get(span_index)
            .and_then(|span_state| span_state.lane_state.as_ref())
            .ok_or(TextExecutionError::InvalidInput {
                description: "a layer-major span lost its hidden states",
            })?
            .retained()?;
        let (layer_state, family_state) = span_start_state(request_decoder_state, layer_index)?;
        let previous_layer_output = match previous_layer_output {
            Some(previous_layer_output) => Some(previous_layer_output.retain()?),
            None => None,
        };
        self.redo_points.push(SpanRedoPoint {
            span_index,
            span_input,
            layer_state,
            family_state,
            previous_layer_output,
        });
        Ok(())
    }

    /// The newest span's submission waited for the span before it, which
    /// therefore finished: only the newest is still unconfirmed.
    pub(in crate::qwen3_5_text::model) fn confirm_all_but_newest(&mut self) {
        let confirmed_span_count = self.redo_points.len().saturating_sub(1);
        self.redo_points.drain(..confirmed_span_count);
    }

    /// The layer's end waited for its last span: nothing is unconfirmed.
    pub(in crate::qwen3_5_text::model) fn confirm_all(&mut self) {
        self.redo_points.clear();
    }

    /// Puts layer `layer_index` back to where its oldest unconfirmed span
    /// began and returns that span's index, or `None` when no span is
    /// unconfirmed and there is nothing to run again.
    ///
    /// The newest point is undone first, so the oldest one's layer state
    /// and awaited output are what remain.
    pub(in crate::qwen3_5_text::model) fn rewind_to_oldest(
        &mut self,
        layer_index: usize,
        span_states: &mut [SpanState],
        request_decoder_state: &mut RequestDecoderStateStack,
        previous_layer_output: &mut Option<MlxArray>,
    ) -> Result<Option<usize>, TextExecutionError> {
        let mut oldest_unconfirmed_span_index = None;
        while let Some(redo_point) = self.redo_points.pop() {
            let span_state = span_states.get_mut(redo_point.span_index).ok_or(
                TextExecutionError::InvalidInput {
                    description: "a span redo point names a span the prompt does not have",
                },
            )?;
            span_state.lane_state = Some(redo_point.span_input);
            if let Some(collector) = span_state.collector.as_mut() {
                collector.forget_linear_attention_layer(layer_index);
            }
            if let Some(end_state_snapshot) = span_state.end_state_snapshot.as_mut() {
                forget_layer_end_state(end_state_snapshot, layer_index);
            }
            request_decoder_state
                .layer_mut(layer_index)
                .ok_or(TextExecutionError::InvalidRequestDecoderState {
                    layer_index,
                    description: "decoder layer entry is missing",
                })?
                .restore_allocation_checkpoint(redo_point.layer_state)?;
            request_decoder_state.restore_family_state(redo_point.family_state);
            *previous_layer_output = redo_point.previous_layer_output;
            oldest_unconfirmed_span_index = Some(redo_point.span_index);
        }
        Ok(oldest_unconfirmed_span_index)
    }
}

/// The layer's state and the family's extra state as a span begins the layer.
fn span_start_state(
    request_decoder_state: &RequestDecoderStateStack,
    layer_index: usize,
) -> Result<
    (
        AstroDecoderStateCacheStateAllocationCheckpoint,
        Option<Box<dyn FamilyDecoderState>>,
    ),
    TextExecutionError,
> {
    let layer_state = request_decoder_state
        .layer(layer_index)
        .ok_or(TextExecutionError::InvalidRequestDecoderState {
            layer_index,
            description: "decoder layer entry is missing",
        })?
        .allocation_checkpoint()?;
    Ok((layer_state, request_decoder_state.family_state_snapshot()?))
}
