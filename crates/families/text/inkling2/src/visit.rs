//! One visit: one execution of a physical layer.
//!
//! A visit reads the block being summed and the completed blocks, attends,
//! runs the routed experts, and returns the new partial sum. It follows
//! the pinned reference step for step, including where it rounds to
//! bfloat16.

use mlx_bridge::{MlxArray, MlxDtype};
use model_primitives::PerformanceAttribution;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::array_helpers::{float32, forward_error, select_along_axis, unweighted_rms};
use crate::depth_attention::depth_attention;
use crate::layer_weights::{AttentionInputNorms, LayerWeights, MessageGate};
use crate::message_gate::apply_message_gate;
use crate::routed_experts::routed_expert_mixture;
use crate::self_attention::{AttentionStreams, self_attention};
use crate::short_convolution::static_short_convolution;
use crate::text_configuration::InklingTextConfiguration;
use crate::visit_state::{ConvolutionWindow, VisitState};

/// The position of each message among a core layer's four.
const QUERY_MESSAGE: i32 = 0;
const KEY_MESSAGE: i32 = 1;
const VALUE_MESSAGE: i32 = 2;
const EXPERT_INPUT_MESSAGE: i32 = 3;

pub(crate) struct VisitInput<'forward> {
    /// The block being summed, `[1, tokens, hidden]`.
    pub(crate) partial_block: &'forward MlxArray,
    /// `[block_count, 1, tokens, hidden]`, unit-RMS float32. `None` only
    /// before the first block opens.
    pub(crate) completed_blocks: Option<&'forward MlxArray>,
    /// `[1, tokens, 4, hidden]` on core passes after the first.
    pub(crate) loop_messages: Option<&'forward MlxArray>,
}

pub(crate) struct VisitOutput {
    pub(crate) partial_block: MlxArray,
    pub(crate) completed_blocks: MlxArray,
}

pub(crate) struct VisitContext<'forward, 'state> {
    pub(crate) runtime: &'forward MlxRuntime,
    pub(crate) layer: &'forward LayerWeights,
    pub(crate) configuration: &'forward InklingTextConfiguration,
    pub(crate) visit_state: VisitState<'state>,
    pub(crate) performance_attribution: &'forward mut PerformanceAttribution,
}

pub(crate) fn run_visit(
    context: &mut VisitContext<'_, '_>,
    input: &VisitInput<'_>,
) -> Result<VisitOutput, MlxRuntimeError> {
    let runtime = context.runtime;
    let layer = context.layer;
    let epsilon = context.configuration.rms_norm_epsilon;
    let activation_dtype = input.partial_block.dtype();
    let normed_partial = unweighted_rms(runtime, input.partial_block, epsilon)?;
    let streams = attention_streams(context, input, &normed_partial, activation_dtype)?;
    let attended = self_attention(
        runtime,
        &layer.attention,
        &streams,
        &mut context.visit_state,
        context.configuration,
        context.performance_attribution,
    )?;
    let attended = static_short_convolution(
        runtime,
        &attended,
        &layer.post_attention_kernel,
        context
            .visit_state
            .convolution_window(ConvolutionWindow::PostAttention),
    )?;
    let (residual, completed_blocks) = block_residual(context, input, &attended, &normed_partial)?;
    let expert_input = expert_input(
        context,
        input,
        &residual,
        &completed_blocks,
        activation_dtype,
    )?;
    let mixture = routed_expert_mixture(runtime, &expert_input, layer, context.configuration)?;
    let mixture = static_short_convolution(
        runtime,
        &mixture,
        &layer.post_expert_kernel,
        context
            .visit_state
            .convolution_window(ConvolutionWindow::PostExpert),
    )?;
    let partial_block = runtime.add(&residual, &float32(runtime, &mixture)?)?;
    Ok(VisitOutput {
        partial_block: runtime.astype(&partial_block, activation_dtype)?,
        completed_blocks,
    })
}

/// The query, key and value inputs of attention: the depth mixture (or the
/// partial block itself on the first layer), then loop messages, then the
/// learned norm, rounded to the activation type.
fn attention_streams(
    context: &VisitContext<'_, '_>,
    input: &VisitInput<'_>,
    normed_partial: &MlxArray,
    activation_dtype: MlxDtype,
) -> Result<AttentionStreams, MlxRuntimeError> {
    let stream_count = match &context.layer.attention.input_norms {
        AttentionInputNorms::Shared { .. } => 1,
        AttentionInputNorms::PerStream { .. } => 3,
    };
    let mut raw_streams = raw_attention_streams(context, input, normed_partial, stream_count)?;
    if let Some(loop_messages) = input.loop_messages {
        raw_streams = gated_attention_streams(context, &raw_streams, loop_messages)?;
    }
    match &context.layer.attention.input_norms {
        AttentionInputNorms::Shared { norm } => {
            let mut normed_streams = Vec::with_capacity(raw_streams.len());
            for raw_stream in &raw_streams {
                normed_streams.push(normed_stream(context, raw_stream, norm, activation_dtype)?);
            }
            query_key_value_streams(normed_streams)
        }
        AttentionInputNorms::PerStream { query, key, value } => Ok(AttentionStreams {
            query: normed_stream(context, &raw_streams[0], query, activation_dtype)?,
            key: normed_stream(context, &raw_streams[1], key, activation_dtype)?,
            value: normed_stream(context, &raw_streams[2], value, activation_dtype)?,
        }),
    }
}

/// One stream for a sliding layer, three for a full-attention layer.
fn raw_attention_streams(
    context: &VisitContext<'_, '_>,
    input: &VisitInput<'_>,
    normed_partial: &MlxArray,
    stream_count: i32,
) -> Result<Vec<MlxArray>, MlxRuntimeError> {
    let runtime = context.runtime;
    let Some(queries) = context.layer.attention_input_queries.as_ref() else {
        // The first layer has no blocks to mix: it attends to its input.
        return Ok(vec![input.partial_block.retain()?]);
    };
    let completed_blocks = input
        .completed_blocks
        .ok_or_else(|| forward_error("a layer with an attention query needs a completed block"))?;
    let mixtures = depth_attention(runtime, completed_blocks, normed_partial, queries)?;
    let mut raw_streams = Vec::with_capacity(stream_count as usize);
    for stream_index in 0..stream_count {
        raw_streams.push(select_along_axis(runtime, &mixtures, 2, stream_index)?);
    }
    Ok(raw_streams)
}

/// Mixes the query, key and value messages into the streams. A sliding
/// layer has one stream and still receives three different messages, so
/// the result always has three.
fn gated_attention_streams(
    context: &VisitContext<'_, '_>,
    raw_streams: &[MlxArray],
    loop_messages: &MlxArray,
) -> Result<Vec<MlxArray>, MlxRuntimeError> {
    let gates = context
        .layer
        .loop_message_gates
        .as_ref()
        .ok_or_else(|| forward_error("a layer outside the core received loop messages"))?;
    let message_gates = [
        (QUERY_MESSAGE, &gates.query),
        (KEY_MESSAGE, &gates.key),
        (VALUE_MESSAGE, &gates.value),
    ];
    let mut gated_streams = Vec::with_capacity(message_gates.len());
    for (message_index, message_gate) in message_gates {
        let raw_stream = &raw_streams[(message_index as usize).min(raw_streams.len() - 1)];
        gated_streams.push(gated_stream(
            context,
            raw_stream,
            loop_messages,
            message_index,
            message_gate,
        )?);
    }
    Ok(gated_streams)
}

fn gated_stream(
    context: &VisitContext<'_, '_>,
    stream: &MlxArray,
    loop_messages: &MlxArray,
    message_index: i32,
    message_gate: &MessageGate,
) -> Result<MlxArray, MlxRuntimeError> {
    let message = select_along_axis(context.runtime, loop_messages, 2, message_index)?;
    apply_message_gate(
        context.runtime,
        stream,
        &message,
        message_gate,
        context.configuration.rms_norm_epsilon,
    )
}

fn normed_stream(
    context: &VisitContext<'_, '_>,
    raw_stream: &MlxArray,
    norm_weight: &MlxArray,
    activation_dtype: MlxDtype,
) -> Result<MlxArray, MlxRuntimeError> {
    let normed = context.runtime.rms_norm(
        raw_stream,
        norm_weight,
        context.configuration.rms_norm_epsilon,
    )?;
    Ok(context.runtime.astype(&normed, activation_dtype)?)
}

/// One normed stream serves query, key and value; three serve one each.
fn query_key_value_streams(
    mut normed_streams: Vec<MlxArray>,
) -> Result<AttentionStreams, MlxRuntimeError> {
    if normed_streams.len() == 1 {
        let shared = normed_streams.remove(0);
        return Ok(AttentionStreams {
            query: shared.retain()?,
            key: shared.retain()?,
            value: shared,
        });
    }
    let value = normed_streams.remove(2);
    let key = normed_streams.remove(1);
    let query = normed_streams.remove(0);
    Ok(AttentionStreams { query, key, value })
}

/// The residual the experts add to, and the completed blocks after this
/// visit. A layer that opens a block files the incoming sum as a completed
/// block and starts the new sum from the attention output alone.
fn block_residual(
    context: &VisitContext<'_, '_>,
    input: &VisitInput<'_>,
    attended: &MlxArray,
    normed_partial: &MlxArray,
) -> Result<(MlxArray, MlxArray), MlxRuntimeError> {
    let runtime = context.runtime;
    let attended = float32(runtime, attended)?;
    if context.layer.opens_residual_block {
        let completed_block = runtime.expand_dims(normed_partial, 0)?;
        let completed_blocks = match input.completed_blocks {
            Some(earlier_blocks) => {
                runtime.concatenate_axis(&[earlier_blocks, &completed_block], 0)?
            }
            None => completed_block,
        };
        return Ok((attended, completed_blocks));
    }
    let completed_blocks = input
        .completed_blocks
        .ok_or_else(|| forward_error("a layer inside a block needs the completed blocks"))?
        .retain()?;
    let residual = runtime.add(&float32(runtime, input.partial_block)?, &attended)?;
    Ok((residual, completed_blocks))
}

/// The experts' input: a depth mixture of the residual, a loop message on
/// later core passes, then the learned norm.
fn expert_input(
    context: &VisitContext<'_, '_>,
    input: &VisitInput<'_>,
    residual: &MlxArray,
    completed_blocks: &MlxArray,
    activation_dtype: MlxDtype,
) -> Result<MlxArray, MlxRuntimeError> {
    let runtime = context.runtime;
    let normed_residual =
        unweighted_rms(runtime, residual, context.configuration.rms_norm_epsilon)?;
    let mixtures = depth_attention(
        runtime,
        completed_blocks,
        &normed_residual,
        &context.layer.expert_input_query,
    )?;
    let mut mixture = select_along_axis(runtime, &mixtures, 2, 0)?;
    if let Some(loop_messages) = input.loop_messages {
        let gates = context
            .layer
            .loop_message_gates
            .as_ref()
            .ok_or_else(|| forward_error("a layer outside the core received loop messages"))?;
        mixture = gated_stream(
            context,
            &mixture,
            loop_messages,
            EXPERT_INPUT_MESSAGE,
            &gates.expert_input,
        )?;
    }
    normed_stream(
        context,
        &mixture,
        &context.layer.expert_input_norm,
        activation_dtype,
    )
}
