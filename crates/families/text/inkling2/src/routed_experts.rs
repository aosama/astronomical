//! The routed experts of one layer: every token picks a few experts, and
//! their outputs are summed with the router's weights.
//!
//! The router's choice stays in the MLX graph and every chosen expert of
//! every token runs in two gathers (gate-and-up, then down). Reading the
//! choices back to the host would force an evaluation in every one of the
//! 48 visits; one gather per token and expert would build millions of
//! graph nodes for a prompt chunk.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError, gather_packed_expert_matmul};

use crate::array_helpers::{float32, float32_scalar, stride_last_axis};
use crate::layer_weights::LayerWeights;
use crate::text_configuration::InklingTextConfiguration;

/// Keeps the weight normalization finite when every chosen score is zero.
const ROUTER_SCORE_EPSILON: f32 = 1e-20;

struct ExpertRoute {
    /// `[tokens, experts_per_token]`, unsigned.
    expert_indices: MlxArray,
    /// `[tokens, experts_per_token]`, float32.
    expert_weights: MlxArray,
}

/// `expert_input` is `[1, tokens, hidden]`; so is the mixture, in the same
/// type.
pub(crate) fn routed_expert_mixture(
    runtime: &MlxRuntime,
    expert_input: &MlxArray,
    layer: &LayerWeights,
    configuration: &InklingTextConfiguration,
) -> Result<MlxArray, MlxRuntimeError> {
    let token_count = expert_input.shape()[1];
    let hidden_size = expert_input.shape()[2];
    let token_rows = runtime.reshape(expert_input, &[token_count, hidden_size])?;
    let route = route_tokens(runtime, &token_rows, layer, configuration)?;
    let expert_outputs = chosen_expert_outputs(
        runtime,
        &token_rows,
        &route.expert_indices,
        layer,
        configuration,
    )?;
    let weighted_outputs = runtime.multiply(
        &float32(runtime, &expert_outputs)?,
        &runtime.expand_dims(&route.expert_weights, -1)?,
    )?;
    let mixture = runtime.sum_axis(&weighted_outputs, -2, false)?;
    let mixture = runtime.astype(&mixture, expert_input.dtype())?;
    Ok(runtime.reshape(&mixture, &[1, token_count, hidden_size])?)
}

/// Scores every expert, keeps the highest, and weights them by score. The
/// correction bias decides who is chosen but not how much each counts.
fn route_tokens(
    runtime: &MlxRuntime,
    token_rows: &MlxArray,
    layer: &LayerWeights,
    configuration: &InklingTextConfiguration,
) -> Result<ExpertRoute, MlxRuntimeError> {
    let experts_per_token = configuration.experts_per_token;
    let token_count = token_rows.shape()[0];
    let expert_logits = runtime.matmul(&float32(runtime, token_rows)?, &layer.router_transposed)?;
    let expert_scores = runtime.sigmoid(&expert_logits)?;
    let selection_scores = runtime.add(&expert_scores, &layer.router_score_bias)?;
    let partitioned = runtime.argpartition_axis(
        &runtime.negative(&selection_scores)?,
        experts_per_token - 1,
        -1,
    )?;
    let expert_indices = runtime.slice(
        &partitioned,
        &[0, 0],
        &[token_count, experts_per_token],
        &[1, 1],
    )?;
    let chosen_scores = runtime.take_along_axis(&expert_scores, &expert_indices, -1)?;
    let score_total = runtime.add(
        &runtime.sum_axis(&chosen_scores, -1, true)?,
        &float32_scalar(runtime, ROUTER_SCORE_EPSILON)?,
    )?;
    let expert_weights = runtime.multiply(
        &runtime.divide(&chosen_scores, &score_total)?,
        &float32_scalar(runtime, configuration.route_scale)?,
    )?;
    Ok(ExpertRoute {
        expert_indices,
        expert_weights,
    })
}

/// Runs every chosen expert of every token; `[tokens, experts_per_token,
/// hidden]`.
///
/// The (token, expert) pairs are sorted by expert before the gathers, so
/// MLX runs each expert's tokens as one product, and put back after.
fn chosen_expert_outputs(
    runtime: &MlxRuntime,
    token_rows: &MlxArray,
    expert_indices: &MlxArray,
    layer: &LayerWeights,
    configuration: &InklingTextConfiguration,
) -> Result<MlxArray, MlxRuntimeError> {
    let token_count = expert_indices.shape()[0];
    let experts_per_token = expert_indices.shape()[1];
    let pair_count = token_count * experts_per_token;
    let sorted_pairs = SortedPairs::plan(runtime, token_rows, expert_indices)?;
    let gate_and_up = gather_packed_expert_matmul(
        runtime,
        &sorted_pairs.token_rows,
        layer.gate_up_experts.stack(),
        &sorted_pairs.expert_indices,
        true,
    )?;
    let activated = softcapped_swiglu(runtime, &gate_and_up, configuration)?;
    let sorted_outputs = gather_packed_expert_matmul(
        runtime,
        &activated,
        layer.down_experts.stack(),
        &sorted_pairs.expert_indices,
        true,
    )?;
    let hidden_size = sorted_outputs.shape()[2];
    let sorted_outputs = runtime.reshape(&sorted_outputs, &[pair_count, hidden_size])?;
    let pair_outputs = runtime.take_axis(&sorted_outputs, &sorted_pairs.original_order, 0)?;
    Ok(runtime.reshape(
        &pair_outputs,
        &[token_count, experts_per_token, hidden_size],
    )?)
}

/// Every (token, expert) pair of a chunk, ordered by expert.
struct SortedPairs {
    /// `[pairs, 1, hidden]`: each pair's token row.
    token_rows: MlxArray,
    /// `[pairs]`, ascending.
    expert_indices: MlxArray,
    /// Where each pair sat before sorting, to put the outputs back.
    original_order: MlxArray,
}

impl SortedPairs {
    fn plan(
        runtime: &MlxRuntime,
        token_rows: &MlxArray,
        expert_indices: &MlxArray,
    ) -> Result<Self, MlxRuntimeError> {
        let experts_per_token = expert_indices.shape()[1];
        let pair_count = expert_indices.shape()[0] * experts_per_token;
        let pair_experts = runtime.reshape(expert_indices, &[pair_count])?;
        let sorted_order = runtime.argsort_axis(&pair_experts, 0)?;
        let pairs_per_token = runtime.astype(
            &runtime.array_from_i32(&[experts_per_token], &[])?,
            sorted_order.dtype(),
        )?;
        // Pairs were laid out token by token, so a pair's place divided by
        // the experts per token is the token it belongs to.
        let sorted_tokens = runtime.floor_divide(&sorted_order, &pairs_per_token)?;
        Ok(Self {
            token_rows: runtime
                .expand_dims(&runtime.take_axis(token_rows, &sorted_tokens, 0)?, 1)?,
            expert_indices: runtime.take_axis(&pair_experts, &sorted_order, 0)?,
            original_order: runtime.argsort_axis(&sorted_order, 0)?,
        })
    }
}

/// SwiGLU with both branches bounded by a tanh cap. The packed projection
/// interleaves gate and up rows, so they are the even and odd outputs.
fn softcapped_swiglu(
    runtime: &MlxRuntime,
    gate_and_up: &MlxArray,
    configuration: &InklingTextConfiguration,
) -> Result<MlxArray, MlxRuntimeError> {
    let gate = float32(runtime, &stride_last_axis(runtime, gate_and_up, 0, 2)?)?;
    let up = float32(runtime, &stride_last_axis(runtime, gate_and_up, 1, 2)?)?;
    let capped_gate = softcap(runtime, &gate, configuration.expert_gate_softcap)?;
    let capped_up = softcap(runtime, &up, configuration.expert_up_softcap)?;
    let activated = runtime.multiply(
        &runtime.multiply(&capped_gate, &runtime.sigmoid(&gate)?)?,
        &capped_up,
    )?;
    Ok(runtime.astype(&activated, gate_and_up.dtype())?)
}

/// `cap * tanh(rows / cap)`: the identity near zero, bounded by `cap`.
pub(crate) fn softcap(
    runtime: &MlxRuntime,
    rows: &MlxArray,
    cap: f32,
) -> Result<MlxArray, MlxRuntimeError> {
    let cap = float32_scalar(runtime, cap)?;
    Ok(runtime.multiply(&runtime.tanh(&runtime.divide(rows, &cap)?)?, &cap)?)
}
