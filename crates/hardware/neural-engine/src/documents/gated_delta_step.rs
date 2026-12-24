//! One reply token's Gated DeltaNet step as one ML Program (issue #2900):
//!
//! ```text
//! S' = g S + β (v − g S k) kᵀ        o = S' q
//! ```
//!
//! It reads and writes the state in the layout the chunked program leaves, so a
//! reply continues from the prompt's final state.

use super::gated_delta_layout::{
    GatedDeltaGraphInputs, GatedDeltaHeads, GatedDeltaRecurrence, clamped_log_decays,
    declare_inputs, declare_outputs,
};
use super::mil_graph::{GraphValue, MilGraph, MilGraphError};
use super::mil_graph_operations::{BinaryOperation, UnaryOperation};

/// Writes the one-token program for `heads`.
pub fn single_token_gated_delta_graph(heads: GatedDeltaHeads) -> Result<MilGraph, MilGraphError> {
    let mut graph = MilGraph::new();
    let inputs = declare_inputs(&mut graph, heads, 1)?;
    let recurrence = single_token_gated_delta(&mut graph, &inputs, heads)?;
    declare_outputs(
        &mut graph,
        heads,
        &recurrence.channel_major_outputs,
        &recurrence.final_state,
    )?;
    Ok(graph)
}

/// One token's step over channel-major `inputs` inside a larger program, such
/// as a whole decoder layer writing one reply token.
pub(crate) fn single_token_gated_delta(
    graph: &mut MilGraph,
    inputs: &GatedDeltaGraphInputs,
    heads: GatedDeltaHeads,
) -> Result<GatedDeltaRecurrence, MilGraphError> {
    let (output_column, next_state) = step_one_token(graph, inputs, heads)?;
    let channel_major_outputs =
        graph.reshape(&output_column, &[1, heads.value_channels(), 1, 1])?;
    Ok(GatedDeltaRecurrence {
        channel_major_outputs,
        final_state: next_state,
        verify_intermediates: None,
    })
}

/// `S' = g S + β (v − g S k) kᵀ` and `o = S' q`, per head as `[H, …]` columns.
fn step_one_token(
    graph: &mut MilGraph,
    inputs: &GatedDeltaGraphInputs,
    heads: GatedDeltaHeads,
) -> Result<(GraphValue, GraphValue), MilGraphError> {
    let per_head_scalar = [heads.head_count, 1, 1];
    let key_column = graph.reshape(&inputs.keys, &[heads.head_count, heads.key_dimension, 1])?;
    let query_column =
        graph.reshape(&inputs.queries, &[heads.head_count, heads.key_dimension, 1])?;
    let value_column = graph.reshape(
        &inputs.values,
        &[heads.head_count, heads.value_dimension, 1],
    )?;
    let update_rate = graph.reshape(&inputs.update_rates, &per_head_scalar)?;
    let decay = per_head_decay(graph, &inputs.log_decays, &per_head_scalar)?;
    let state = graph.reshape(
        &inputs.initial_state,
        &[heads.head_count, heads.value_dimension, heads.key_dimension],
    )?;
    let decayed_state = graph.binary(BinaryOperation::Multiply, &state, &decay)?;
    let recalled = graph.matmul(&decayed_state, &key_column, false, false)?;
    let surprise = graph.binary(BinaryOperation::Subtract, &value_column, &recalled)?;
    let correction = graph.binary(BinaryOperation::Multiply, &surprise, &update_rate)?;
    let state_update = graph.matmul(&correction, &key_column, false, true)?;
    let next_state = graph.binary(BinaryOperation::Add, &decayed_state, &state_update)?;
    let output_column = graph.matmul(&next_state, &query_column, false, false)?;
    Ok((output_column, next_state))
}

/// `g = exp(log g)` as `[H, 1, 1]`, clamped as the chunked program clamps, so
/// both decay the state alike.
fn per_head_decay(
    graph: &mut MilGraph,
    log_decays: &GraphValue,
    per_head_scalar: &[usize],
) -> Result<GraphValue, MilGraphError> {
    let clamped = clamped_log_decays(graph, log_decays)?;
    let per_head_log_decay = graph.reshape(&clamped, per_head_scalar)?;
    graph.unary(UnaryOperation::Exp, &per_head_log_decay)
}

#[cfg(test)]
#[path = "gated_delta_step_tests.rs"]
mod tests;
