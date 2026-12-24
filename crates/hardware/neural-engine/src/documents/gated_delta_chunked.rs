//! The chunked Gated DeltaNet recurrence as one ML Program, for reading a prompt
//! on the Neural Engine (issue #2900).
//!
//! Per head and per chunk of `C` tokens, with the tokens as rows:
//!
//! ```text
//! γ_i  = Σ_{m≤i} log g_m             Γ = exp(γ)
//! A_ij = β_i (k_i · k_j) exp(γ_i − γ_j)  for j < i, else 0
//! T    = (I + A)⁻¹                   by block doubling
//! W    = T (βΓ ⊙ K)                  U = T (β ⊙ V)
//! V'   = U − W S₀ᵀ
//! O    = (Γ ⊙ Q) S₀ᵀ + (Q Kᵀ ⊙ exp(γ_i − γ_j), j ≤ i) V'
//! S₁   = Γ_C S₀ + V'ᵀ (exp(γ_C − γ) ⊙ K)
//! ```
//!
//! Only `V'` and `S` depend on the state, so everything else is computed for all
//! chunks at once, then the chunks are scanned in order inside the program, and
//! the outputs are computed for all chunks at once again. The Neural Engine
//! refuses `cumsum`, so every running sum is a product with a constant mask, and
//! every `γ_i − γ_j` is its own short sum (see `gated_delta_masks`).

use super::gated_delta_layout::{
    GatedDeltaChunking, GatedDeltaGraphInputs, GatedDeltaHeads, GatedDeltaRecurrence,
    GatedDeltaVerifyIntermediates, clamped_log_decays, declare_inputs, declare_outputs,
};
use super::gated_delta_masks::{
    doubling_off_diagonal_block, identity, lower_inclusive_ones, lower_strict_ones,
    pairwise_decay_span, upper_strict_ones,
};
use super::mil_graph::{GraphValue, MilGraph, MilGraphError};
use super::mil_graph_operations::{BinaryOperation, UnaryOperation};

/// The decays one chunk's tokens see, each `[heads, chunks, …]`.
struct ChunkDecays {
    /// `γ_i`, `[H, N, C, 1]`.
    from_chunk_start_logs: GraphValue,
    /// `Γ_i = exp(γ_i)`, `[H, N, C, 1]`.
    from_chunk_start: GraphValue,
    /// `exp(γ_C − γ_i)`, `[H, N, C, 1]`.
    to_chunk_end: GraphValue,
    /// `Γ_C`, `[H, N, 1, 1]`.
    whole_chunk_decays: GraphValue,
    /// `exp(γ_i − γ_j)` for `j ≤ i`, else zero, `[H, N, C, C]`.
    pairwise_inclusive: GraphValue,
    /// The same for `j < i` only.
    pairwise_strict: GraphValue,
}

/// One chunk-major view of the inputs, `[H, N, C, dimension]` or `[H, N, C, 1]`.
struct ChunkInputs {
    queries: GraphValue,
    keys: GraphValue,
    values: GraphValue,
    update_rates: GraphValue,
}

/// What the scan produced: `V'` and the state each chunk started from, stacked
/// over the chunks, and the state after the last chunk.
struct ScannedChunks {
    corrected_values: GraphValue,
    starting_states: GraphValue,
    final_state: GraphValue,
}

/// Writes the program for one layer's recurrence over `chunking.token_count()`
/// tokens, from `initial_state`.
pub fn chunked_gated_delta_graph(chunking: GatedDeltaChunking) -> Result<MilGraph, MilGraphError> {
    let mut graph = MilGraph::new();
    let heads = chunking.heads();
    let inputs = declare_inputs(&mut graph, heads, chunking.token_count())?;
    let recurrence = chunked_gated_delta(&mut graph, &inputs, chunking)?;
    declare_outputs(
        &mut graph,
        heads,
        &recurrence.channel_major_outputs,
        &recurrence.final_state,
    )?;
    Ok(graph)
}

/// The recurrence over channel-major `inputs` inside a larger program, such as
/// a whole decoder layer that projects its own queries, keys and values.
pub(crate) fn chunked_gated_delta(
    graph: &mut MilGraph,
    inputs: &GatedDeltaGraphInputs,
    chunking: GatedDeltaChunking,
) -> Result<GatedDeltaRecurrence, MilGraphError> {
    let heads = chunking.heads();
    let chunk_inputs = ChunkInputs {
        queries: chunk_major(graph, &inputs.queries, heads.key_dimension, chunking)?,
        keys: chunk_major(graph, &inputs.keys, heads.key_dimension, chunking)?,
        values: chunk_major(graph, &inputs.values, heads.value_dimension, chunking)?,
        update_rates: graph.reshape(&inputs.update_rates, &gate_column_dimensions(chunking))?,
    };
    let decays = chunk_decays(graph, &inputs.log_decays, chunking)?;
    let scanned = scan_chunks(
        graph,
        &chunk_inputs,
        &decays,
        &inputs.initial_state,
        chunking,
    )?;
    let channel_major_outputs = chunk_outputs(graph, &chunk_inputs, &decays, &scanned, chunking)?;
    let verify_intermediates = if chunking.chunk_count() == 1 {
        Some(build_verify_intermediates(
            graph, inputs, &decays, &scanned, chunking,
        )?)
    } else {
        None
    };
    Ok(GatedDeltaRecurrence {
        channel_major_outputs,
        final_state: scanned.final_state,
        verify_intermediates,
    })
}

fn build_verify_intermediates(
    graph: &mut MilGraph,
    inputs: &GatedDeltaGraphInputs,
    decays: &ChunkDecays,
    scanned: &ScannedChunks,
    chunking: GatedDeltaChunking,
) -> Result<GatedDeltaVerifyIntermediates, MilGraphError> {
    let heads: GatedDeltaHeads = chunking.heads();
    let token_count = chunking.token_count();
    let corrected_channel_first = graph.transpose(&scanned.corrected_values, &[0, 3, 1, 2])?;
    let corrected_values_channel_major = graph.reshape(
        &corrected_channel_first,
        &[1, heads.value_channels(), 1, token_count],
    )?;
    let cumulative_log_decays = graph.reshape(
        &decays.from_chunk_start_logs,
        &[1, heads.head_count, 1, token_count],
    )?;
    Ok(GatedDeltaVerifyIntermediates {
        keys_channel_major: inputs.keys.clone(),
        corrected_values_channel_major,
        cumulative_log_decays,
    })
}

fn gate_column_dimensions(chunking: GatedDeltaChunking) -> [usize; 4] {
    [
        chunking.heads().head_count,
        chunking.chunk_count(),
        chunking.chunk_token_count(),
        1,
    ]
}

/// `[1, H · D, 1, N · C]` → `[H, N, C, D]`: tokens as rows, chunk by chunk.
fn chunk_major(
    graph: &mut MilGraph,
    channel_major: &GraphValue,
    dimension: usize,
    chunking: GatedDeltaChunking,
) -> Result<GraphValue, MilGraphError> {
    let split = graph.reshape(
        channel_major,
        &[
            chunking.heads().head_count,
            dimension,
            chunking.chunk_count(),
            chunking.chunk_token_count(),
        ],
    )?;
    graph.transpose(&split, &[0, 2, 3, 1])
}

fn square_mask(
    graph: &mut MilGraph,
    chunking: GatedDeltaChunking,
    fp16_mask: &[u16],
) -> Result<GraphValue, MilGraphError> {
    let chunk_token_count = chunking.chunk_token_count();
    graph.fp16_constant(&[1, 1, chunk_token_count, chunk_token_count], fp16_mask)
}

fn chunk_decays(
    graph: &mut MilGraph,
    log_decays: &GraphValue,
    chunking: GatedDeltaChunking,
) -> Result<ChunkDecays, MilGraphError> {
    let clamped = clamped_log_decays(graph, log_decays)?;
    let log_decay_column = graph.reshape(&clamped, &gate_column_dimensions(chunking))?;
    let chunk_token_count = chunking.chunk_token_count();
    // One constant serves as the running-sum matrix and as the inclusive mask.
    let lower_inclusive_mask =
        square_mask(graph, chunking, &lower_inclusive_ones(chunk_token_count))?;
    let from_start_logs = graph.matmul(&lower_inclusive_mask, &log_decay_column, false, false)?;
    let to_end_mask = square_mask(graph, chunking, &upper_strict_ones(chunk_token_count))?;
    let to_end_logs = graph.matmul(&to_end_mask, &log_decay_column, false, false)?;
    let whole_chunk_logs = graph.slice_axis(&from_start_logs, 2, chunk_token_count - 1, 1)?;
    let (pairwise_inclusive, pairwise_strict) =
        pairwise_decays(graph, &log_decay_column, &lower_inclusive_mask, chunking)?;
    Ok(ChunkDecays {
        from_chunk_start_logs: from_start_logs.clone(),
        from_chunk_start: graph.unary(UnaryOperation::Exp, &from_start_logs)?,
        to_chunk_end: graph.unary(UnaryOperation::Exp, &to_end_logs)?,
        whole_chunk_decays: graph.unary(UnaryOperation::Exp, &whole_chunk_logs)?,
        pairwise_inclusive,
        pairwise_strict,
    })
}

/// `exp(γ_i − γ_j)` for `j ≤ i` and for `j < i`, `[H, N, C, C]`, each difference
/// summed on its own from the log-decays.
fn pairwise_decays(
    graph: &mut MilGraph,
    log_decay_column: &GraphValue,
    lower_inclusive_mask: &GraphValue,
    chunking: GatedDeltaChunking,
) -> Result<(GraphValue, GraphValue), MilGraphError> {
    let chunk_token_count = chunking.chunk_token_count();
    let span_mask = graph.fp16_constant(
        &[
            1,
            1,
            chunk_token_count * chunk_token_count,
            chunk_token_count,
        ],
        &pairwise_decay_span(chunk_token_count),
    )?;
    let pairwise_logs_flat = graph.matmul(&span_mask, log_decay_column, false, false)?;
    let pairwise_logs = graph.reshape(
        &pairwise_logs_flat,
        &[
            chunking.heads().head_count,
            chunking.chunk_count(),
            chunk_token_count,
            chunk_token_count,
        ],
    )?;
    // Pairs with j ≥ i sum nothing, so exp gives one there: on the diagonal that
    // is right (a token does not decay its own contribution), and above it the
    // masks below zero it. No entry can overflow.
    let pairwise_decays = graph.unary(UnaryOperation::Exp, &pairwise_logs)?;
    let strict_mask = square_mask(graph, chunking, &lower_strict_ones(chunk_token_count))?;
    Ok((
        graph.binary(
            BinaryOperation::Multiply,
            &pairwise_decays,
            lower_inclusive_mask,
        )?,
        graph.binary(BinaryOperation::Multiply, &pairwise_decays, &strict_mask)?,
    ))
}

/// `(I + A)⁻¹` for strictly lower-triangular `A`, by block doubling: with `X_b`
/// the inverse of every diagonal block of size `b`, `X_2b = X_b − X_b E_b X_b`,
/// where `E_b` keeps only the blocks of `A` that join two halves. Every
/// intermediate is itself a part of the bounded inverse, unlike the powers of
/// `A` a Neumann series would need, which overflow fp16.
fn unit_lower_inverse(
    graph: &mut MilGraph,
    correction_matrix: &GraphValue,
    chunking: GatedDeltaChunking,
) -> Result<GraphValue, MilGraphError> {
    let chunk_token_count = chunking.chunk_token_count();
    let identity_matrix = square_mask(graph, chunking, &identity(chunk_token_count))?;
    let mut block_inverse = identity_matrix;
    let mut block_size = 1;
    while block_size < chunk_token_count {
        let joining_mask = square_mask(
            graph,
            chunking,
            &doubling_off_diagonal_block(chunk_token_count, block_size),
        )?;
        let joining_blocks =
            graph.binary(BinaryOperation::Multiply, correction_matrix, &joining_mask)?;
        let left_product = graph.matmul(&block_inverse, &joining_blocks, false, false)?;
        let coupling = graph.matmul(&left_product, &block_inverse, false, false)?;
        block_inverse = graph.binary(BinaryOperation::Subtract, &block_inverse, &coupling)?;
        block_size *= 2;
    }
    Ok(block_inverse)
}

/// `[W | U] = T [βΓ ⊙ K | β ⊙ V]`, one product for both.
fn chunk_corrections(
    graph: &mut MilGraph,
    chunk_inputs: &ChunkInputs,
    decays: &ChunkDecays,
    chunking: GatedDeltaChunking,
) -> Result<(GraphValue, GraphValue), MilGraphError> {
    let heads = chunking.heads();
    let key_products = graph.matmul(&chunk_inputs.keys, &chunk_inputs.keys, false, true)?;
    let decayed_products = graph.binary(
        BinaryOperation::Multiply,
        &key_products,
        &decays.pairwise_strict,
    )?;
    let correction_matrix = graph.binary(
        BinaryOperation::Multiply,
        &decayed_products,
        &chunk_inputs.update_rates,
    )?;
    let inverse = unit_lower_inverse(graph, &correction_matrix, chunking)?;
    let key_rates = graph.binary(
        BinaryOperation::Multiply,
        &chunk_inputs.update_rates,
        &decays.from_chunk_start,
    )?;
    let rated_keys = graph.binary(BinaryOperation::Multiply, &chunk_inputs.keys, &key_rates)?;
    let rated_values = graph.binary(
        BinaryOperation::Multiply,
        &chunk_inputs.values,
        &chunk_inputs.update_rates,
    )?;
    let joined = graph.concat(&[&rated_keys, &rated_values], 3)?;
    let corrections = graph.matmul(&inverse, &joined, false, false)?;
    let key_corrections = graph.slice_axis(&corrections, 3, 0, heads.key_dimension)?;
    let value_corrections =
        graph.slice_axis(&corrections, 3, heads.key_dimension, heads.value_dimension)?;
    Ok((key_corrections, value_corrections))
}

/// What every chunk's step of the scan reads, stacked over the chunks.
struct ScanSources {
    key_corrections: GraphValue,
    value_corrections: GraphValue,
    keys_to_end: GraphValue,
    whole_chunk_decays: GraphValue,
}

/// The one sequential part: each chunk's `V'` needs the state the previous
/// chunk left, so the chunks are unrolled in order.
fn scan_chunks(
    graph: &mut MilGraph,
    chunk_inputs: &ChunkInputs,
    decays: &ChunkDecays,
    initial_state: &GraphValue,
    chunking: GatedDeltaChunking,
) -> Result<ScannedChunks, MilGraphError> {
    let heads = chunking.heads();
    let (key_corrections, value_corrections) =
        chunk_corrections(graph, chunk_inputs, decays, chunking)?;
    let scan_sources = ScanSources {
        key_corrections,
        value_corrections,
        keys_to_end: graph.binary(
            BinaryOperation::Multiply,
            &chunk_inputs.keys,
            &decays.to_chunk_end,
        )?,
        whole_chunk_decays: decays.whole_chunk_decays.clone(),
    };
    let mut state = graph.reshape(
        initial_state,
        &[
            heads.head_count,
            1,
            heads.value_dimension,
            heads.key_dimension,
        ],
    )?;
    let mut starting_states = Vec::with_capacity(chunking.chunk_count());
    let mut corrected_values = Vec::with_capacity(chunking.chunk_count());
    for chunk_index in 0..chunking.chunk_count() {
        let (corrected, next_state) = scan_one_chunk(graph, &scan_sources, chunk_index, &state)?;
        starting_states.push(state);
        corrected_values.push(corrected);
        state = next_state;
    }
    Ok(ScannedChunks {
        corrected_values: stacked_over_chunks(graph, &corrected_values)?,
        starting_states: stacked_over_chunks(graph, &starting_states)?,
        final_state: state,
    })
}

/// `V' = U − W Sᵀ` and `S_next = Γ_C S + V'ᵀ (exp(γ_C − γ) ⊙ K)` for one chunk.
fn scan_one_chunk(
    graph: &mut MilGraph,
    scan_sources: &ScanSources,
    chunk_index: usize,
    state: &GraphValue,
) -> Result<(GraphValue, GraphValue), MilGraphError> {
    let chunk_key_corrections =
        graph.slice_axis(&scan_sources.key_corrections, 1, chunk_index, 1)?;
    let chunk_value_corrections =
        graph.slice_axis(&scan_sources.value_corrections, 1, chunk_index, 1)?;
    let chunk_keys_to_end = graph.slice_axis(&scan_sources.keys_to_end, 1, chunk_index, 1)?;
    let chunk_decay = graph.slice_axis(&scan_sources.whole_chunk_decays, 1, chunk_index, 1)?;
    let recalled = graph.matmul(&chunk_key_corrections, state, false, true)?;
    let corrected = graph.binary(
        BinaryOperation::Subtract,
        &chunk_value_corrections,
        &recalled,
    )?;
    let state_update = graph.matmul(&corrected, &chunk_keys_to_end, true, false)?;
    let decayed_state = graph.binary(BinaryOperation::Multiply, state, &chunk_decay)?;
    let next_state = graph.binary(BinaryOperation::Add, &decayed_state, &state_update)?;
    Ok((corrected, next_state))
}

fn stacked_over_chunks(
    graph: &mut MilGraph,
    per_chunk_values: &[GraphValue],
) -> Result<GraphValue, MilGraphError> {
    if let [only_chunk] = per_chunk_values {
        return Ok(only_chunk.clone());
    }
    let mut parts = Vec::with_capacity(per_chunk_values.len());
    for per_chunk_value in per_chunk_values {
        parts.push(per_chunk_value);
    }
    graph.concat(&parts, 1)
}

/// `O = (Γ ⊙ Q) S₀ᵀ + (Q Kᵀ ⊙ decay) V'`, back to `[1, H · Dv, 1, N · C]`.
fn chunk_outputs(
    graph: &mut MilGraph,
    chunk_inputs: &ChunkInputs,
    decays: &ChunkDecays,
    scanned: &ScannedChunks,
    chunking: GatedDeltaChunking,
) -> Result<GraphValue, MilGraphError> {
    let heads = chunking.heads();
    let decayed_queries = graph.binary(
        BinaryOperation::Multiply,
        &chunk_inputs.queries,
        &decays.from_chunk_start,
    )?;
    let from_earlier_chunks =
        graph.matmul(&decayed_queries, &scanned.starting_states, false, true)?;
    let query_key_products =
        graph.matmul(&chunk_inputs.queries, &chunk_inputs.keys, false, true)?;
    let within_chunk_weights = graph.binary(
        BinaryOperation::Multiply,
        &query_key_products,
        &decays.pairwise_inclusive,
    )?;
    let from_this_chunk = graph.matmul(
        &within_chunk_weights,
        &scanned.corrected_values,
        false,
        false,
    )?;
    let chunk_major_outputs =
        graph.binary(BinaryOperation::Add, &from_earlier_chunks, &from_this_chunk)?;
    let channel_first = graph.transpose(&chunk_major_outputs, &[0, 3, 1, 2])?;
    graph.reshape(
        &channel_first,
        &[1, heads.value_channels(), 1, chunking.token_count()],
    )
}

#[cfg(test)]
#[path = "gated_delta_chunked_tests.rs"]
mod tests;
