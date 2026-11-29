//! Attention over depth: a learned softmax mixture of the completed
//! residual blocks and the block still being summed.
//!
//! Inkling has no plain residual stream. Each attention input, each expert
//! input, each loop message and the final output is such a mixture.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::array_helpers::float32_scalar;

/// Mixes the depth sources once per query.
///
/// `completed_blocks` is `[block_count, 1, tokens, hidden]` and
/// `normed_partial` is `[1, tokens, hidden]`, both unit-RMS float32. The
/// caller normalizes the partial block, because some callers already hold
/// it normalized and normalizing twice would change the mixture.
/// `queries` is `[query_count, hidden]`; the mixtures are
/// `[1, tokens, query_count, hidden]`.
pub(crate) fn depth_attention(
    runtime: &MlxRuntime,
    completed_blocks: &MlxArray,
    normed_partial: &MlxArray,
    queries: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    let partial_block = runtime.expand_dims(normed_partial, 0)?;
    let depth_sources = runtime.concatenate_axis(&[completed_blocks, &partial_block], 0)?;
    // Sources move beside the hidden axis so one matrix product scores every
    // source against every query.
    let sources_per_token = runtime.transpose_axes(&depth_sources, &[1, 2, 0, 3])?;
    let hidden_size = sources_per_token.shape()[3];
    let score_scale = float32_scalar(runtime, (hidden_size as f32).powf(-0.5))?;
    let queries_transposed = runtime.transpose_axes(queries, &[1, 0])?;
    let scores = runtime.multiply(
        &runtime.matmul(&sources_per_token, &queries_transposed)?,
        &score_scale,
    )?;
    // The reference asks for the precise softmax here: a handful of sources
    // with close scores is where the fast one loses digits.
    let source_weights = runtime.softmax_axes(&scores, &[-2], true)?;
    let weights_per_query = runtime.swapaxes(&source_weights, -1, -2)?;
    Ok(runtime.matmul(&weights_per_query, &sources_per_token)?)
}
