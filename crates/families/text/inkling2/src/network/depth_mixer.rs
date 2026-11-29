//! Mixing over depth: a learned softmax mixture of the completed residual
//! blocks and the block still being summed.
//!
//! The model has no plain residual stream. Each attention input, each
//! expert input, each loop message and the final output is such a mixture.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::array_ops::select_along_axis;
use super::precision::wide_scalar;
use super::tensors::TensorScope;
use super::weight_arrays::WeightArrays;

/// The blocks a mixture is drawn from.
pub(crate) struct DepthSources<'rows> {
    /// `[block_count, 1, tokens, hidden]`, unit-RMS and wide.
    pub(crate) completed_blocks: &'rows MlxArray,
    /// `[1, tokens, hidden]`, unit-RMS and wide. The caller normalizes it,
    /// because some callers already hold it normalized and normalizing
    /// twice would change the mixture.
    pub(crate) normed_partial_block: &'rows MlxArray,
}

/// One or more learned queries, each producing one mixture.
pub(crate) struct DepthMixer {
    /// `[query_count, hidden]`.
    queries: MlxArray,
}

impl DepthMixer {
    /// Queries are stored as one row or several; `name` is the tensor.
    pub(crate) fn load(
        tensors: &TensorScope<'_, '_>,
        name: &str,
        hidden_size: i32,
    ) -> Result<Self, MlxRuntimeError> {
        let stored_queries = tensors.required(name)?;
        Ok(Self {
            queries: tensors
                .runtime()
                .reshape(&stored_queries, &[-1, hidden_size])?,
        })
    }

    pub(crate) fn query_count(&self) -> i32 {
        self.queries.shape()[0]
    }

    /// One mixture per query, `[1, tokens, query_count, hidden]`.
    pub(crate) fn mixtures(
        &self,
        runtime: &MlxRuntime,
        sources: &DepthSources<'_>,
    ) -> Result<MlxArray, MlxRuntimeError> {
        mix_over_depth(runtime, sources, &self.queries)
    }

    /// The mixture of one query, `[1, tokens, hidden]`.
    pub(crate) fn mixture(
        &self,
        runtime: &MlxRuntime,
        sources: &DepthSources<'_>,
        query_index: i32,
    ) -> Result<MlxArray, MlxRuntimeError> {
        select_along_axis(runtime, &self.mixtures(runtime, sources)?, 2, query_index)
    }
}

impl WeightArrays for DepthMixer {
    fn append_weight_arrays<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        arrays.push(&self.queries);
    }
}

/// Mixes the sources once per row of `queries` (`[query_count, hidden]`);
/// `[1, tokens, query_count, hidden]`.
pub(crate) fn mix_over_depth(
    runtime: &MlxRuntime,
    sources: &DepthSources<'_>,
    queries: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    let partial_block = runtime.expand_dims(sources.normed_partial_block, 0)?;
    let depth_sources = runtime.concatenate_axis(&[sources.completed_blocks, &partial_block], 0)?;
    // Sources move beside the hidden axis so one matrix product scores every
    // source against every query.
    let sources_per_token = runtime.transpose_axes(&depth_sources, &[1, 2, 0, 3])?;
    let hidden_size = sources_per_token.shape()[3];
    let score_scale = wide_scalar(runtime, (hidden_size as f32).powf(-0.5))?;
    let queries_transposed = runtime.transpose_axes(queries, &[1, 0])?;
    let scores = runtime.multiply(
        &runtime.matmul(&sources_per_token, &queries_transposed)?,
        &score_scale,
    )?;
    // The precise softmax: a handful of sources with close scores is where
    // the fast one loses digits.
    let source_weights = runtime.softmax_axes(&scores, &[-2], true)?;
    let weights_per_query = runtime.swapaxes(&source_weights, -1, -2)?;
    Ok(runtime.matmul(&weights_per_query, &sources_per_token)?)
}
