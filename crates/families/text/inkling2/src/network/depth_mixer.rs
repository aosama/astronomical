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
    if let Some(fused) = try_mix_over_depth(runtime, sources, queries)? {
        return Ok(fused);
    }
    mix_over_depth_composed(runtime, sources, queries)
}

fn mix_over_depth_composed(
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

#[cfg(target_os = "macos")]
thread_local! {
    static DEPTH_MIXER_KERNEL: std::cell::OnceCell<Option<mlx_bridge::MlxMetalKernel>> =
        const { std::cell::OnceCell::new() };
}

#[cfg(target_os = "macos")]
fn depth_mixer_geometry(sources: &DepthSources<'_>, queries: &MlxArray) -> Option<(i32, i32, i32)> {
    use mlx_bridge::MlxDtype;
    let dtypes_ok = sources.completed_blocks.dtype() == MlxDtype::Float32
        && sources.normed_partial_block.dtype() == MlxDtype::Float32
        && queries.dtype() == MlxDtype::Float32;
    if !dtypes_ok {
        return None;
    }
    let &[c_blocks, 1, c_tokens, c_hidden] = sources.completed_blocks.shape().as_slice() else {
        return None;
    };
    let &[1, token_count, hidden_size] = sources.normed_partial_block.shape().as_slice() else {
        return None;
    };
    let &[query_count, q_hidden] = queries.shape().as_slice() else {
        return None;
    };
    let bounds_ok = (1..=16).contains(&c_blocks)
        && (1..=32).contains(&token_count)
        && c_tokens == token_count
        && c_hidden == hidden_size
        && query_count > 0
        && q_hidden == hidden_size;
    bounds_ok.then_some((token_count, hidden_size, query_count))
}

#[cfg(target_os = "macos")]
fn try_mix_over_depth(
    runtime: &MlxRuntime,
    sources: &DepthSources<'_>,
    queries: &MlxArray,
) -> Result<Option<MlxArray>, MlxRuntimeError> {
    use mlx_bridge::{MlxDtype, MlxMetalKernelOutput};

    let Some((token_count, hidden_size, query_count)) = depth_mixer_geometry(sources, queries)
    else {
        return Ok(None);
    };
    crate::metal_kernels::with_cached_metal_kernel(
        &DEPTH_MIXER_KERNEL,
        &crate::metal_kernels::ASTRO_FAMILY_INKLING2_DEPTH_MIXER,
        |kernel| {
            let outputs = runtime.apply_metal_kernel(
                kernel,
                &[
                    sources.completed_blocks,
                    sources.normed_partial_block,
                    queries,
                ],
                &[MlxMetalKernelOutput::new(
                    vec![1, token_count, query_count, hidden_size],
                    MlxDtype::Float32,
                )],
                [256, query_count, token_count],
                [256, 1, 1],
                &[],
            )?;
            Ok(outputs.into_iter().next())
        },
    )
}

#[cfg(not(target_os = "macos"))]
fn try_mix_over_depth(
    _runtime: &MlxRuntime,
    _sources: &DepthSources<'_>,
    _queries: &MlxArray,
) -> Result<Option<MlxArray>, MlxRuntimeError> {
    Ok(None)
}

#[cfg(all(test, target_os = "macos"))]
pub(crate) mod depth_mixer_tests {
    use serial_test::file_serial;

    use super::{DepthSources, mix_over_depth_composed, try_mix_over_depth};
    use crate::network::attention::relative_sink_sdpa_kernels::relative_sink_sdpa_kernels_tests::test_mlx_runtime;

    #[test]
    #[file_serial]
    fn should_match_composed_mix_over_depth_in_float32() {
        let runtime = test_mlx_runtime();
        let blocks = 7_i32;
        let tokens = 8_i32;
        let queries_n = 3_i32;
        let hidden = 512_i32;
        let c_vals: Vec<f32> = (0..(blocks * tokens * hidden))
            .map(|i| (((i * 29) % 103) as f32 - 51.0) * 0.02)
            .collect();
        let p_vals: Vec<f32> = (0..(tokens * hidden))
            .map(|i| (((i * 41) % 89) as f32 - 44.0) * 0.02)
            .collect();
        let q_vals: Vec<f32> = (0..(queries_n * hidden))
            .map(|i| (((i * 17) % 67) as f32 - 33.0) * 0.03)
            .collect();
        let completed = runtime
            .array_from_f32(&c_vals, &[blocks, 1, tokens, hidden])
            .expect("completed");
        let partial = runtime
            .array_from_f32(&p_vals, &[1, tokens, hidden])
            .expect("partial");
        let queries = runtime
            .array_from_f32(&q_vals, &[queries_n, hidden])
            .expect("queries");
        let sources = DepthSources {
            completed_blocks: &completed,
            normed_partial_block: &partial,
        };
        let expected = mix_over_depth_composed(&runtime, &sources, &queries).expect("composed");
        let actual = try_mix_over_depth(&runtime, &sources, &queries)
            .expect("fused")
            .expect("kernel active");
        let exp_v = expected.to_vec_f32().expect("exp");
        let act_v = actual.to_vec_f32().expect("act");
        assert_eq!(exp_v.len(), act_v.len());
        let max_diff = exp_v
            .iter()
            .zip(&act_v)
            .map(|(e, a)| (e - a).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff < 1e-5, "depth_mixer max_diff={max_diff}");
    }
}
