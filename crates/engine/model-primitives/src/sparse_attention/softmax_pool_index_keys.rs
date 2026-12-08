//! Rust launcher for `astro_primitive_softmax_pool_index_keys.metal`.

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::metal_kernel_declaration::declare_metal_kernel;
use crate::metal_kernel_template::{dtype as template_dtype, integer as template_integer};
use crate::metal_kernels::ASTRO_PRIMITIVE_SOFTMAX_POOL_INDEX_KEYS;

use super::validation::{
    SIMD_WIDTH, SingleOutputKernelLaunch, invoke_single_output_metal_kernel,
    sparse_attention_geometry_error, validate_supported_activation_dtype,
};

const OPERATION: &str = "softmax pool sparse index keys";

/// Maximum compression ratio supported by the register-resident score array in
/// `astro_primitive_softmax_pool_index_keys.metal`.
pub const MAX_SOFTMAX_POOL_COMPRESS_RATIO: i32 = 32;

/// Declares the reusable `astro_primitive_softmax_pool_index_keys` Metal kernel.
pub fn softmax_pool_index_keys_kernel() -> Result<MlxMetalKernel, MlxRuntimeError> {
    declare_metal_kernel(&ASTRO_PRIMITIVE_SOFTMAX_POOL_INDEX_KEYS, &[])
}

/// Pools consecutive complete `compress_ratio`-token windows of `raw_keys`
/// (`[batch, total_tokens, head_dim]`) using per-layer learned probe
/// `probe_query` (`[head_dim]`).
///
/// Unfinished trailing tokens (`total_tokens % compress_ratio`) are strictly
/// excluded so pooling never leaks future-block statistics.
pub fn softmax_pool_index_keys(
    runtime: &MlxRuntime,
    kernel: &MlxMetalKernel,
    raw_keys: &MlxArray,
    probe_query: &MlxArray,
    compress_ratio: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let geometry = validate_inputs(raw_keys, probe_query, compress_ratio)?;
    let complete_blocks = geometry.total_tokens / compress_ratio;
    let output_shape = [geometry.batch_size, complete_blocks, geometry.head_dim];
    if geometry.batch_size == 0 || complete_blocks == 0 {
        return Ok(runtime.zeros(&output_shape, geometry.dtype)?);
    }

    let inv_sqrt_d = 1.0_f32 / (geometry.head_dim as f32).sqrt();
    let inv_sqrt_d_scalar = runtime.array_from_f32(&[inv_sqrt_d], &[])?;
    let template = [
        template_dtype("T", geometry.dtype),
        template_integer("D", geometry.head_dim),
        template_integer("COMPRESS", compress_ratio),
    ];
    invoke_single_output_metal_kernel(
        runtime,
        SingleOutputKernelLaunch {
            kernel,
            inputs: &[raw_keys, probe_query, &inv_sqrt_d_scalar],
            output_shape: output_shape.to_vec(),
            output_dtype: geometry.dtype,
            grid: [SIMD_WIDTH, complete_blocks, geometry.batch_size],
            threadgroup: [SIMD_WIDTH, 1, 1],
            template: &template,
            operation: OPERATION,
        },
    )
}

struct SoftmaxPoolGeometry {
    batch_size: i32,
    total_tokens: i32,
    head_dim: i32,
    dtype: MlxDtype,
}

fn validate_inputs(
    raw_keys: &MlxArray,
    probe_query: &MlxArray,
    compress_ratio: i32,
) -> Result<SoftmaxPoolGeometry, MlxRuntimeError> {
    let raw_shape = raw_keys.shape();
    let probe_shape = probe_query.shape();
    if raw_shape.len() != 3 {
        return Err(sparse_attention_geometry_error(
            OPERATION,
            "raw_keys must have shape [batch, total_tokens, head_dim]",
        ));
    }
    if probe_shape.len() != 1 {
        return Err(sparse_attention_geometry_error(
            OPERATION,
            "probe_query must have shape [head_dim]",
        ));
    }
    let batch_size = raw_shape[0];
    let total_tokens = raw_shape[1];
    let head_dim = raw_shape[2];
    if probe_shape[0] != head_dim {
        return Err(sparse_attention_geometry_error(
            OPERATION,
            "probe_query length must match raw_keys head_dim",
        ));
    }
    if head_dim <= 0 || head_dim % SIMD_WIDTH != 0 {
        return Err(sparse_attention_geometry_error(
            OPERATION,
            "raw_keys head_dim must be a positive multiple of 32",
        ));
    }
    if compress_ratio <= 0 || compress_ratio > MAX_SOFTMAX_POOL_COMPRESS_RATIO {
        return Err(sparse_attention_geometry_error(
            OPERATION,
            "compress_ratio must be in 1..=MAX_SOFTMAX_POOL_COMPRESS_RATIO",
        ));
    }
    let dtype = raw_keys.dtype();
    validate_supported_activation_dtype(
        dtype,
        OPERATION,
        "raw_keys dtype must be BFloat16, Float16, or Float32",
    )?;
    if probe_query.dtype() != dtype {
        return Err(sparse_attention_geometry_error(
            OPERATION,
            "probe_query dtype must match raw_keys dtype",
        ));
    }
    Ok(SoftmaxPoolGeometry {
        batch_size,
        total_tokens,
        head_dim,
        dtype,
    })
}
