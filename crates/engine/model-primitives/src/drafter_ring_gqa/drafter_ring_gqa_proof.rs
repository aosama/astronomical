//! Startup GPU capability proof for template-generalized [`DrafterRingGqaKernels`]
//! (`HEAD_DIM in {64, 128, 256}`, `GQA_RATIO in {1, 2, 4, 8, 16}`, `#3590`).

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::drafter_ring_gqa_kernel::{
    DrafterRingGqaInputs, DrafterRingGqaKernels, drafter_ring_gqa,
    is_supported_drafter_ring_gqa_geometry,
};

/// Declares and GPU-proves [`DrafterRingGqaKernels`] across both `BFloat16` and
/// `Float16` when `(head_dimension, query_heads, kv_heads, sliding_window)`
/// matches the supported circular ring-GQA contract (`#3590`).
pub fn declare_and_prove_drafter_ring_gqa_kernels(
    runtime: &MlxRuntime,
    head_dimension: i32,
    query_heads: i32,
    kv_heads: i32,
    sliding_window: Option<i32>,
) -> Result<Option<DrafterRingGqaKernels>, MlxRuntimeError> {
    if !is_supported_drafter_ring_gqa_geometry(head_dimension, query_heads, kv_heads)
        || !sliding_window.is_some_and(|window| window > 1)
        || !mlx_bridge::metal_is_available().unwrap_or(false)
    {
        return Ok(None);
    }
    let kernels = DrafterRingGqaKernels::declare()?;
    for dtype in [MlxDtype::BFloat16, MlxDtype::Float16] {
        let proven = prove_drafter_ring_gqa_kernels(
            runtime,
            &kernels,
            dtype,
            head_dimension,
            query_heads,
            kv_heads,
        )
        .unwrap_or(false);
        if !proven {
            return Ok(None);
        }
    }
    // Clear load-time probe dispatches so runtime telemetry only reflects served traffic.
    kernels.reset_telemetry();
    Ok(Some(kernels))
}

/// Verifies that `DrafterRingGqaKernels` compiles and matches
/// `masked_scaled_dot_product_attention` on the active Metal GPU across a
/// wrapped circular KV ring (`write_cursor > 0`, `filled == capacity`) for
/// `(dtype, head_dimension, query_heads, kv_heads)`.
pub fn prove_drafter_ring_gqa_kernels(
    runtime: &MlxRuntime,
    kernels: &DrafterRingGqaKernels,
    dtype: MlxDtype,
    head_dimension: i32,
    query_heads: i32,
    kv_heads: i32,
) -> Result<bool, MlxRuntimeError> {
    if !matches!(dtype, MlxDtype::BFloat16 | MlxDtype::Float16)
        || !is_supported_drafter_ring_gqa_geometry(head_dimension, query_heads, kv_heads)
    {
        return Ok(false);
    }
    let (capacity, write_cursor, query_rows) = (7_i32, 4_i32, 4_i32);
    let queries = deterministic_half_tensor(
        runtime,
        &[1, query_heads, query_rows, head_dimension],
        0.5,
        dtype,
    )?;
    let ring_keys = deterministic_half_tensor(
        runtime,
        &[1, kv_heads, capacity, head_dimension],
        1.1,
        dtype,
    )?;
    let ring_values = deterministic_half_tensor(
        runtime,
        &[1, kv_heads, capacity, head_dimension],
        1.9,
        dtype,
    )?;
    let block_keys = deterministic_half_tensor(
        runtime,
        &[1, kv_heads, query_rows, head_dimension],
        2.7,
        dtype,
    )?;
    let block_values = deterministic_half_tensor(
        runtime,
        &[1, kv_heads, query_rows, head_dimension],
        3.3,
        dtype,
    )?;
    let scale = (head_dimension as f32).sqrt().recip();

    let ring_output = drafter_ring_gqa(
        runtime,
        kernels,
        &DrafterRingGqaInputs {
            block_queries: &queries,
            ring_keys: &ring_keys,
            ring_values: &ring_values,
            block_keys: &block_keys,
            block_values: &block_values,
            filled_count: capacity,
            write_cursor,
            block_row_offset: 0,
            block_is_causal: false,
            trained_block_row_count: query_rows,
            logit_scale: scale,
        },
    )?;
    let reference = reference_wrapped_ring_sdpa(
        runtime,
        &queries,
        (&ring_keys, &ring_values),
        (&block_keys, &block_values),
        (capacity, write_cursor, query_rows),
        scale,
    )?;
    let tolerance = if dtype == MlxDtype::BFloat16 {
        5e-3_f32
    } else {
        2e-3_f32
    };
    outputs_agree_within(runtime, &ring_output, &reference, tolerance)
}

fn reference_wrapped_ring_sdpa(
    runtime: &MlxRuntime,
    queries: &MlxArray,
    (ring_keys, ring_values): (&MlxArray, &MlxArray),
    (block_keys, block_values): (&MlxArray, &MlxArray),
    (capacity, write_cursor, query_rows): (i32, i32, i32),
    scale: f32,
) -> Result<MlxArray, MlxRuntimeError> {
    let shape = ring_keys.shape();
    let (kv_heads, head_dim) = (shape[1], shape[3]);
    let tail_k = runtime.slice(
        ring_keys,
        &[0, 0, write_cursor, 0],
        &[1, kv_heads, capacity, head_dim],
        &[1, 1, 1, 1],
    )?;
    let head_k = runtime.slice(
        ring_keys,
        &[0, 0, 0, 0],
        &[1, kv_heads, write_cursor, head_dim],
        &[1, 1, 1, 1],
    )?;
    let tail_v = runtime.slice(
        ring_values,
        &[0, 0, write_cursor, 0],
        &[1, kv_heads, capacity, head_dim],
        &[1, 1, 1, 1],
    )?;
    let head_v = runtime.slice(
        ring_values,
        &[0, 0, 0, 0],
        &[1, kv_heads, write_cursor, head_dim],
        &[1, 1, 1, 1],
    )?;
    let combined_k = runtime.concatenate_axis(&[&tail_k, &head_k, block_keys], 2)?;
    let combined_v = runtime.concatenate_axis(&[&tail_v, &head_v, block_values], 2)?;
    let total_kv = capacity + query_rows;
    let mut mask_vals = Vec::with_capacity((query_rows * total_kv) as usize);
    for q_row in 0..query_rows {
        let first_ctx = (capacity + q_row - capacity).max(0);
        for kv_col in 0..total_kv {
            let visible = kv_col >= first_ctx;
            mask_vals.push(if visible { 1.0_f32 } else { 0.0_f32 });
        }
    }
    let zero = runtime.zeros(&[1], MlxDtype::Float32)?;
    let mask = runtime.greater(
        &runtime.array_from_f32(&mask_vals, &[1, 1, query_rows, total_kv])?,
        &zero,
    )?;
    Ok(runtime.masked_scaled_dot_product_attention(
        queries,
        &combined_k,
        &combined_v,
        scale,
        &mask,
    )?)
}

fn deterministic_half_tensor(
    runtime: &MlxRuntime,
    shape: &[i32],
    phase: f32,
    dtype: MlxDtype,
) -> Result<MlxArray, MlxRuntimeError> {
    let count: usize = shape.iter().map(|&dim| dim as usize).product();
    let values: Vec<f32> = (0..count)
        .map(|idx| ((idx as f32) * 0.031 + phase).sin() * 0.45)
        .collect();
    Ok(runtime.astype(&runtime.array_from_f32(&values, shape)?, dtype)?)
}

fn outputs_agree_within(
    runtime: &MlxRuntime,
    actual: &MlxArray,
    expected: &MlxArray,
    tolerance: f32,
) -> Result<bool, MlxRuntimeError> {
    let actual_f32 = runtime.astype(actual, MlxDtype::Float32)?;
    let expected_f32 = runtime.astype(expected, MlxDtype::Float32)?;
    runtime.evaluate_arrays(&[&actual_f32, &expected_f32])?;
    let lhs = actual_f32.to_vec_f32()?;
    let rhs = expected_f32.to_vec_f32()?;
    Ok(lhs.len() == rhs.len()
        && lhs
            .iter()
            .zip(&rhs)
            .all(|(a, b)| a.is_finite() && b.is_finite() && (a - b).abs() <= tolerance))
}
