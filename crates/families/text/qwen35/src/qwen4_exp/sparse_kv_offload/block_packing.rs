//! Contiguous block packing and error-mapping helpers for
//! `OffloadedSparseKvSession`.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxRuntimeError, RetainedEvaluatedArray};
use text_generation::execution_error::TextExecutionError;

use super::session::OffloadedSparseKvConfig;

pub(super) fn extract_contiguous_block_payloads(
    runtime: &MlxRuntime,
    keys_slab: &MlxArray,
    values_slab: &MlxArray,
    complete_block_count: i32,
    config: OffloadedSparseKvConfig,
) -> Result<Vec<Vec<u8>>, TextExecutionError> {
    let contiguous_keys =
        pack_slab_blocks_row_major(runtime, keys_slab, complete_block_count, config)?;
    let contiguous_values =
        pack_slab_blocks_row_major(runtime, values_slab, complete_block_count, config)?;
    runtime.evaluate_arrays(&[&contiguous_keys, &contiguous_values])?;
    let keys_retained = RetainedEvaluatedArray::retain_from(&contiguous_keys)?;
    let values_retained = RetainedEvaluatedArray::retain_from(&contiguous_values)?;
    let keys_bytes = keys_retained.as_bytes();
    let values_bytes = values_retained.as_bytes();
    let half_block_bytes = keys_bytes.len() / (complete_block_count as usize);
    let mut payloads = Vec::with_capacity(complete_block_count as usize);
    for block_index in 0..(complete_block_count as usize) {
        let start = block_index * half_block_bytes;
        let end = start + half_block_bytes;
        let mut combined = Vec::with_capacity(half_block_bytes * 2);
        combined.extend_from_slice(&keys_bytes[start..end]);
        combined.extend_from_slice(&values_bytes[start..end]);
        payloads.push(combined);
    }
    Ok(payloads)
}

fn pack_slab_blocks_row_major(
    runtime: &MlxRuntime,
    slab: &MlxArray,
    complete_block_count: i32,
    config: OffloadedSparseKvConfig,
) -> Result<MlxArray, TextExecutionError> {
    let complete_tokens = complete_block_count * config.tokens_per_block;
    let prefix = slice_token_range(runtime, slab, 0, complete_tokens, config)?;
    let grouped = runtime.transpose_axes(
        &runtime.reshape(
            &prefix,
            &[
                config.kv_heads,
                complete_block_count,
                config.tokens_per_block,
                config.head_dim,
            ],
        )?,
        &[1, 0, 2, 3],
    )?;
    // Reshaping the non-contiguous transposed view to 1D forces MLX to
    // materialize contiguous row-major `[block, kv_head, tok, dim]` storage.
    Ok(runtime.reshape(&grouped, &[-1])?)
}

pub(super) fn slice_evaluated_tail_pair(
    runtime: &MlxRuntime,
    keys: &MlxArray,
    values: &MlxArray,
    start_token: i32,
    end_token: i32,
    config: OffloadedSparseKvConfig,
) -> Result<(Option<MlxArray>, Option<MlxArray>), TextExecutionError> {
    if end_token <= start_token {
        return Ok((None, None));
    }
    let sliced_keys = slice_token_range(runtime, keys, start_token, end_token, config)?;
    let sliced_values = slice_token_range(runtime, values, start_token, end_token, config)?;
    runtime.evaluate_arrays(&[&sliced_keys, &sliced_values])?;
    Ok((Some(sliced_keys), Some(sliced_values)))
}

fn slice_token_range(
    runtime: &MlxRuntime,
    tensor: &MlxArray,
    start_token: i32,
    end_token: i32,
    config: OffloadedSparseKvConfig,
) -> Result<MlxArray, TextExecutionError> {
    Ok(runtime.slice(
        tensor,
        &[0, 0, start_token, 0],
        &[1, config.kv_heads, end_token, config.head_dim],
        &[1, 1, 1, 1],
    )?)
}

pub(super) fn dtype_element_bytes(dtype: MlxDtype) -> Result<u32, TextExecutionError> {
    match dtype {
        MlxDtype::BFloat16 | MlxDtype::Float16 => Ok(2),
        MlxDtype::Float32 => Ok(4),
        MlxDtype::UInt8 | MlxDtype::Int8 => Ok(1),
        _ => Err(TextExecutionError::InvalidInput {
            description: "unsupported sparse KV dtype",
        }),
    }
}

pub(super) fn pool_err_to_exec(
    err: engine_core::astro_decoder_state_cache::sparse_kv_pool::SparseKvPoolError,
) -> TextExecutionError {
    TextExecutionError::Runtime(MlxRuntimeError::RuntimeOperation {
        operation: "sparse KV pool operation",
        description: err.to_string(),
    })
}

pub(super) fn store_err_to_exec(
    err: engine_core::astro_ssd_prompt_cache::paged_kv_store::PagedKvStoreError,
) -> TextExecutionError {
    TextExecutionError::Runtime(MlxRuntimeError::RuntimeOperation {
        operation: "paged KV store operation",
        description: err.to_string(),
    })
}
