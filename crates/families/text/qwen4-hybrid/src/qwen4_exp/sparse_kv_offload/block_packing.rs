//! Contiguous block packing and error-mapping helpers for
//! `OffloadedSparseKvSession`.

use engine_core::astro_ssd_prompt_cache::paged_kv_store::{ContiguousKvBlockBatch, PagedKvStore};
use memory_policy::kv_cache_format::AstroDecoderStateCacheKvFormat;
use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxRuntimeError, RetainedEvaluatedArray};
use text_generation::execution_error::TextExecutionError;

/// Maximum sparse KV blocks transposed and materialized per chunk during
/// post-prefill offload (`2,048` blocks = `65,536` tokens at ratio 32), bounding
/// both MLX transpose workspace and host staging RAM on 400K+ contexts.
pub(super) const OFFLOAD_PACK_CHUNK_BLOCKS: i32 = 2_048;

/// Static geometry and pool sizing for one [`super::session::OffloadedSparseKvSession`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OffloadedSparseKvConfig {
    pub pool_slot_count: usize,
    pub sparse_layer_count: u32,
    pub kv_heads: i32,
    pub tokens_per_block: i32,
    pub head_dim: i32,
    pub dtype: MlxDtype,
    pub kv_format: AstroDecoderStateCacheKvFormat,
}

impl OffloadedSparseKvConfig {
    /// Trailing tensor dimension for packed or unquantized K slabs.
    pub fn key_slab_width(self) -> Result<i32, TextExecutionError> {
        if self.kv_format.is_quantized() {
            let packed_bytes = self
                .kv_format
                .packed_key_bytes_per_head(self.head_dim as usize, 2)
                .ok_or(TextExecutionError::InvalidInput {
                    description: "unsupported head_dim for quantized sparse offload key slab",
                })?;
            Ok(packed_bytes as i32)
        } else {
            Ok(self.head_dim)
        }
    }

    /// Trailing tensor dimension for packed or unquantized V slabs.
    pub fn value_slab_width(self) -> Result<i32, TextExecutionError> {
        if self.kv_format.is_quantized() {
            let packed_bytes = self
                .kv_format
                .packed_value_bytes_per_head(self.head_dim as usize, 2)
                .ok_or(TextExecutionError::InvalidInput {
                    description: "unsupported head_dim for quantized sparse offload value slab",
                })?;
            Ok(packed_bytes as i32)
        } else {
            Ok(self.head_dim)
        }
    }
}

/// Packs and synchronously streams `complete_block_count` prefilled K/V blocks
/// for `layer_index` straight into `paged_store` in bounded chunks so long
/// contexts never queue gigabytes of per-block `Vec<u8>` allocations or emit
/// one `pwrite` syscall per block.
pub(super) fn write_full_kv_blocks_chunked(
    runtime: &MlxRuntime,
    paged_store: &mut PagedKvStore,
    layer_index: u16,
    keys_slab: &MlxArray,
    values_slab: &MlxArray,
    complete_block_count: i32,
    config: OffloadedSparseKvConfig,
) -> Result<(), TextExecutionError> {
    write_full_kv_blocks_with_chunk_size(
        runtime,
        paged_store,
        layer_index,
        keys_slab,
        values_slab,
        complete_block_count,
        config,
        OFFLOAD_PACK_CHUNK_BLOCKS,
    )
}

fn retain_packed_kv_block_range(
    runtime: &MlxRuntime,
    keys_slab: &MlxArray,
    values_slab: &MlxArray,
    start_block: i32,
    block_count: i32,
    config: OffloadedSparseKvConfig,
) -> Result<(RetainedEvaluatedArray, RetainedEvaluatedArray), TextExecutionError> {
    let contiguous_keys = pack_slab_block_range_row_major(
        runtime,
        keys_slab,
        start_block,
        block_count,
        config,
        config.key_slab_width()?,
    )?;
    let contiguous_values = pack_slab_block_range_row_major(
        runtime,
        values_slab,
        start_block,
        block_count,
        config,
        config.value_slab_width()?,
    )?;
    runtime.evaluate_arrays(&[&contiguous_keys, &contiguous_values])?;
    Ok((
        RetainedEvaluatedArray::retain_from(&contiguous_keys)?,
        RetainedEvaluatedArray::retain_from(&contiguous_values)?,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn write_full_kv_blocks_with_chunk_size(
    runtime: &MlxRuntime,
    paged_store: &mut PagedKvStore,
    layer_index: u16,
    keys_slab: &MlxArray,
    values_slab: &MlxArray,
    complete_block_count: i32,
    config: OffloadedSparseKvConfig,
    chunk_blocks_limit: i32,
) -> Result<(), TextExecutionError> {
    if complete_block_count <= 0 {
        return Ok(());
    }
    let chunk_limit = chunk_blocks_limit.max(1);
    let needs_multi_chunk = complete_block_count > chunk_limit;
    let mut start_block = 0_i32;
    while start_block < complete_block_count {
        let chunk_blocks = (complete_block_count - start_block).min(chunk_limit);
        {
            let (keys_retained, values_retained) = retain_packed_kv_block_range(
                runtime,
                keys_slab,
                values_slab,
                start_block,
                chunk_blocks,
                config,
            )?;
            let keys_bytes = keys_retained.as_bytes();
            let values_bytes = values_retained.as_bytes();
            let block_count = chunk_blocks as usize;
            paged_store
                .write_contiguous_kv_blocks_sync(ContiguousKvBlockBatch {
                    layer_index,
                    first_block_id: start_block as u32,
                    block_count,
                    keys_bytes,
                    key_block_bytes: keys_bytes.len() / block_count,
                    values_bytes,
                    value_block_bytes: values_bytes.len() / block_count,
                })
                .map_err(store_err_to_exec)?;
        }
        start_block += chunk_blocks;
        if needs_multi_chunk && start_block < complete_block_count {
            let _ = runtime.clear_mlx_buffer_cache();
        }
    }
    Ok(())
}

pub(super) fn extract_contiguous_block_payloads(
    runtime: &MlxRuntime,
    keys_slab: &MlxArray,
    values_slab: &MlxArray,
    complete_block_count: i32,
    config: OffloadedSparseKvConfig,
) -> Result<Vec<Vec<u8>>, TextExecutionError> {
    let (keys_retained, values_retained) = retain_packed_kv_block_range(
        runtime,
        keys_slab,
        values_slab,
        0,
        complete_block_count,
        config,
    )?;
    let keys_bytes = keys_retained.as_bytes();
    let values_bytes = values_retained.as_bytes();
    let key_block_bytes = keys_bytes.len() / (complete_block_count as usize);
    let value_block_bytes = values_bytes.len() / (complete_block_count as usize);
    let mut payloads = Vec::with_capacity(complete_block_count as usize);
    for block_index in 0..(complete_block_count as usize) {
        let key_start = block_index * key_block_bytes;
        let value_start = block_index * value_block_bytes;
        let mut combined = Vec::with_capacity(key_block_bytes + value_block_bytes);
        combined.extend_from_slice(&keys_bytes[key_start..key_start + key_block_bytes]);
        combined.extend_from_slice(&values_bytes[value_start..value_start + value_block_bytes]);
        payloads.push(combined);
    }
    Ok(payloads)
}

fn pack_slab_block_range_row_major(
    runtime: &MlxRuntime,
    slab: &MlxArray,
    start_block: i32,
    block_count: i32,
    config: OffloadedSparseKvConfig,
    trailing_width: i32,
) -> Result<MlxArray, TextExecutionError> {
    let start_token = start_block * config.tokens_per_block;
    let end_token = (start_block + block_count) * config.tokens_per_block;
    let slice = slice_token_range(
        runtime,
        slab,
        start_token,
        end_token,
        config,
        trailing_width,
    )?;
    let grouped = runtime.transpose_axes(
        &runtime.reshape(
            &slice,
            &[
                config.kv_heads,
                block_count,
                config.tokens_per_block,
                trailing_width,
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
    let sliced_keys = slice_token_range(
        runtime,
        keys,
        start_token,
        end_token,
        config,
        config.key_slab_width()?,
    )?;
    let sliced_values = slice_token_range(
        runtime,
        values,
        start_token,
        end_token,
        config,
        config.value_slab_width()?,
    )?;
    runtime.evaluate_arrays(&[&sliced_keys, &sliced_values])?;
    Ok((Some(sliced_keys), Some(sliced_values)))
}

fn slice_token_range(
    runtime: &MlxRuntime,
    tensor: &MlxArray,
    start_token: i32,
    end_token: i32,
    config: OffloadedSparseKvConfig,
    trailing_width: i32,
) -> Result<MlxArray, TextExecutionError> {
    Ok(runtime.slice(
        tensor,
        &[0, 0, start_token, 0],
        &[1, config.kv_heads, end_token, trailing_width],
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
