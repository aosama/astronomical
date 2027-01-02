//! Ring-slab and sequence-range slice helpers for `SlotMemory`.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

/// Writes the first `kept_token_count` rows of `(new_keys, new_values)` into
/// the circular sliding-window ring slabs starting at `ring_write_index`.
#[allow(clippy::too_many_arguments)]
pub(super) fn write_ring_prefix(
    runtime: &MlxRuntime,
    stored_keys: &MlxArray,
    stored_values: &MlxArray,
    new_keys: &MlxArray,
    new_values: &MlxArray,
    ring_write_index: i32,
    window_size: i32,
    kept_token_count: i32,
) -> Result<(MlxArray, MlxArray, i32), MlxRuntimeError> {
    let write_start = ring_write_index % window_size;
    let first_chunk_len = kept_token_count.min(window_size - write_start);
    let second_chunk_len = kept_token_count - first_chunk_len;
    let updated_keys = write_ring_slab_prefix(
        runtime,
        stored_keys,
        new_keys,
        write_start,
        first_chunk_len,
        second_chunk_len,
    )?;
    let updated_values = write_ring_slab_prefix(
        runtime,
        stored_values,
        new_values,
        write_start,
        first_chunk_len,
        second_chunk_len,
    )?;
    let next_write_index = if second_chunk_len > 0 {
        second_chunk_len
    } else {
        write_start + first_chunk_len
    };
    Ok((updated_keys, updated_values, next_write_index))
}

fn write_ring_slab_prefix(
    runtime: &MlxRuntime,
    stored_slab: &MlxArray,
    new_slab: &MlxArray,
    write_start: i32,
    first_chunk_len: i32,
    second_chunk_len: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let shape = stored_slab.shape();
    let first = slice_token_range(runtime, new_slab, 0, first_chunk_len)?;
    let updated = runtime.slice_update(
        stored_slab,
        &first,
        &[0, 0, write_start, 0],
        &[shape[0], shape[1], write_start + first_chunk_len, shape[3]],
        &[1, 1, 1, 1],
    )?;
    if second_chunk_len <= 0 {
        return Ok(updated);
    }
    let second = slice_token_range(
        runtime,
        new_slab,
        first_chunk_len,
        first_chunk_len + second_chunk_len,
    )?;
    Ok(runtime.slice_update(
        &updated,
        &second,
        &[0, 0, 0, 0],
        &[shape[0], shape[1], second_chunk_len, shape[3]],
        &[1, 1, 1, 1],
    )?)
}

fn slice_token_range(
    runtime: &MlxRuntime,
    tensor: &MlxArray,
    start: i32,
    stop: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let shape = tensor.shape();
    if start == 0 && stop == shape[2] {
        return Ok(tensor.retain()?);
    }
    Ok(runtime.slice(
        tensor,
        &[0, 0, start, 0],
        &[shape[0], shape[1], stop, shape[3]],
        &[1, 1, 1, 1],
    )?)
}

pub(super) fn slice_contiguous_sequence_range(
    runtime: &MlxRuntime,
    tensor: &MlxArray,
    start: i32,
    stop: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let shape = tensor.shape();
    let sliced = runtime.slice(
        tensor,
        &[0, 0, start, 0],
        &[shape[0], shape[1], stop, shape[3]],
        &[1, 1, 1, 1],
    )?;
    Ok(runtime.build_contiguous_row_major_copy(&sliced)?)
}
