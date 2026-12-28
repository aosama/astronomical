//! Draft-tree post-verification state commit helpers (`#3573`): full-attention
//! KV truncation/rewrite and zero-dispatch lazy rank-`a` Gated DeltaNet staging.

use mlx_bridge::{MlxArray, MlxMetalKernel};
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;

use crate::astro_decoder_state_cache::{
    ConvolutionState, FullAttentionKeyValueState, GatedDeltaRecurrentState,
    PendingGatedDeltaRankACommit,
};
use crate::model_math::gated_delta_tree::qwen3_5_gated_delta_fold_deltas;

use super::TreeLayerRows;

/// Returns whether `kept_row_positions` is a non-empty contiguous prefix
/// `0..k`, meaning linear-chain tree rows already sit in place in KV storage.
pub fn is_contiguous_row_prefix(kept_row_positions: &[usize]) -> bool {
    !kept_row_positions.is_empty()
        && kept_row_positions
            .iter()
            .enumerate()
            .all(|(position, &row_index)| row_index == position)
}

/// Commits `kept_row_positions` into `attention`: for a contiguous prefix `0..k`
/// already written at `context_offset..context_offset + k`, truncating the
/// logical offset avoids two `take_axis` gathers and two full-slab `SliceUpdate`
/// launches; branching commits gather and rewrite in order.
pub fn commit_tree_key_value_rows(
    runtime: &MlxRuntime,
    attention: &mut FullAttentionKeyValueState,
    rotated_keys: &MlxArray,
    transposed_values: &MlxArray,
    kept_row_positions: &[usize],
    kept_row_indices: &MlxArray,
    context_offset: i32,
) -> Result<bool, TextExecutionError> {
    let is_prefix = is_contiguous_row_prefix(kept_row_positions);
    if let Some(target_offset) = i32::try_from(kept_row_positions.len())
        .ok()
        .filter(|_| is_prefix)
        .and_then(|count| context_offset.checked_add(count))
        .filter(|&end_offset| attention.offset_tokens() >= end_offset)
    {
        attention.truncate_to_offset(target_offset)?;
    } else {
        attention.truncate_to_offset(context_offset)?;
        attention.update_and_fetch(
            runtime,
            &runtime.take_axis(rotated_keys, kept_row_indices, 2)?,
            &runtime.take_axis(transposed_values, kept_row_indices, 2)?,
            context_offset,
        )?;
    }
    Ok(is_prefix)
}

/// Advances the DeltaNet convolution window and stages a zero-dispatch
/// `PendingGatedDeltaRankACommit` consumed by the next draft-tree round's
/// prologue-fused verification kernel (`#3573`), alongside a lazy zero-shuffle
/// `fold_deltas` fallback array for turn end or persistence.
pub(super) fn commit_linear_attention(
    runtime: &MlxRuntime,
    fold_deltas_kernel: &MlxMetalKernel,
    linear_rows: TreeLayerRows,
    kept_row_positions: &[usize],
    kept_rows: &MlxArray,
    stage_lazy_prologue_commit: bool,
    (convolution_state, recurrent_state): (&mut ConvolutionState, &mut GatedDeltaRecurrentState),
) -> Result<(), TextExecutionError> {
    let TreeLayerRows::LinearAttention {
        mixed_queries_keys_values,
        keys,
        decays,
        deltas,
    } = linear_rows
    else {
        return Err(TextExecutionError::InvalidInput {
            description: "a DeltaNet commit needs DeltaNet rows",
        });
    };
    let kept_count = kept_rows.shape()[0];
    let kept_convolution_inputs = select_kept_convolution_inputs(
        runtime,
        &mixed_queries_keys_values,
        kept_row_positions,
        kept_rows,
        kept_count,
    )?;
    convolution_state.update(runtime, &kept_convolution_inputs, kept_count)?;
    apply_recurrent_delta_commit(
        runtime,
        fold_deltas_kernel,
        recurrent_state,
        (keys, decays, deltas),
        kept_rows,
        stage_lazy_prologue_commit,
    )
}

/// For contiguous linear prefixes (`0..k`, 100% of Qwen 4 / MoE rounds), a
/// zero-copy slice avoids a `take_axis` gather kernel launch on each of the
/// 30 DeltaNet layers.
fn select_kept_convolution_inputs(
    runtime: &MlxRuntime,
    mixed_queries_keys_values: &MlxArray,
    kept_row_positions: &[usize],
    kept_rows: &MlxArray,
    kept_count: i32,
) -> Result<MlxArray, TextExecutionError> {
    if is_contiguous_row_prefix(kept_row_positions) {
        let channel_count = mixed_queries_keys_values.shape()[2];
        return Ok(runtime.slice(
            mixed_queries_keys_values,
            &[0, 0, 0],
            &[1, kept_count, channel_count],
            &[1, 1, 1],
        )?);
    }
    Ok(runtime.take_axis(mixed_queries_keys_values, kept_rows, 1)?)
}

fn apply_recurrent_delta_commit(
    runtime: &MlxRuntime,
    fold_deltas_kernel: &MlxMetalKernel,
    recurrent_state: &mut GatedDeltaRecurrentState,
    (keys, decays, deltas): (MlxArray, MlxArray, MlxArray),
    kept_rows: &MlxArray,
    stage_lazy_prologue_commit: bool,
) -> Result<(), TextExecutionError> {
    let base_state = recurrent_state.current_or_zero(runtime)?;
    let pending = PendingGatedDeltaRankACommit {
        base_state,
        keys,
        decays,
        deltas,
        kept_rows: kept_rows.retain()?,
    };
    let folded_state = qwen3_5_gated_delta_fold_deltas(runtime, fold_deltas_kernel, &pending)?;
    if stage_lazy_prologue_commit {
        recurrent_state.set_next_with_lazy_commit(folded_state, pending);
    } else {
        recurrent_state.set_next(folded_state);
    }
    Ok(())
}
