//! One drafter layer's attention: block rows attend to the kept context of
//! fused target taps and to each other.
//!
//! Context keys are rotated at their own absolute positions as they arrive,
//! then kept; the block's queries and keys sit just after the newest context
//! row. Both follow z-lab's `DFlashAttention`.

use mlx_bridge::{MlxArray, MlxDtype};
use model_primitives::drafter_ring_gqa::{
    DrafterRingGqaInputs, DrafterRingGqaKernels, drafter_ring_gqa,
    is_supported_drafter_ring_gqa_geometry,
};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::drafter_configuration::DFlashDrafterConfiguration;
use super::drafter_context_state::DrafterLayerContextState;
use super::drafter_linear::DrafterLinear;
use super::drafter_weights::DrafterLayerWeights;

/// Bounded across-round cache of device-built drafter attention masks.
///
/// Once a request's drafter context reaches `sliding_window - 1` rows (2,047),
/// every subsequent round asks for the exact same `[block_rows, 2,055]` mask;
/// persisting up to ` MAXIMUM_MEMOIZED_ATTENTION_MASKS` entries on
/// `DrafterContextStates` eliminates 16 mask-building GPU kernel launches per
/// round without unbounded growth while context is still warming up.
const MAXIMUM_MEMOIZED_ATTENTION_MASKS: usize = 8;

#[derive(Default)]
pub(super) struct DrafterAttentionMaskMemo {
    entries: Vec<(AttentionMaskKey, MlxArray)>,
}

impl DrafterAttentionMaskMemo {
    pub(super) fn new() -> Self {
        Self {
            entries: Vec::with_capacity(MAXIMUM_MEMOIZED_ATTENTION_MASKS),
        }
    }

    #[must_use]
    pub(super) fn payload_byte_count(&self) -> u64 {
        self.entries
            .iter()
            .map(|(_, mask)| u64::try_from(mask.byte_count()).unwrap_or(0))
            .fold(0, u64::saturating_add)
    }

    fn get_or_build(
        &mut self,
        runtime: &MlxRuntime,
        key: AttentionMaskKey,
    ) -> Result<MlxArray, MlxRuntimeError> {
        if let Some((_, memoized_mask)) =
            self.entries.iter().find(|(entry_key, _)| *entry_key == key)
        {
            return Ok(memoized_mask.retain()?);
        }
        let built_mask = build_device_additive_mask(runtime, key)?;
        if self.entries.len() >= MAXIMUM_MEMOIZED_ATTENTION_MASKS {
            self.entries.remove(0);
        }
        self.entries.push((key, built_mask.retain()?));
        Ok(built_mask)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AttentionMaskKey {
    kept_row_count: i32,
    block_row_count: i32,
    sliding_window: Option<i32>,
    block_is_causal: bool,
    trained_block_row_count: i32,
    dtype: MlxDtype,
}

/// The rows one layer's attention reads this round.
pub struct BlockAttentionRows<'rows> {
    /// [1, L, H]: the block, already normalized (and convolved, for DFlash2).
    pub block_rows: &'rows MlxArray,
    /// [1, S, H]: this round's fused target context.
    pub fused_context_rows: &'rows MlxArray,
    /// Whether block rows see only earlier block rows in this layer.
    pub block_is_causal: bool,
}

/// Attends the block rows to the layer's kept context plus this round's
/// fused context rows.
#[allow(clippy::too_many_arguments)]
pub(super) fn attend_block_to_context(
    runtime: &MlxRuntime,
    layer: &DrafterLayerWeights,
    configuration: &DFlashDrafterConfiguration,
    ring_gqa_kernels: Option<&DrafterRingGqaKernels>,
    context_state: &mut DrafterLayerContextState,
    attention_rows: BlockAttentionRows<'_>,
    mask_memo: &mut DrafterAttentionMaskMemo,
) -> Result<MlxArray, MlxRuntimeError> {
    let BlockAttentionRows {
        block_rows,
        fused_context_rows,
        block_is_causal,
    } = attention_rows;
    let block_row_count = block_rows.shape()[1];
    let new_context_rows =
        slice_retained_context_rows(runtime, configuration, context_state, fused_context_rows)?;
    let context_position = context_state.next_context_position();
    let block_position = context_position + new_context_rows.shape()[1];
    let head_shaper = HeadShaper {
        runtime,
        configuration,
    };
    let queries = head_shaper.project_queries(layer, block_rows, block_position)?;
    let scale = (configuration.head_dimension as f32).powf(-0.5);
    if let Some(ring_kernels) = ring_gqa_kernels
        && can_use_ring_gqa_on_layer(
            configuration,
            context_state,
            queries.dtype(),
            block_row_count,
        )
    {
        let attended = attend_via_ring_gqa(
            &head_shaper,
            layer,
            ring_kernels,
            context_state,
            (&queries, &new_context_rows, block_rows),
            (context_position, block_is_causal, scale),
        )?;
        return project_attended_heads(runtime, layer, configuration, &attended, block_row_count);
    }
    let attended_rows = update_attended_key_value_rows(
        &head_shaper,
        layer,
        context_state,
        &new_context_rows,
        block_rows,
        context_position,
    )?;
    let mask_key = AttentionMaskKey {
        kept_row_count: attended_rows.kept_row_count,
        block_row_count,
        sliding_window: context_state.retained_row_limit().map(|limit| limit + 1),
        block_is_causal,
        trained_block_row_count: configuration.block_size,
        dtype: queries.dtype(),
    };
    let attended = attend_with_minimal_mask(
        runtime,
        &queries,
        &attended_rows.keys,
        &attended_rows.values,
        scale,
        mask_key,
        mask_memo,
    )?;
    project_attended_heads(runtime, layer, configuration, &attended, block_row_count)
}

fn can_use_ring_gqa_on_layer(
    configuration: &DFlashDrafterConfiguration,
    context_state: &DrafterLayerContextState,
    query_dtype: MlxDtype,
    block_row_count: i32,
) -> bool {
    // Check every `drafter_ring_gqa` precondition before mutating
    // `context_state` so we never fall back to the slab path after advancing
    // `next_context_position` and populating the circular ring.
    context_state
        .retained_row_limit()
        .is_some_and(|cap| cap > 0)
        && block_row_count > 0
        && configuration.block_size > 0
        && is_supported_drafter_ring_gqa_geometry(
            configuration.head_dimension,
            configuration.attention_head_count,
            configuration.key_value_head_count,
        )
        && matches!(query_dtype, MlxDtype::BFloat16 | MlxDtype::Float16)
}

fn attend_via_ring_gqa(
    head_shaper: &HeadShaper<'_>,
    layer: &DrafterLayerWeights,
    ring_kernels: &DrafterRingGqaKernels,
    context_state: &mut DrafterLayerContextState,
    (queries, new_context_rows, block_rows): (&MlxArray, &MlxArray, &MlxArray),
    (context_position, block_is_causal, scale): (i32, bool, f32),
) -> Result<MlxArray, MlxRuntimeError> {
    let context_count = new_context_rows.shape()[1];
    let (block_keys, block_values, block_row_offset, ring) = if let Some(kv_proj) =
        layer.key_value_projection.as_ref()
    {
        let (combined_k, combined_v) = project_fused_combined_key_value_heads(
            head_shaper,
            kv_proj,
            &layer.key_head_normalization,
            new_context_rows,
            block_rows,
            context_position,
        )?;
        let ring = context_state.append_context_to_ring(
            head_shaper.runtime,
            &combined_k,
            &combined_v,
            context_count,
        )?;
        (combined_k, combined_v, context_count, ring)
    } else {
        let block_position = context_position + context_count;
        let (blk_k, blk_v) = head_shaper.project_unfused_kv(layer, block_rows, block_position)?;
        let (ctx_k, ctx_v) =
            head_shaper.project_unfused_kv(layer, new_context_rows, context_position)?;
        let ring = context_state.append_context_to_ring(
            head_shaper.runtime,
            &ctx_k,
            &ctx_v,
            context_count,
        )?;
        (blk_k, blk_v, 0, ring)
    };
    let inputs = DrafterRingGqaInputs {
        block_queries: queries,
        ring_keys: &ring.key_ring,
        ring_values: &ring.value_ring,
        block_keys: &block_keys,
        block_values: &block_values,
        filled_count: ring.filled_count,
        write_cursor: ring.write_cursor,
        block_row_offset,
        block_is_causal,
        trained_block_row_count: head_shaper.configuration.block_size,
        logit_scale: scale,
    };
    drafter_ring_gqa(head_shaper.runtime, ring_kernels, &inputs)
}

fn slice_retained_context_rows(
    runtime: &MlxRuntime,
    configuration: &DFlashDrafterConfiguration,
    context_state: &mut DrafterLayerContextState,
    fused_context_rows: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    let incoming_row_count = fused_context_rows.shape()[1];
    let skipped_row_count = context_state.skip_rows_beyond_window(incoming_row_count);
    Ok(runtime.slice(
        fused_context_rows,
        &[0, skipped_row_count, 0],
        &[1, incoming_row_count, configuration.hidden_size],
        &[1, 1, 1],
    )?)
}

pub(super) fn project_attended_heads(
    runtime: &MlxRuntime,
    layer: &DrafterLayerWeights,
    configuration: &DFlashDrafterConfiguration,
    attended: &MlxArray,
    block_row_count: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let merged_heads = runtime.reshape(
        &runtime.transpose_axes(attended, &[0, 2, 1, 3])?,
        &[
            1,
            block_row_count,
            configuration.attention_head_count * configuration.head_dimension,
        ],
    )?;
    layer.output_projection.forward(runtime, &merged_heads)
}

/// Projects context and block K/V heads and updates `context_state` in a single
/// slab write when `key_value_projection` is fused, avoiding 4 split slices and
/// a redundant pair of full-slab `SliceUpdate` copies per layer.
fn update_attended_key_value_rows(
    head_shaper: &HeadShaper<'_>,
    layer: &DrafterLayerWeights,
    context_state: &mut DrafterLayerContextState,
    new_context_rows: &MlxArray,
    block_rows: &MlxArray,
    context_position: i32,
) -> Result<super::drafter_context_state::AttendedRows, MlxRuntimeError> {
    if let Some(key_value_projection) = layer.key_value_projection.as_ref() {
        let context_count = new_context_rows.shape()[1];
        let (combined_keys, combined_values) = project_fused_combined_key_value_heads(
            head_shaper,
            key_value_projection,
            &layer.key_head_normalization,
            new_context_rows,
            block_rows,
            context_position,
        )?;
        return context_state.attended_rows_from_combined(
            head_shaper.runtime,
            &combined_keys,
            &combined_values,
            context_count,
        );
    }
    let block_position = context_position + new_context_rows.shape()[1];
    let (block_keys, block_values) =
        head_shaper.project_unfused_kv(layer, block_rows, block_position)?;
    let (context_keys, context_values) =
        head_shaper.project_unfused_kv(layer, new_context_rows, context_position)?;
    context_state.attended_rows(
        head_shaper.runtime,
        (&context_keys, &context_values),
        (&block_keys, &block_values),
    )
}

fn project_fused_combined_key_value_heads(
    head_shaper: &HeadShaper<'_>,
    key_value_projection: &DrafterLinear,
    key_head_normalization: &MlxArray,
    new_context_rows: &MlxArray,
    block_rows: &MlxArray,
    context_position: i32,
) -> Result<(MlxArray, MlxArray), MlxRuntimeError> {
    let runtime = head_shaper.runtime;
    let configuration = head_shaper.configuration;
    let context_count = new_context_rows.shape()[1];
    let total_count = context_count + block_rows.shape()[1];
    let combined_rows = if context_count > 0 {
        runtime.concatenate_axis(&[new_context_rows, block_rows], 1)?
    } else {
        block_rows.retain()?
    };
    let projected_kv = key_value_projection.forward(runtime, &combined_rows)?;
    split_fused_kv_projections(
        runtime,
        configuration,
        key_head_normalization,
        &projected_kv,
        total_count,
        context_position,
    )
}

pub(super) fn split_fused_kv_projections(
    runtime: &MlxRuntime,
    configuration: &DFlashDrafterConfiguration,
    key_head_normalization: &MlxArray,
    projected_kv: &MlxArray,
    total_count: i32,
    first_position: i32,
) -> Result<(MlxArray, MlxArray), MlxRuntimeError> {
    let key_value_width = configuration.key_value_head_count * configuration.head_dimension;
    let raw_keys = runtime.slice(
        projected_kv,
        &[0, 0, 0],
        &[1, total_count, key_value_width],
        &[1, 1, 1],
    )?;
    let raw_values = runtime.slice(
        projected_kv,
        &[0, 0, key_value_width],
        &[1, total_count, 2 * key_value_width],
        &[1, 1, 1],
    )?;
    let rotated_keys = normalize_and_rotate_keys(
        runtime,
        configuration,
        key_head_normalization,
        &raw_keys,
        total_count,
        first_position,
    )?;
    let head_values = shape_value_heads(runtime, configuration, &raw_values, total_count)?;
    Ok((rotated_keys, head_values))
}

/// Uses MLX's mask-free unmasked or causal SDPA fast paths whenever every
/// context row falls inside the sliding window and the block fits within the
/// trained block size, skipping all 16 mask-construction ops and mask loads.
fn attend_with_minimal_mask(
    runtime: &MlxRuntime,
    queries: &MlxArray,
    keys: &MlxArray,
    values: &MlxArray,
    scale: f32,
    key: AttentionMaskKey,
    mask_memo: &mut DrafterAttentionMaskMemo,
) -> Result<MlxArray, MlxRuntimeError> {
    let all_context_within_window = key
        .sliding_window
        .is_none_or(|window| key.kept_row_count + key.block_row_count <= window);
    let no_trained_boundary_clip = key.block_row_count <= key.trained_block_row_count;
    if all_context_within_window && no_trained_boundary_clip {
        return if key.block_is_causal {
            Ok(runtime.causal_scaled_dot_product_attention(queries, keys, values, scale)?)
        } else {
            Ok(runtime.scaled_dot_product_attention(queries, keys, values, scale)?)
        };
    }
    let mask = mask_memo.get_or_build(runtime, key)?;
    Ok(runtime.masked_scaled_dot_product_attention(queries, keys, values, scale, &mask)?)
}

pub(super) fn normalize_and_rotate_keys(
    runtime: &MlxRuntime,
    configuration: &DFlashDrafterConfiguration,
    key_head_normalization: &MlxArray,
    raw_keys: &MlxArray,
    total_count: i32,
    context_position: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let shaped_keys = runtime.reshape(
        raw_keys,
        &[
            1,
            total_count,
            configuration.key_value_head_count,
            configuration.head_dimension,
        ],
    )?;
    let normalized_keys = runtime.rms_norm(
        &shaped_keys,
        key_head_normalization,
        configuration.rms_norm_epsilon,
    )?;
    Ok(runtime.rope(
        &runtime.transpose_axes(&normalized_keys, &[0, 2, 1, 3])?,
        configuration.head_dimension,
        configuration.rope_theta,
        context_position,
    )?)
}

pub(super) fn shape_value_heads(
    runtime: &MlxRuntime,
    configuration: &DFlashDrafterConfiguration,
    raw_values: &MlxArray,
    total_count: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let reshaped = runtime.reshape(
        raw_values,
        &[
            1,
            total_count,
            configuration.key_value_head_count,
            configuration.head_dimension,
        ],
    )?;
    Ok(runtime.transpose_axes(&reshaped, &[0, 2, 1, 3])?)
}

struct MaskCoordinateGrids {
    block_rows: MlxArray,
    query_indices: MlxArray,
    key_indices: MlxArray,
    is_context: MlxArray,
    true_scalar: MlxArray,
    false_scalar: MlxArray,
}

fn build_mask_coordinate_grids(
    runtime: &MlxRuntime,
    key: AttentionMaskKey,
) -> Result<MaskCoordinateGrids, MlxRuntimeError> {
    let key_count = key.kept_row_count + key.block_row_count;
    let block_rows = runtime.reshape(
        &runtime.arange_i32(0, key.block_row_count)?,
        &[key.block_row_count, 1],
    )?;
    let query_indices = runtime.reshape(
        &runtime.arange_i32(key.kept_row_count, key_count)?,
        &[key.block_row_count, 1],
    )?;
    let key_indices = runtime.reshape(&runtime.arange_i32(0, key_count)?, &[1, key_count])?;
    let kept_scalar = runtime.array_from_i32(&[key.kept_row_count], &[])?;
    let is_context = runtime.less(&key_indices, &kept_scalar)?;
    let true_scalar = runtime.ones(&[1, 1], MlxDtype::Bool)?;
    let false_scalar = runtime.zeros(&[1, 1], MlxDtype::Bool)?;
    Ok(MaskCoordinateGrids {
        block_rows,
        query_indices,
        key_indices,
        is_context,
        true_scalar,
        false_scalar,
    })
}

/// Builds `[block_rows, kept_rows + block_rows]` directly on the GPU matching
/// `block_attention_visibility` with zero CPU allocation or host-to-device copy.
fn build_device_additive_mask(
    runtime: &MlxRuntime,
    key: AttentionMaskKey,
) -> Result<MlxArray, MlxRuntimeError> {
    let grids = build_mask_coordinate_grids(runtime, key)?;
    let context_visible = context_visibility_mask(
        runtime,
        &grids.query_indices,
        &grids.key_indices,
        key.sliding_window,
        &grids.true_scalar,
    )?;
    let block_visible = block_visibility_mask(
        runtime,
        &grids.block_rows,
        &grids.query_indices,
        &grids.key_indices,
        key,
        (&grids.true_scalar, &grids.false_scalar),
    )?;
    let is_visible = runtime.where_select(&grids.is_context, &context_visible, &block_visible)?;
    select_additive_mask_values(runtime, &is_visible, key.dtype)
}

fn select_additive_mask_values(
    runtime: &MlxRuntime,
    is_visible: &MlxArray,
    dtype: MlxDtype,
) -> Result<MlxArray, MlxRuntimeError> {
    let zero_scalar = runtime.astype(&runtime.array_from_f32(&[0.0], &[])?, dtype)?;
    let neg_inf_scalar =
        runtime.astype(&runtime.array_from_f32(&[f32::NEG_INFINITY], &[])?, dtype)?;
    Ok(runtime.where_select(is_visible, &zero_scalar, &neg_inf_scalar)?)
}

fn context_visibility_mask(
    runtime: &MlxRuntime,
    query_indices: &MlxArray,
    key_indices: &MlxArray,
    sliding_window: Option<i32>,
    true_scalar: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    match sliding_window {
        Some(window) => {
            let window_scalar = runtime.array_from_i32(&[window], &[])?;
            let window_limit = runtime.add(key_indices, &window_scalar)?;
            Ok(runtime.less(query_indices, &window_limit)?)
        }
        None => Ok(true_scalar.retain()?),
    }
}

fn block_visibility_mask(
    runtime: &MlxRuntime,
    block_rows: &MlxArray,
    query_indices: &MlxArray,
    key_indices: &MlxArray,
    key: AttentionMaskKey,
    bool_scalars: (&MlxArray, &MlxArray),
) -> Result<MlxArray, MlxRuntimeError> {
    let (true_scalar, false_scalar) = bool_scalars;
    let trained_scalar = runtime.array_from_i32(&[key.trained_block_row_count], &[])?;
    let within_trained = runtime.less(block_rows, &trained_scalar)?;
    let trained_key_boundary =
        runtime.array_from_i32(&[key.kept_row_count + key.trained_block_row_count], &[])?;
    let key_past_trained = runtime.greater_equal(key_indices, &trained_key_boundary)?;
    let past_trained = runtime.where_select(&within_trained, &key_past_trained, false_scalar)?;
    let not_past_trained = runtime.where_select(&past_trained, false_scalar, true_scalar)?;
    if key.block_is_causal {
        let causal_ok = runtime.greater_equal(query_indices, key_indices)?;
        Ok(runtime.where_select(&not_past_trained, &causal_ok, false_scalar)?)
    } else {
        Ok(not_past_trained)
    }
}

/// Projects rows to attention heads: `[1, rows, H]` → `[1, heads, rows, head_dim]`.
pub(super) struct HeadShaper<'shaping> {
    pub(super) runtime: &'shaping MlxRuntime,
    pub(super) configuration: &'shaping DFlashDrafterConfiguration,
}

impl HeadShaper<'_> {
    /// Projection, per-head RMS norm, then RoPE from `first_position` on.
    pub(super) fn rotated_heads(
        &self,
        projection: &DrafterLinear,
        head_normalization: &MlxArray,
        rows: &MlxArray,
        head_count: i32,
        first_position: i32,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let row_count = rows.shape()[1];
        let projected = self.runtime.reshape(
            &projection.forward(self.runtime, rows)?,
            &[1, row_count, head_count, self.configuration.head_dimension],
        )?;
        let normalized = self.runtime.rms_norm(
            &projected,
            head_normalization,
            self.configuration.rms_norm_epsilon,
        )?;
        let head_major = self.runtime.transpose_axes(&normalized, &[0, 2, 1, 3])?;
        Ok(self.runtime.rope(
            &head_major,
            self.configuration.head_dimension,
            self.configuration.rope_theta,
            first_position,
        )?)
    }

    pub(super) fn project_queries(
        &self,
        layer: &DrafterLayerWeights,
        rows: &MlxArray,
        first_position: i32,
    ) -> Result<MlxArray, MlxRuntimeError> {
        self.rotated_heads(
            &layer.query_projection,
            &layer.query_head_normalization,
            rows,
            self.configuration.attention_head_count,
            first_position,
        )
    }

    pub(super) fn project_layer_kv(
        &self,
        layer: &DrafterLayerWeights,
        rows: &MlxArray,
        first_position: i32,
    ) -> Result<(MlxArray, MlxArray), MlxRuntimeError> {
        if let Some(kv_proj) = layer.key_value_projection.as_ref() {
            let projected = kv_proj.forward(self.runtime, rows)?;
            return split_fused_kv_projections(
                self.runtime,
                self.configuration,
                &layer.key_head_normalization,
                &projected,
                rows.shape()[1],
                first_position,
            );
        }
        self.project_unfused_kv(layer, rows, first_position)
    }

    pub(super) fn project_unfused_kv(
        &self,
        layer: &DrafterLayerWeights,
        rows: &MlxArray,
        first_position: i32,
    ) -> Result<(MlxArray, MlxArray), MlxRuntimeError> {
        let kv_heads = self.configuration.key_value_head_count;
        Ok((
            self.rotated_heads(
                &layer.key_projection,
                &layer.key_head_normalization,
                rows,
                kv_heads,
                first_position,
            )?,
            self.value_heads(&layer.value_projection, rows)?,
        ))
    }

    pub(super) fn value_heads(
        &self,
        projection: &DrafterLinear,
        rows: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let row_count = rows.shape()[1];
        let projected = self.runtime.reshape(
            &projection.forward(self.runtime, rows)?,
            &[
                1,
                row_count,
                self.configuration.key_value_head_count,
                self.configuration.head_dimension,
            ],
        )?;
        Ok(self.runtime.transpose_axes(&projected, &[0, 2, 1, 3])?)
    }
}

#[cfg(test)]
#[path = "drafter_attention_tests.rs"]
mod tests;
