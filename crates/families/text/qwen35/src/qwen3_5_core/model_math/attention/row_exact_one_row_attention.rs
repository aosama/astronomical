//! Single-row fast path for row-exact full attention (issue #2651).
//!
//! A one-token step on a dense drafting target must stay bit-equal to the same
//! row verified inside a multi-row draft tree, so it runs the exact same
//! 64-key matrix-unit tiles, online softmax, and chunk-order merge while
//! skipping the dead threadgroup staging buffer, prefix scratch allocation,
//! query-padding copy, and chain-table upload that only multi-row trees need.

use std::cell::RefCell;

use mlx_bridge::{
    MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput, MlxMetalKernelTemplateArgument,
};
use model_primitives::metal_kernel_declaration::declare_metal_kernel;
use model_primitives::metal_kernel_template::{
    dtype as template_dtype, integer as template_integer,
};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::metal_kernels::{
    ASTRO_FAMILY_QWEN35_ROW_EXACT_TREE_ATTENTION_ONE_ROW_MERGE,
    ASTRO_FAMILY_QWEN35_ROW_EXACT_TREE_ATTENTION_ONE_ROW_PARTIALS,
};
use crate::qwen3_5_core::model_math::row_exact_tree_attention::{
    HEAD_SIZE, RowExactTreeAttentionKernels, SERVED_PREFIX_TILE_KEYS, SIMDGROUP_WIDTH,
    TILE_VECTOR_COUNT, TreeAttentionShape, attention_error, chunk_and_tiles_divide,
    chunk_key_count_for_token_position, dtypes_are_supported_half_precision, ranks_and_head_size,
    supported_query_group,
};

const ONE_ROW_PARTIALS_THREADGROUP_WIDTH: i32 = 2 * SIMDGROUP_WIDTH;
const MERGE_OUTPUT_SLICES: i32 = 8;

/// Memoized single-element float32 scale array shared across every full-
/// attention layer in a token step.
#[derive(Default)]
pub(in crate::qwen3_5_core::model_math) struct MemoizedScale {
    memoized: RefCell<Option<(u32, MlxArray)>>,
}

impl std::fmt::Debug for MemoizedScale {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("MemoizedScale")
    }
}

impl MemoizedScale {
    pub(in crate::qwen3_5_core::model_math) fn scale_array(
        &self,
        runtime: &MlxRuntime,
        scale: f32,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let scale_bits = scale.to_bits();
        if let Some((memoized_bits, memoized_scale_array)) = self.memoized.borrow().as_ref()
            && *memoized_bits == scale_bits
        {
            return Ok(memoized_scale_array.retain()?);
        }
        let uploaded_scale_array = runtime.array_from_f32(&[scale], &[1])?;
        *self.memoized.borrow_mut() = Some((scale_bits, uploaded_scale_array.retain()?));
        Ok(uploaded_scale_array)
    }
}

/// Single-row Metal kernels plus the memoized `[total_keys, chunk_count]`
/// device scalar reused across all full-attention layers in a single token step
/// so 16 layers do not re-upload identical dimension pairs per token.
pub(in crate::qwen3_5_core::model_math) struct OneRowAttentionKernels {
    partials: MlxMetalKernel,
    merge: MlxMetalKernel,
    memoized_keys_and_chunks: RefCell<Option<((i32, i32), MlxArray)>>,
}

impl std::fmt::Debug for OneRowAttentionKernels {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("OneRowAttentionKernels")
    }
}

impl OneRowAttentionKernels {
    pub(in crate::qwen3_5_core::model_math) fn declare() -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            partials: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN35_ROW_EXACT_TREE_ATTENTION_ONE_ROW_PARTIALS,
                &[],
            )?,
            merge: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN35_ROW_EXACT_TREE_ATTENTION_ONE_ROW_MERGE,
                &[],
            )?,
            memoized_keys_and_chunks: RefCell::new(None),
        })
    }

    pub(in crate::qwen3_5_core::model_math) fn total_keys_and_chunks(
        &self,
        runtime: &MlxRuntime,
        total_keys: i32,
        chunk_count: i32,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let dimensions_pair = (total_keys, chunk_count);
        if let Some((memoized_pair, memoized_dimensions_array)) =
            self.memoized_keys_and_chunks.borrow().as_ref()
            && *memoized_pair == dimensions_pair
        {
            return Ok(memoized_dimensions_array.retain()?);
        }
        let uploaded_dimensions_array = runtime.array_from_i32(&[total_keys, chunk_count], &[2])?;
        *self.memoized_keys_and_chunks.borrow_mut() =
            Some((dimensions_pair, uploaded_dimensions_array.retain()?));
        Ok(uploaded_dimensions_array)
    }
}

/// One-row attention inputs without tree-chain arrays, used by
/// `one_row_exact_attention` so every full-attention layer avoids building and
/// uploading a single-row `TreeRowChains` per token.
pub struct RowExactOneRowAttentionInputs<'inputs> {
    /// `[1, query heads, 1, 256]` bf16 or fp16, rotated.
    pub queries: &'inputs MlxArray,
    /// `[1, key-value heads, capacity, 256]` bf16 or fp16, with the token's own
    /// key and value already stored at `context_length`.
    pub key_slab: &'inputs MlxArray,
    pub value_slab: &'inputs MlxArray,
    /// Stored tokens before the current token.
    pub context_length: i32,
    pub scale: f32,
}

fn validated_one_row_shape(
    inputs: &RowExactOneRowAttentionInputs<'_>,
    chunk_key_count: i32,
    prefix_tile_keys: i32,
) -> Result<TreeAttentionShape, MlxRuntimeError> {
    let query_shape = inputs.queries.shape();
    let slab_shape = inputs.key_slab.shape();
    let query_group = supported_query_group(&query_shape, &slab_shape, 1).unwrap_or(0);
    if !one_row_buffers_are_valid(
        inputs,
        &query_shape,
        &slab_shape,
        query_group,
        chunk_key_count,
        prefix_tile_keys,
    ) {
        return Err(attention_error(format!(
            "one-row queries {query_shape:?} and slabs {slab_shape:?} do not fit after {} context tokens",
            inputs.context_length
        )));
    }
    let total_keys = inputs.context_length + 1;
    Ok(TreeAttentionShape {
        key_value_head_count: slab_shape[1],
        query_group,
        row_count: 1,
        padded_vector_count: TILE_VECTOR_COUNT,
        chunk_count: (total_keys + chunk_key_count - 1) / chunk_key_count,
        chunk_key_count,
        prefix_tile_keys,
        tiles_per_threadgroup: 1,
        tile_group_count: 1,
    })
}

fn one_row_buffers_are_valid(
    inputs: &RowExactOneRowAttentionInputs<'_>,
    query_shape: &[i32],
    slab_shape: &[i32],
    query_group: i32,
    chunk_key_count: i32,
    prefix_tile_keys: i32,
) -> bool {
    ranks_and_head_size(inputs.value_slab, query_shape, slab_shape, 1, query_group)
        && dtypes_are_supported_half_precision(inputs.queries, inputs.key_slab, inputs.value_slab)
        && inputs.context_length >= 0
        && inputs.context_length < slab_shape[2]
        && chunk_and_tiles_divide(chunk_key_count, prefix_tile_keys, 1, 1)
}

/// Whether the one-row fast path accepts these inputs.
#[must_use]
pub fn row_exact_one_row_attention_accepts(inputs: &RowExactOneRowAttentionInputs<'_>) -> bool {
    let chunk_key_count = chunk_key_count_for_token_position(inputs.context_length);
    validated_one_row_shape(inputs, chunk_key_count, SERVED_PREFIX_TILE_KEYS).is_ok()
}

/// `[1, query heads, 1, 256]`: one token's attention over `0..=context_length`
/// bit-equal to the multi-row tree kernel, without uploading a `TreeRowChains`.
pub fn row_exact_one_row_attention(
    runtime: &MlxRuntime,
    kernels: &RowExactTreeAttentionKernels,
    inputs: &RowExactOneRowAttentionInputs<'_>,
) -> Result<MlxArray, MlxRuntimeError> {
    let chunk_key_count = chunk_key_count_for_token_position(inputs.context_length);
    let shape = validated_one_row_shape(inputs, chunk_key_count, SERVED_PREFIX_TILE_KEYS)?;
    run_one_row_attention(runtime, kernels, inputs, &shape)
}

/// Runs the dedicated zero-threadgroup-SRAM single-row partials and coalesced
/// eight-slice merge passes for `row_count == 1`.
pub(in crate::qwen3_5_core::model_math) fn run_one_row_attention(
    runtime: &MlxRuntime,
    kernels: &RowExactTreeAttentionKernels,
    inputs: &RowExactOneRowAttentionInputs<'_>,
    shape: &TreeAttentionShape,
) -> Result<MlxArray, MlxRuntimeError> {
    let total_keys = inputs.context_length + 1;
    let total_keys_and_chunks =
        kernels
            .one_row
            .total_keys_and_chunks(runtime, total_keys, shape.chunk_count)?;
    let scale_array = kernels.scale_memo.scale_array(runtime, inputs.scale)?;
    let partials = run_one_row_partials(
        runtime,
        kernels,
        inputs,
        shape,
        &total_keys_and_chunks,
        &scale_array,
    )?;
    run_one_row_merge(runtime, kernels, inputs.queries, shape, &partials)
}

fn run_one_row_partials(
    runtime: &MlxRuntime,
    kernels: &RowExactTreeAttentionKernels,
    inputs: &RowExactOneRowAttentionInputs<'_>,
    shape: &TreeAttentionShape,
    total_keys_and_chunks: &MlxArray,
    scale_array: &MlxArray,
) -> Result<Vec<MlxArray>, MlxRuntimeError> {
    let activation_dtype = inputs.queries.dtype();
    let partial_rows = vec![
        shape.key_value_head_count,
        shape.query_group,
        shape.chunk_count,
    ];
    let mut output_rows = partial_rows.clone();
    output_rows.push(HEAD_SIZE);
    let templates = one_row_partials_templates(shape, activation_dtype);
    Ok(runtime.apply_metal_kernel(
        &kernels.one_row.partials,
        &[
            inputs.queries,
            inputs.key_slab,
            inputs.value_slab,
            total_keys_and_chunks,
            scale_array,
        ],
        &[
            MlxMetalKernelOutput::new(output_rows, MlxDtype::Float32),
            MlxMetalKernelOutput::new(partial_rows.clone(), MlxDtype::Float32),
            MlxMetalKernelOutput::new(partial_rows, MlxDtype::Float32),
        ],
        [
            ONE_ROW_PARTIALS_THREADGROUP_WIDTH * shape.key_value_head_count,
            shape.chunk_count,
            1,
        ],
        [ONE_ROW_PARTIALS_THREADGROUP_WIDTH, 1, 1],
        &templates,
    )?)
}

fn run_one_row_merge(
    runtime: &MlxRuntime,
    kernels: &RowExactTreeAttentionKernels,
    queries: &MlxArray,
    shape: &TreeAttentionShape,
    partials: &[MlxArray],
) -> Result<MlxArray, MlxRuntimeError> {
    let [chunk_outputs, chunk_maxima, chunk_sums] = partials else {
        return Err(MlxRuntimeError::RuntimeOperation {
            operation: "merge one-row attention partials",
            description: "the one-row partials pass returned the wrong number of outputs"
                .to_owned(),
        });
    };
    let activation_dtype = queries.dtype();
    let templates = [
        template_dtype("T", activation_dtype),
        template_integer("QUERY_GROUP", shape.query_group),
    ];
    let mut outputs = runtime.apply_metal_kernel(
        &kernels.one_row.merge,
        &[chunk_outputs, chunk_maxima, chunk_sums],
        &[MlxMetalKernelOutput::new(queries.shape(), activation_dtype)],
        [
            SIMDGROUP_WIDTH * shape.query_group,
            shape.key_value_head_count,
            MERGE_OUTPUT_SLICES,
        ],
        [SIMDGROUP_WIDTH, 1, 1],
        &templates,
    )?;
    outputs
        .pop()
        .ok_or_else(|| MlxRuntimeError::RuntimeOperation {
            operation: "merge one-row attention partials",
            description: "the one-row merge pass returned no output".to_owned(),
        })
}

fn one_row_partials_templates(
    shape: &TreeAttentionShape,
    activation_dtype: MlxDtype,
) -> [MlxMetalKernelTemplateArgument; 4] {
    [
        template_dtype("T", activation_dtype),
        template_integer("QUERY_GROUP", shape.query_group),
        template_integer("CHUNK_KEYS", shape.chunk_key_count),
        template_integer("PREFIX_KEYS", shape.prefix_tile_keys),
    ]
}
