//! Metal dispatch helpers for row-exact tree attention (issues #2599 and #2917):
//! query packing, shared-prefix partials, parallel per-row ancestor-tail
//! partials, and coalesced online-softmax chunk merge.

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernelOutput, MlxMetalKernelTemplateArgument};
use model_primitives::metal_kernel_template::{
    dtype as template_dtype, integer as template_integer,
};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::row_exact_tree_attention::{
    HEAD_SIZE, RowExactTreeAttentionInputs, RowExactTreeAttentionKernels, SIMDGROUP_WIDTH,
    TreeAttentionShape, attention_error,
};

/// Single-row threshold below which the per-row tail kernel already reads every
/// key-value head once with one tile per chunk, so skipping the extra prefix
/// dispatch saves one kernel launch per full-attention layer (16 per decode
/// step on a 27B model) while keeping identical 64-key prefix arithmetic.
const SINGLE_ROW_PREFIX_SPLIT_THRESHOLD_CHUNKS: i32 = 16;

struct PrefixDispatchArrays<'arrays> {
    packed_queries: &'arrays MlxArray,
    scale: &'arrays MlxArray,
    prefix_chunk_count: &'arrays MlxArray,
}

struct TailDispatchArrays<'arrays> {
    packed_queries: &'arrays MlxArray,
    context_length: &'arrays MlxArray,
    scale: &'arrays MlxArray,
    start_chunk: &'arrays MlxArray,
}

struct MergeDispatchInputs<'arrays> {
    prefix_partials: &'arrays [MlxArray],
    tail_partials: &'arrays [MlxArray],
    context_length: &'arrays MlxArray,
    prefix_chunk_count: &'arrays MlxArray,
}

/// Executes the three-pass row-exact attention pipeline (shared-prefix partials
/// when `full_prefix_chunks > 0`, parallel per-row tail partials, and coalesced
/// online-softmax merge).
pub(super) fn dispatch_row_exact_tree_attention(
    runtime: &MlxRuntime,
    kernels: &RowExactTreeAttentionKernels,
    inputs: &RowExactTreeAttentionInputs<'_>,
    shape: &TreeAttentionShape,
) -> Result<MlxArray, MlxRuntimeError> {
    let packed_queries = packed_queries(runtime, inputs.queries, shape)?;
    let context_length = runtime.array_from_i32(&[inputs.context_length], &[1])?;
    let scale = runtime.array_from_f32(&[inputs.scale], &[1])?;
    let raw_prefix_chunks = inputs.context_length / shape.chunk_key_count;
    let full_prefix_chunks =
        if shape.row_count == 1 && raw_prefix_chunks < SINGLE_ROW_PREFIX_SPLIT_THRESHOLD_CHUNKS {
            0
        } else {
            raw_prefix_chunks
        };
    let tail_chunk_count = shape.chunk_count - full_prefix_chunks;
    let prefix_chunk_count_array = runtime.array_from_i32(&[full_prefix_chunks], &[1])?;
    let tail_partials = run_tail_partials(
        runtime,
        kernels,
        inputs,
        shape,
        &TailDispatchArrays {
            packed_queries: &packed_queries,
            context_length: &context_length,
            scale: &scale,
            start_chunk: &prefix_chunk_count_array,
        },
        tail_chunk_count,
    )?;
    let prefix_partials = if full_prefix_chunks > 0 {
        Some(run_prefix_partials(
            runtime,
            kernels,
            inputs,
            shape,
            &PrefixDispatchArrays {
                packed_queries: &packed_queries,
                scale: &scale,
                prefix_chunk_count: &prefix_chunk_count_array,
            },
            full_prefix_chunks,
        )?)
    } else {
        None
    };
    let prefix_partials_or_tail_fallback = prefix_partials.as_deref().unwrap_or(&tail_partials);
    run_merge(
        runtime,
        kernels,
        inputs,
        shape,
        &MergeDispatchInputs {
            prefix_partials: prefix_partials_or_tail_fallback,
            tail_partials: &tail_partials,
            context_length: &context_length,
            prefix_chunk_count: &prefix_chunk_count_array,
        },
    )
}

/// `[key-value heads, padded vectors, 256]`: each key-value head's vectors row
/// by row, every query head of a row together, padded with zero vectors to
/// whole 16-vector matrix tiles.
fn packed_queries(
    runtime: &MlxRuntime,
    queries: &MlxArray,
    shape: &TreeAttentionShape,
) -> Result<MlxArray, MlxRuntimeError> {
    let vector_count = shape.vector_count();
    let packed = queries_row_by_row(runtime, queries, shape)?;
    if vector_count == shape.padded_vector_count {
        return Ok(packed);
    }
    let padding = runtime.zeros(
        &[
            shape.key_value_head_count,
            shape.padded_vector_count - vector_count,
            HEAD_SIZE,
        ],
        queries.dtype(),
    )?;
    Ok(runtime.concatenate_axis(&[&packed, &padding], 1)?)
}

/// `[1, heads, rows, 256]` -> `[key-value heads, rows * group, 256]` with
/// `vector = row * group + head`.
fn queries_row_by_row(
    runtime: &MlxRuntime,
    queries: &MlxArray,
    shape: &TreeAttentionShape,
) -> Result<MlxArray, MlxRuntimeError> {
    let by_group = runtime.reshape(
        queries,
        &[
            shape.key_value_head_count,
            shape.query_group,
            shape.row_count,
            HEAD_SIZE,
        ],
    )?;
    let row_by_row = runtime.transpose_axes(&by_group, &[0, 2, 1, 3])?;
    Ok(runtime.reshape(
        &row_by_row,
        &[shape.key_value_head_count, shape.vector_count(), HEAD_SIZE],
    )?)
}

fn merge_template_arguments(
    shape: &TreeAttentionShape,
    activation_dtype: MlxDtype,
) -> [MlxMetalKernelTemplateArgument; 3] {
    [
        template_dtype("T", activation_dtype),
        template_integer("QUERY_GROUP", shape.query_group),
        template_integer("CHUNK_KEYS", shape.chunk_key_count),
    ]
}

fn run_prefix_partials(
    runtime: &MlxRuntime,
    kernels: &RowExactTreeAttentionKernels,
    inputs: &RowExactTreeAttentionInputs<'_>,
    shape: &TreeAttentionShape,
    arrays: &PrefixDispatchArrays<'_>,
    full_prefix_chunks: i32,
) -> Result<Vec<MlxArray>, MlxRuntimeError> {
    let partial_rows = vec![
        shape.key_value_head_count,
        full_prefix_chunks,
        shape.padded_vector_count,
    ];
    let mut output_rows = partial_rows.clone();
    output_rows.push(HEAD_SIZE);
    let activation_dtype = inputs.queries.dtype();
    let threads_per_threadgroup = 2 * SIMDGROUP_WIDTH * shape.tiles_per_threadgroup;
    let templates = [
        template_dtype("T", activation_dtype),
        template_integer("QUERY_GROUP", shape.query_group),
        template_integer("ROW_TILES", shape.tiles_per_threadgroup),
        template_integer("CHUNK_KEYS", shape.chunk_key_count),
        template_integer("PREFIX_KEYS", shape.prefix_tile_keys),
    ];
    Ok(runtime.apply_metal_kernel(
        kernels.prefix_partials_kernel(),
        &[
            arrays.packed_queries,
            inputs.key_slab,
            inputs.value_slab,
            arrays.scale,
            inputs.row_chains.chain_lengths(),
            arrays.prefix_chunk_count,
        ],
        &[
            MlxMetalKernelOutput::new(output_rows, MlxDtype::Float32),
            MlxMetalKernelOutput::new(partial_rows.clone(), MlxDtype::Float32),
            MlxMetalKernelOutput::new(partial_rows, MlxDtype::Float32),
        ],
        [
            threads_per_threadgroup * shape.key_value_head_count,
            full_prefix_chunks,
            shape.tile_group_count,
        ],
        [threads_per_threadgroup, 1, 1],
        &templates,
    )?)
}

/// Chunks from `start_chunk` onward (1 or 2 tail chunks for trees and long
/// single-row steps, or all chunks for short single-row steps below
/// `SINGLE_ROW_PREFIX_SPLIT_THRESHOLD_CHUNKS`), parallelized with one
/// 2-simdgroup threadgroup per `(key_value_head, local_chunk, tree_row)`.
fn run_tail_partials(
    runtime: &MlxRuntime,
    kernels: &RowExactTreeAttentionKernels,
    inputs: &RowExactTreeAttentionInputs<'_>,
    shape: &TreeAttentionShape,
    arrays: &TailDispatchArrays<'_>,
    tail_chunk_count: i32,
) -> Result<Vec<MlxArray>, MlxRuntimeError> {
    let partial_rows = vec![
        shape.key_value_head_count,
        tail_chunk_count,
        shape.padded_vector_count,
    ];
    let mut output_rows = partial_rows.clone();
    output_rows.push(HEAD_SIZE);
    let activation_dtype = inputs.queries.dtype();
    let threads_per_threadgroup = 2 * SIMDGROUP_WIDTH;
    let tail_templates = [
        template_dtype("T", activation_dtype),
        template_integer("QUERY_GROUP", shape.query_group),
        template_integer("CHUNK_KEYS", shape.chunk_key_count),
        template_integer("MAXIMUM_CHAIN", inputs.row_chains.maximum_chain()),
        template_integer("PREFIX_KEYS", shape.prefix_tile_keys),
    ];
    let mut outputs = runtime.apply_metal_kernel(
        kernels.tail_partials_kernel(),
        &[
            arrays.packed_queries,
            inputs.key_slab,
            inputs.value_slab,
            arrays.context_length,
            arrays.scale,
            inputs.row_chains.row_chains(),
            inputs.row_chains.chain_lengths(),
            &runtime.array_from_i32(&[tail_chunk_count], &[1])?,
            arrays.start_chunk,
        ],
        &[
            MlxMetalKernelOutput::new(output_rows, MlxDtype::Float32),
            MlxMetalKernelOutput::new(partial_rows.clone(), MlxDtype::Float32),
            MlxMetalKernelOutput::new(partial_rows, MlxDtype::Float32),
            MlxMetalKernelOutput::new(
                vec![
                    shape.key_value_head_count * tail_chunk_count * shape.row_count,
                    2,
                    shape.prefix_tile_keys,
                    HEAD_SIZE,
                ],
                activation_dtype,
            ),
        ],
        [
            threads_per_threadgroup * shape.key_value_head_count,
            tail_chunk_count,
            shape.row_count,
        ],
        [threads_per_threadgroup, 1, 1],
        &tail_templates,
    )?;
    outputs.pop();
    Ok(outputs)
}

fn run_merge(
    runtime: &MlxRuntime,
    kernels: &RowExactTreeAttentionKernels,
    inputs: &RowExactTreeAttentionInputs<'_>,
    shape: &TreeAttentionShape,
    merge_inputs: &MergeDispatchInputs<'_>,
) -> Result<MlxArray, MlxRuntimeError> {
    let [prefix_outputs, prefix_maxima, prefix_sums] = merge_inputs.prefix_partials else {
        return Err(attention_error(
            "the prefix partials pass returned the wrong number of outputs".to_owned(),
        ));
    };
    let [tail_outputs, tail_maxima, tail_sums] = merge_inputs.tail_partials else {
        return Err(attention_error(
            "the tail partials pass returned the wrong number of outputs".to_owned(),
        ));
    };
    let activation_dtype = inputs.queries.dtype();
    let vector_count = shape.vector_count();
    let templates = merge_template_arguments(shape, activation_dtype);
    let mut outputs = runtime.apply_metal_kernel(
        kernels.merge_kernel(),
        &[
            prefix_outputs,
            prefix_maxima,
            prefix_sums,
            tail_outputs,
            tail_maxima,
            tail_sums,
            merge_inputs.context_length,
            inputs.row_chains.chain_lengths(),
            merge_inputs.prefix_chunk_count,
        ],
        &[MlxMetalKernelOutput::new(
            inputs.queries.shape(),
            activation_dtype,
        )],
        [
            SIMDGROUP_WIDTH * vector_count,
            shape.key_value_head_count,
            1,
        ],
        [SIMDGROUP_WIDTH, 1, 1],
        &templates,
    )?;
    outputs
        .pop()
        .ok_or_else(|| attention_error("the merge pass returned no output".to_owned()))
}
