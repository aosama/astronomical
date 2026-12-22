//! Full attention for the rows of a draft tree that gives every row the
//! bits its one-row step gives, on the M5 matrix units.
//!
//! A draft-tree round verifies several rows, and a row verified there must
//! give the bits its one-row step gives, or a near-tied greedy pick flips.
//! MLX's attention changes kernels with the number of query rows (exact up
//! to 4 rows at this shape, then not), so multi-row trees and one-row steps
//! execute identical tiled matrix-unit arithmetic and base-2 online softmax.
//!
//! The arithmetic follows TensorFold's tree attention (`attention_mpp.metal`,
//! `q27_attn_prefix` and `q27_attn_tail`, release 1.2.9, Apache-2.0): a row
//! sees its keys as one sequence (the context, then its ancestors in depth
//! order ending with itself), cut into tiles and chunks by key index alone;
//! the matrix units score 16 query vectors against a tile, the running
//! softmax works on each lane's own elements, and chunk partials merge in
//! chunk order. A key-value head's query vectors pack row by row
//! (`vector = row * group + head`), 16 to a matrix tile, a pair of simdgroups
//! a tile, each owning half of the 256 dimensions of the output.
//!
//! Full shared-prefix chunks run through a zero-SRAM prefix kernel reading 64
//! keys a tile directly from device memory (`prefix_partials`). Tail chunks
//! containing the straddling 64-key tile and each row's ancestor chain run in
//! parallel with one threadgroup per `(key_value_head, local_chunk, tree_row)`
//! (`partials`), and `merge` combines both with coalesced `float4` loads. One-
//! row steps take the dedicated zero-SRAM single-row path (`one_row_partials`
//! and `one_row_merge` in `row_exact_one_row_attention`, issue #2651) with the
//! exact same 64-key tile arithmetic and chunk-order base-2 merge. A row in a
//! tree therefore takes the exact same tiles as its one-token step.
//!
//! A mixture-of-experts target verifies a tree through this kernel once the
//! context reaches `ROW_EXACT_TREE_ATTENTION_MINIMUM_CONTEXT_TOKENS` (below
//! it MLX's attention is as cheap). A dense target, whose drafted reply
//! must equal its plain one, attends through it at every context length,
//! its one-token steps included (`one_row_exact_attention`). Either falls
//! back to MLX's attention for inputs the kernel does not take
//! (`row_exact_tree_attention_accepts`).
//!
//! The query vectors of a key-value head are its query heads times the
//! tree's rows, 16 to a matrix tile: 4 rows of the 35B-A3B's 8 heads fill
//! two tiles, 16 rows of the dense 27B's 6 fill six, and a threadgroup
//! holds eight.
//!
//! The served chunk width scales with the token's position (issue #2917):
//! 256 keys before position 8,192, 512 from 8,192 to 16,383, and 1,024 from
//! 16,384 on. Both the tree and the one-token step ask
//! `chunk_key_count_for_token_position` so a tree row stays bit-identical to
//! its one-token step while long contexts cut partial-output write/read traffic
//! by 2x-4x.
//!
//! Earlier versions, all exact, were set aside on speed, measured with
//! `cargo measure row-exact-tree-attention` at 65,536 keys over 10 layers:
//! a simdgroup per query head on the vector units matched MLX for one row
//! (11.5 ms) but cost 2.7 times that for four; 8x8 `simdgroup_matrix`
//! fragments ran 105 ms for four rows, their multiplies waiting on each
//! other and their fragments rebuilt element by element.
//!
//! The Metal is in `metal/astro_family_qwen35_row_exact_tree_attention_*`.

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::metal_kernels::{
    ASTRO_FAMILY_QWEN35_ROW_EXACT_TREE_ATTENTION_MERGE,
    ASTRO_FAMILY_QWEN35_ROW_EXACT_TREE_ATTENTION_PARTIALS,
    ASTRO_FAMILY_QWEN35_ROW_EXACT_TREE_ATTENTION_PREFIX_PARTIALS,
};
use crate::qwen3_5_core::model_math::gated_delta_tree::UploadedTreeRowChains;
use crate::qwen3_5_core::model_math::row_exact_one_row_attention::{
    MemoizedScale, OneRowAttentionKernels, RowExactOneRowAttentionInputs, run_one_row_attention,
};
use crate::qwen3_5_core::model_math::row_exact_tree_attention_launch::dispatch_row_exact_tree_attention;
use model_primitives::metal_kernel_declaration::declare_metal_kernel;

/// Position-keyed chunk widths (issue #2917): short contexts stay spread
/// across threadgroups (256 keys/chunk), while longer contexts widen chunks
/// (512 from 8,192 and 1,024 from 16,384) to cut partial-output traffic by
/// 2x-4x across 1-row, 8-row, and 16-row dispatches without starving GPU
/// occupancy (2,048 regressed 8-row at 61,440 keys by +7.2% due to fewer
/// threadgroups). Both tree rows and one-token steps query
/// `chunk_key_count_for_token_position` so their chunk boundaries match.
const BASE_CHUNK_KEY_COUNT: i32 = 256;
const MEDIUM_CHUNK_KEY_COUNT: i32 = 512;
const LONG_CHUNK_KEY_COUNT: i32 = 1_024;
const MEDIUM_CHUNK_THRESHOLD: i32 = 8_192;
const LONG_CHUNK_THRESHOLD: i32 = 16_384;
/// Default chunk width used by shape-acceptance checks.
const CHUNK_KEY_COUNT: i32 = BASE_CHUNK_KEY_COUNT;
/// Shared-prefix tile the serving path reads.
pub(in crate::qwen3_5_core::model_math) const SERVED_PREFIX_TILE_KEYS: i32 = 64;
/// Keys one staged tile holds. A chunk must be a whole number of these, or
/// the next chunk would start in the middle of a tile.
const KEY_TILE_COUNT: i32 = 32;
pub const HEAD_SIZE: i32 = 256;
pub(in crate::qwen3_5_core::model_math) const SIMDGROUP_WIDTH: i32 = 32;
/// Query vectors a matrix tile holds.
pub(in crate::qwen3_5_core::model_math) const TILE_VECTOR_COUNT: i32 = 16;
/// Query heads a key-value head serves, for the targets the kernel is
/// proven on: 6 on the dense 27B, 8 on the 35B-A3B, and 16 on the Ornith 1.5 122B.
/// A row's vectors are `rows * group`, packed 16 to a matrix tile, and nothing
/// in a lane's arithmetic depends on where in a tile its vector sits, so the
/// group only decides how many tiles a tree fills.
pub const SUPPORTED_QUERY_GROUPS: [i32; 3] = [6, 8, 16];
/// Tree rows one dispatch verifies: a dense target's 16-row tree.
pub const MAXIMUM_ROW_COUNT: i32 = 16;
/// Matrix tiles of query vectors one dispatch holds: a threadgroup has 64
/// threads a tile and Metal allows 1,024. Sixteen rows of 8 heads fill 8.
const MAXIMUM_ROW_TILE_COUNT: i32 = 8;

/// Whether a target's attention has a shape the kernel is proven on: head
/// size 256 and a whole, supported number of query heads a key-value head.
#[must_use]
pub fn fits_attention_shape(
    head_dimension: u32,
    query_head_count: u32,
    key_value_head_count: u32,
) -> bool {
    if head_dimension != HEAD_SIZE as u32 || key_value_head_count == 0 {
        return false;
    }
    query_head_count.is_multiple_of(key_value_head_count)
        && SUPPORTED_QUERY_GROUPS.contains(&((query_head_count / key_value_head_count) as i32))
}

/// The multi-row passes (shared-prefix partials, ancestor-tail partials, merge)
/// plus the dedicated zero-SRAM single-row path (issue #2651), declared once
/// per model.
#[derive(Debug)]
pub struct RowExactTreeAttentionKernels {
    prefix_partials: MlxMetalKernel,
    partials: MlxMetalKernel,
    merge: MlxMetalKernel,
    pub(in crate::qwen3_5_core::model_math) one_row: OneRowAttentionKernels,
    pub(in crate::qwen3_5_core::model_math) scale_memo: MemoizedScale,
}

impl RowExactTreeAttentionKernels {
    pub fn declare() -> Result<Self, MlxRuntimeError> {
        let [prefix_partials, partials, merge] = declare_all_kernels([
            &ASTRO_FAMILY_QWEN35_ROW_EXACT_TREE_ATTENTION_PREFIX_PARTIALS,
            &ASTRO_FAMILY_QWEN35_ROW_EXACT_TREE_ATTENTION_PARTIALS,
            &ASTRO_FAMILY_QWEN35_ROW_EXACT_TREE_ATTENTION_MERGE,
        ])?;
        Ok(Self {
            prefix_partials,
            partials,
            merge,
            one_row: OneRowAttentionKernels::declare()?,
            scale_memo: MemoizedScale::default(),
        })
    }

    pub(in crate::qwen3_5_core::model_math) fn prefix_partials_kernel(&self) -> &MlxMetalKernel {
        &self.prefix_partials
    }

    pub(in crate::qwen3_5_core::model_math) fn tail_partials_kernel(&self) -> &MlxMetalKernel {
        &self.partials
    }

    pub(in crate::qwen3_5_core::model_math) fn merge_kernel(&self) -> &MlxMetalKernel {
        &self.merge
    }
}

fn declare_all_kernels(
    sources: [&metal_kernel_declarations::MetalKernelSource; 3],
) -> Result<[MlxMetalKernel; 3], MlxRuntimeError> {
    Ok([
        declare_metal_kernel(sources[0], &[])?,
        declare_metal_kernel(sources[1], &[])?,
        declare_metal_kernel(sources[2], &[])?,
    ])
}

/// One tree's attention over a full-attention layer's stored state.
pub struct RowExactTreeAttentionInputs<'inputs> {
    /// `[1, query heads, rows, 256]` bf16 or float16, rotated.
    pub queries: &'inputs MlxArray,
    /// The layer's whole key and value slabs, `[1, key-value heads,
    /// capacity, 256]` bf16 or float16, with the tree's rows already written
    /// after the context. The slabs are passed whole because a kernel input
    /// must be contiguous, and a view of the first tokens would be copied.
    pub key_slab: &'inputs MlxArray,
    pub value_slab: &'inputs MlxArray,
    /// Tokens stored before the tree's anchor.
    pub context_length: i32,
    pub row_chains: &'inputs UploadedTreeRowChains,
    pub scale: f32,
}

/// Whether the kernel takes these inputs: bf16 or float16 queries and slabs,
/// head size 256, 6, 8, or 16 query heads a key-value head, at most 16 rows in
/// at most 8 matrix tiles, and the rows stored after the context. A caller
/// falls back to MLX's attention otherwise.
#[must_use]
pub fn row_exact_tree_attention_accepts(inputs: &RowExactTreeAttentionInputs<'_>) -> bool {
    validated_shape(inputs).is_ok()
}

/// `[1, query heads, rows, 256]`: every row's attention over the context and
/// its own ancestors, in the queries' dtype.
pub fn row_exact_tree_attention(
    runtime: &MlxRuntime,
    kernels: &RowExactTreeAttentionKernels,
    inputs: &RowExactTreeAttentionInputs<'_>,
) -> Result<MlxArray, MlxRuntimeError> {
    let widths = chunk_key_counts_for_rows(
        inputs.context_length,
        inputs.row_chains.host_chain_lengths(),
    );
    match shared_chunk_width(&widths) {
        Some(chunk_key_count) => launched_row_exact_tree_attention(
            runtime,
            kernels,
            inputs,
            chunk_key_count,
            0,
            SERVED_PREFIX_TILE_KEYS,
        ),
        // One grid has one chunk width. A row on the other side of a chunk
        // threshold (8,192 or 16,384) still takes the width its one-token step takes.
        None => stitch_rows_by_chunk_width(runtime, kernels, inputs, &widths),
    }
}

/// Ordered `(minimum_position, chunk_key_count)` tiers from longest to shortest
/// context. Table lookup keeps the threshold schedule declarative and simple.
const CHUNK_WIDTH_TIERS: [(i32, i32); 2] = [
    (LONG_CHUNK_THRESHOLD, LONG_CHUNK_KEY_COUNT),
    (MEDIUM_CHUNK_THRESHOLD, MEDIUM_CHUNK_KEY_COUNT),
];

/// Keys one chunk holds for the token at `token_position` (issue #2917).
///
/// Keying the width off `token_position` lets long contexts write 2x-4x fewer
/// chunk partials while keeping short contexts spread across threadgroups, and
/// ensures every tree row shares the exact chunk width of its one-token step.
#[must_use]
pub fn chunk_key_count_for_token_position(token_position: i32) -> i32 {
    CHUNK_WIDTH_TIERS
        .iter()
        .find(|&&(threshold, _)| token_position >= threshold)
        .map_or(BASE_CHUNK_KEY_COUNT, |&(_, width)| width)
}

/// One width per row. A row's position is the index of its own key in the
/// sequence it sees: the context, then its chain, ending with itself.
#[must_use]
pub fn chunk_key_counts_for_rows(context_length: i32, chain_lengths: &[i32]) -> Vec<i32> {
    let mut widths = Vec::with_capacity(chain_lengths.len());
    for chain_length in chain_lengths {
        widths.push(chunk_key_count_for_token_position(
            context_length + chain_length - 1,
        ));
    }
    widths
}

fn shared_chunk_width(widths: &[i32]) -> Option<i32> {
    let first = *widths.first()?;
    for width in widths {
        if *width != first {
            return None;
        }
    }
    Some(first)
}

/// Launches once per distinct chunk width in a straddling tree, then keeps
/// each row from the launch that used its own position-keyed width. A tree of
/// at most 16 rows can cross at most one threshold, so this runs two launches
/// only on the single round that straddles a threshold.
fn stitch_rows_by_chunk_width(
    runtime: &MlxRuntime,
    kernels: &RowExactTreeAttentionKernels,
    inputs: &RowExactTreeAttentionInputs<'_>,
    widths: &[i32],
) -> Result<MlxArray, MlxRuntimeError> {
    let launched_by_width = launch_distinct_widths(runtime, kernels, inputs, widths)?;
    let mut joined: Option<MlxArray> = None;
    let mut row_start = 0;
    while row_start < widths.len() {
        let row_end = end_of_width_run(widths, row_start);
        let source = attended_for_width(&launched_by_width, widths[row_start])?;
        let rows = slice_attended_rows(runtime, source, row_start, row_end)?;
        joined = Some(append_attended_rows(runtime, joined, rows)?);
        row_start = row_end;
    }
    joined.ok_or_else(|| attention_error("a tree has no rows to attend".to_owned()))
}

fn launch_distinct_widths(
    runtime: &MlxRuntime,
    kernels: &RowExactTreeAttentionKernels,
    inputs: &RowExactTreeAttentionInputs<'_>,
    widths: &[i32],
) -> Result<Vec<(i32, MlxArray)>, MlxRuntimeError> {
    let mut distinct_widths: Vec<i32> = Vec::new();
    for &width in widths {
        if !distinct_widths.contains(&width) {
            distinct_widths.push(width);
        }
    }
    let mut launched_by_width = Vec::with_capacity(distinct_widths.len());
    for width in distinct_widths {
        let attended = launched_row_exact_tree_attention(
            runtime,
            kernels,
            inputs,
            width,
            0,
            SERVED_PREFIX_TILE_KEYS,
        )?;
        launched_by_width.push((width, attended));
    }
    Ok(launched_by_width)
}

fn attended_for_width(
    launched_by_width: &[(i32, MlxArray)],
    target_width: i32,
) -> Result<&MlxArray, MlxRuntimeError> {
    launched_by_width
        .iter()
        .find(|(width, _)| *width == target_width)
        .map(|(_, attended)| attended)
        .ok_or_else(|| attention_error("missing launch for straddling chunk width".to_owned()))
}

fn end_of_width_run(widths: &[i32], row_start: usize) -> usize {
    let width = widths[row_start];
    let mut row_end = row_start + 1;
    while row_end < widths.len() && widths[row_end] == width {
        row_end += 1;
    }
    row_end
}

fn slice_attended_rows(
    runtime: &MlxRuntime,
    attended: &MlxArray,
    row_start: usize,
    row_end: usize,
) -> Result<MlxArray, MlxRuntimeError> {
    let shape = attended.shape();
    Ok(runtime.slice(
        attended,
        &[0, 0, row_start as i32, 0],
        &[shape[0], shape[1], row_end as i32, shape[3]],
        &[1, 1, 1, 1],
    )?)
}

fn append_attended_rows(
    runtime: &MlxRuntime,
    earlier: Option<MlxArray>,
    rows: MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    match earlier {
        None => Ok(rows),
        Some(earlier) => Ok(runtime.concatenate_axis(&[&earlier, &rows], 2)?),
    }
}

/// The same attention with an explicit chunk width and query-tile grouping.
///
/// `query_tiles_per_threadgroup` of 0 keeps every query tile in one
/// threadgroup. A positive divisor of the tree's tile count stages each key
/// tile once per group instead, so more threadgroups fit on the GPU at once.
pub fn launched_row_exact_tree_attention(
    runtime: &MlxRuntime,
    kernels: &RowExactTreeAttentionKernels,
    inputs: &RowExactTreeAttentionInputs<'_>,
    chunk_key_count: i32,
    query_tiles_per_threadgroup: i32,
    prefix_tile_keys: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let shape = validated_launch_shape(
        inputs,
        chunk_key_count,
        query_tiles_per_threadgroup,
        prefix_tile_keys,
    )?;
    if shape.row_count == 1 && query_tiles_per_threadgroup <= 0 {
        return run_one_row_attention(
            runtime,
            kernels,
            &RowExactOneRowAttentionInputs {
                queries: inputs.queries,
                key_slab: inputs.key_slab,
                value_slab: inputs.value_slab,
                context_length: inputs.context_length,
                scale: inputs.scale,
            },
            &shape,
        );
    }
    dispatch_row_exact_tree_attention(runtime, kernels, inputs, &shape)
}

pub(in crate::qwen3_5_core::model_math) struct TreeAttentionShape {
    pub(in crate::qwen3_5_core::model_math) key_value_head_count: i32,
    /// Query heads a key-value head serves.
    pub(in crate::qwen3_5_core::model_math) query_group: i32,
    pub(in crate::qwen3_5_core::model_math) row_count: i32,
    pub(in crate::qwen3_5_core::model_math) padded_vector_count: i32,
    pub(in crate::qwen3_5_core::model_math) chunk_count: i32,
    pub(in crate::qwen3_5_core::model_math) chunk_key_count: i32,
    pub(in crate::qwen3_5_core::model_math) prefix_tile_keys: i32,
    /// Query tiles one threadgroup stages together.
    pub(in crate::qwen3_5_core::model_math) tiles_per_threadgroup: i32,
    pub(in crate::qwen3_5_core::model_math) tile_group_count: i32,
}

impl TreeAttentionShape {
    /// Query vectors a key-value head attends for: every row of each of its
    /// query heads.
    pub(in crate::qwen3_5_core::model_math) fn vector_count(&self) -> i32 {
        self.row_count * self.query_group
    }
}

/// Query vectors padded to whole matrix tiles.
fn padded_to_whole_tiles(vector_count: i32) -> i32 {
    (vector_count + TILE_VECTOR_COUNT - 1) / TILE_VECTOR_COUNT * TILE_VECTOR_COUNT
}

/// The query heads a key-value head serves, when it is a whole number the
/// kernel is proven on and the tree's vectors fit the matrix tiles a
/// threadgroup holds.
pub(in crate::qwen3_5_core::model_math) fn supported_query_group(
    query_shape: &[i32],
    slab_shape: &[i32],
    row_count: i32,
) -> Option<i32> {
    let (query_head_count, key_value_head_count) = (*query_shape.get(1)?, *slab_shape.get(1)?);
    if key_value_head_count <= 0 || query_head_count % key_value_head_count != 0 {
        return None;
    }
    let query_group = query_head_count / key_value_head_count;
    let fits_the_tiles = padded_to_whole_tiles(row_count * query_group)
        <= MAXIMUM_ROW_TILE_COUNT * TILE_VECTOR_COUNT;
    (SUPPORTED_QUERY_GROUPS.contains(&query_group) && fits_the_tiles).then_some(query_group)
}

fn validated_shape(
    inputs: &RowExactTreeAttentionInputs<'_>,
) -> Result<TreeAttentionShape, MlxRuntimeError> {
    validated_launch_shape(inputs, CHUNK_KEY_COUNT, 0, SERVED_PREFIX_TILE_KEYS)
}

fn validated_launch_shape(
    inputs: &RowExactTreeAttentionInputs<'_>,
    chunk_key_count: i32,
    query_tiles_per_threadgroup: i32,
    prefix_tile_keys: i32,
) -> Result<TreeAttentionShape, MlxRuntimeError> {
    let query_shape = inputs.queries.shape();
    let slab_shape = inputs.key_slab.shape();
    let row_count = inputs.row_chains.row_count();
    let query_group = supported_query_group(&query_shape, &slab_shape, row_count).unwrap_or(0);
    if !buffers_fit_the_tree(inputs, &query_shape, &slab_shape, row_count, query_group) {
        return Err(attention_error(format!(
            "queries {query_shape:?} and slabs {slab_shape:?} do not fit {row_count} rows \
             after {} context tokens: bf16/float16, head size {HEAD_SIZE}, one of \
             {SUPPORTED_QUERY_GROUPS:?} query heads a key-value head and at most \
             {MAXIMUM_ROW_COUNT} rows",
            inputs.context_length
        )));
    }
    let padded_vector_count = padded_to_whole_tiles(row_count * query_group);
    let row_tile_count = padded_vector_count / TILE_VECTOR_COUNT;
    let tiles_per_threadgroup = if query_tiles_per_threadgroup <= 0 {
        row_tile_count
    } else {
        query_tiles_per_threadgroup
    };
    if !chunk_and_tiles_divide(
        chunk_key_count,
        prefix_tile_keys,
        tiles_per_threadgroup,
        row_tile_count,
    ) {
        return Err(attention_error(format!(
            "chunk keys {chunk_key_count} must be a positive multiple of {KEY_TILE_COUNT} and \
             prefix_tile_keys {prefix_tile_keys} (must be {SERVED_PREFIX_TILE_KEYS}), \
             and query tiles per threadgroup {tiles_per_threadgroup} must divide {row_tile_count}"
        )));
    }
    let longest_sequence = inputs.context_length + row_count;
    Ok(TreeAttentionShape {
        key_value_head_count: slab_shape[1],
        query_group,
        row_count,
        padded_vector_count,
        chunk_count: (longest_sequence + chunk_key_count - 1) / chunk_key_count,
        chunk_key_count,
        prefix_tile_keys,
        tiles_per_threadgroup,
        tile_group_count: row_tile_count / tiles_per_threadgroup,
    })
}

/// Ranks, head size, dtype and row count the kernel is proven on.
///
/// The rank checks come first: the later indexes assume four dimensions.
fn buffers_fit_the_tree(
    inputs: &RowExactTreeAttentionInputs<'_>,
    query_shape: &[i32],
    slab_shape: &[i32],
    row_count: i32,
    query_group: i32,
) -> bool {
    ranks_and_head_size(
        inputs.value_slab,
        query_shape,
        slab_shape,
        row_count,
        query_group,
    ) && dtypes_are_supported_half_precision(inputs.queries, inputs.key_slab, inputs.value_slab)
        && rows_fit_after_the_context(inputs, slab_shape, row_count)
}

pub(in crate::qwen3_5_core::model_math) fn ranks_and_head_size(
    value_slab: &MlxArray,
    query_shape: &[i32],
    slab_shape: &[i32],
    row_count: i32,
    query_group: i32,
) -> bool {
    query_shape.len() == 4
        && slab_shape.len() == 4
        && query_shape[0] == 1
        && slab_shape[0] == 1
        && query_shape[3] == HEAD_SIZE
        && slab_shape[3] == HEAD_SIZE
        && query_shape[2] == row_count
        && row_count <= MAXIMUM_ROW_COUNT
        && value_slab.shape() == slab_shape
        && slab_shape[1] > 0
        && query_group > 0
}

pub(in crate::qwen3_5_core::model_math) fn dtypes_are_supported_half_precision(
    queries: &MlxArray,
    key_slab: &MlxArray,
    value_slab: &MlxArray,
) -> bool {
    let activation_dtype = queries.dtype();
    matches!(activation_dtype, MlxDtype::BFloat16 | MlxDtype::Float16)
        && key_slab.dtype() == activation_dtype
        && value_slab.dtype() == activation_dtype
}

/// A chain is never longer than the tree's rows, and the rows are what the
/// slab holds after the context. `maximum_chain` is padded to a power of
/// two and may pass the slab's end, so the fit uses the row count.
fn rows_fit_after_the_context(
    inputs: &RowExactTreeAttentionInputs<'_>,
    slab_shape: &[i32],
    row_count: i32,
) -> bool {
    inputs.context_length >= 0
        && inputs
            .context_length
            .checked_add(row_count)
            .is_some_and(|total_tokens| total_tokens <= slab_shape[2])
}

pub(in crate::qwen3_5_core::model_math) fn chunk_and_tiles_divide(
    chunk_key_count: i32,
    prefix_tile_keys: i32,
    tiles_per_threadgroup: i32,
    row_tile_count: i32,
) -> bool {
    chunk_key_count > 0
        && prefix_tile_keys == SERVED_PREFIX_TILE_KEYS
        && chunk_key_count % KEY_TILE_COUNT == 0
        && chunk_key_count % prefix_tile_keys == 0
        && tiles_per_threadgroup > 0
        && row_tile_count % tiles_per_threadgroup == 0
}

pub(in crate::qwen3_5_core::model_math) fn attention_error(description: String) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: "attend over a draft tree row-exactly",
        description,
    }
}
