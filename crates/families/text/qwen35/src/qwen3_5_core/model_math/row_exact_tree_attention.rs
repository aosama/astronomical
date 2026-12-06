//! Full attention for the rows of a draft tree that gives every row the
//! bits its one-row step gives, on the M5 matrix units.
//!
//! A draft-tree round verifies several rows, and a row verified there must
//! give the bits its one-row step gives, or a near-tied greedy pick flips.
//! MLX's attention changes kernels with the number of query rows (exact up
//! to 4 rows at this shape, then not), so this kernel is the same code for
//! one row and for a tree.
//!
//! The arithmetic follows TensorFold's tree attention (`attention_mpp.metal`,
//! `q27_attn_prefix` and `q27_attn_tail`, release 1.2.9, Apache-2.0): a row
//! sees its keys as one sequence (the context, then its ancestors in depth
//! order ending with itself), cut into tiles and chunks by key index alone;
//! the matrix units score 16 query vectors against a tile, the running
//! softmax works on each lane's own elements, and chunk partials merge in
//! chunk order. A key-value head's query vectors pack head by head
//! (`vector = head * rows + row`), 16 to a matrix tile, a pair of simdgroups
//! a tile, each owning half of the 256 dimensions of the output.
//!
//! A run of 64 context keys is read from the slab. A 64-key tile that also
//! holds an ancestor is gathered and scored by that same read, because a
//! one-token step packs those ancestors into its prefix. Keys after that
//! tile are staged 32 at a time, once per tree row along its chain, and in
//! that pass every other row is masked. A row in a tree therefore takes the
//! same tiles as its one-token step.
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
//! The served chunk width is a fixed 256 keys for every token (issue #2917).
//! The one-token step at 2,048 keys was slower when the width varied: the
//! job median was slower, faster in 2 of 12 rounds, and the GPU median was
//! 1.52 ms against 1.41 ms, faster in 0 of 12 rounds. The tree and the
//! one-token step still ask for that fixed width together.
//!
//! Earlier versions, all exact, were set aside on speed, measured with
//! `cargo measure row-exact-tree-attention` at 65,536 keys over 10 layers:
//! a simdgroup per query head on the vector units matched MLX for one row
//! (11.5 ms) but cost 2.7 times that for four; 8x8 `simdgroup_matrix`
//! fragments ran 105 ms for four rows, their multiplies waiting on each
//! other and their fragments rebuilt element by element.
//!
//! The Metal is in `metal/astro_family_qwen35_row_exact_tree_attention_*`.

use mlx_bridge::{
    MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput, MlxMetalKernelTemplateArgument,
};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::gated_delta_tree::UploadedTreeRowChains;
use crate::metal_kernels::{
    ASTRO_FAMILY_QWEN35_ROW_EXACT_TREE_ATTENTION_MERGE,
    ASTRO_FAMILY_QWEN35_ROW_EXACT_TREE_ATTENTION_PARTIALS,
};
use model_primitives::metal_kernel_declaration::declare_metal_kernel;

/// The narrow width a straddling tree still knows how to stitch. Not served:
/// on the 64-key prefix kernel it slowed the one-token step at 2,048 keys.
const FINE_CHUNK_KEY_COUNT: i32 = 128;
/// The wide width a straddling tree still knows how to stitch. Not served.
const WIDE_CHUNK_KEY_COUNT: i32 = 512;
/// The fixed width a same-process race compares the position rule against.
/// Acceptance of a shape does not depend on which width is served.
const CHUNK_KEY_COUNT: i32 = 256;
/// Shared-prefix tile the serving path reads. A 128-key tile is a measured trial.
const SERVED_PREFIX_TILE_KEYS: i32 = 64;
/// Keys one staged tile holds. A chunk must be a whole number of these, or
/// the next chunk would start in the middle of a tile.
const KEY_TILE_COUNT: i32 = 32;
pub const HEAD_SIZE: i32 = 256;
const SIMDGROUP_WIDTH: i32 = 32;
/// Query vectors a matrix tile holds.
const TILE_VECTOR_COUNT: i32 = 16;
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

/// The two passes, declared once per model.
#[derive(Debug)]
pub struct RowExactTreeAttentionKernels {
    partials: MlxMetalKernel,
    merge: MlxMetalKernel,
}

impl RowExactTreeAttentionKernels {
    pub fn declare() -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            partials: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN35_ROW_EXACT_TREE_ATTENTION_PARTIALS,
                &[],
            )?,
            merge: declare_metal_kernel(&ASTRO_FAMILY_QWEN35_ROW_EXACT_TREE_ATTENTION_MERGE, &[])?,
        })
    }
}

/// One tree's attention over a full-attention layer's stored state.
pub struct RowExactTreeAttentionInputs<'inputs> {
    /// `[1, query heads, rows, 256]` bf16, rotated.
    pub queries: &'inputs MlxArray,
    /// The layer's whole key and value slabs, `[1, key-value heads,
    /// capacity, 256]` bf16, with the tree's rows already written after the
    /// context. The slabs are passed whole because a kernel input must be
    /// contiguous, and a view of the first tokens would be copied.
    pub key_slab: &'inputs MlxArray,
    pub value_slab: &'inputs MlxArray,
    /// Tokens stored before the tree's anchor.
    pub context_length: i32,
    pub row_chains: &'inputs UploadedTreeRowChains,
    pub scale: f32,
}

/// Whether the kernel takes these inputs: bf16 queries and slabs, head size
/// 256, 6, 8, or 16 query heads a key-value head, at most 16 rows in at most 8
/// matrix tiles, and the rows stored after the context. A caller falls back to MLX's attention otherwise.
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
        // One grid has one chunk width. A row on the other side of 8,192
        // still has to take the width its one-token step takes.
        None => stitch_rows_by_chunk_width(runtime, kernels, inputs, &widths),
    }
}

/// Keys one chunk holds for the token at `token_position`.
///
/// 128 keys before position 8,192 and 512 from there on made the 8-row and
/// 16-row trees at 61,440 keys faster (28.36 ms against 30.41 ms, and 43.04
/// ms against 49.06 ms). The one-token step at 2,048 keys was slower: job
/// median slower by 4.0 percent, faster in 2 of 12 rounds, and the GPU
/// median 1.52 ms against 1.41 ms, faster in 0 of 12 rounds. The served
/// width stays 256. `token_position` stays in the signature so a tree row
/// and its one-token step still ask the same way.
#[must_use]
pub fn chunk_key_count_for_token_position(token_position: i32) -> i32 {
    let _asked_for_the_same_row = token_position;
    CHUNK_KEY_COUNT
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

/// Two launches, one per width, then each row kept from the launch that
/// used its own width. A tree crosses 8,192 in a single round.
fn stitch_rows_by_chunk_width(
    runtime: &MlxRuntime,
    kernels: &RowExactTreeAttentionKernels,
    inputs: &RowExactTreeAttentionInputs<'_>,
    widths: &[i32],
) -> Result<MlxArray, MlxRuntimeError> {
    let narrow = launched_row_exact_tree_attention(
        runtime,
        kernels,
        inputs,
        FINE_CHUNK_KEY_COUNT,
        0,
        SERVED_PREFIX_TILE_KEYS,
    )?;
    let wide = launched_row_exact_tree_attention(
        runtime,
        kernels,
        inputs,
        WIDE_CHUNK_KEY_COUNT,
        0,
        SERVED_PREFIX_TILE_KEYS,
    )?;
    let mut joined: Option<MlxArray> = None;
    let mut row_start = 0;
    while row_start < widths.len() {
        let row_end = end_of_width_run(widths, row_start);
        let source = if widths[row_start] == FINE_CHUNK_KEY_COUNT {
            &narrow
        } else {
            &wide
        };
        let rows = slice_attended_rows(runtime, source, row_start, row_end)?;
        joined = Some(append_attended_rows(runtime, joined, rows)?);
        row_start = row_end;
    }
    joined.ok_or_else(|| attention_error("a tree has no rows to attend".to_owned()))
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
    let packed_queries = packed_queries(runtime, inputs.queries, &shape)?;
    let context_length = runtime.array_from_i32(&[inputs.context_length], &[1])?;
    let scale = runtime.array_from_f32(&[inputs.scale], &[1])?;
    let partials = run_partials(
        runtime,
        kernels,
        inputs,
        &shape,
        &[&packed_queries, &context_length, &scale],
    )?;
    run_merge(runtime, kernels, inputs, &shape, &partials, &context_length)
}

struct TreeAttentionShape {
    key_value_head_count: i32,
    /// Query heads a key-value head serves.
    query_group: i32,
    row_count: i32,
    padded_vector_count: i32,
    chunk_count: i32,
    chunk_key_count: i32,
    prefix_tile_keys: i32,
    /// Query tiles one threadgroup stages together.
    tiles_per_threadgroup: i32,
    tile_group_count: i32,
}

impl TreeAttentionShape {
    /// Query vectors a key-value head attends for: every row of each of its
    /// query heads.
    fn vector_count(&self) -> i32 {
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
fn supported_query_group(query_shape: &[i32], slab_shape: &[i32], row_count: i32) -> Option<i32> {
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
             after {} context tokens: bf16, head size {HEAD_SIZE}, one of \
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
            "chunk keys {chunk_key_count} must be a positive multiple of {KEY_TILE_COUNT}, \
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
    ranks_and_head_size(inputs, query_shape, slab_shape, row_count, query_group)
        && dtypes_are_supported_half_precision(inputs)
        && rows_fit_after_the_context(inputs, slab_shape, row_count)
}

fn ranks_and_head_size(
    inputs: &RowExactTreeAttentionInputs<'_>,
    query_shape: &[i32],
    slab_shape: &[i32],
    row_count: i32,
    query_group: i32,
) -> bool {
    query_shape.len() == 4
        && slab_shape.len() == 4
        && query_shape[3] == HEAD_SIZE
        && slab_shape[3] == HEAD_SIZE
        && query_shape[2] == row_count
        && row_count <= MAXIMUM_ROW_COUNT
        && inputs.value_slab.shape() == slab_shape
        && slab_shape[1] > 0
        && query_group > 0
}

fn dtypes_are_supported_half_precision(inputs: &RowExactTreeAttentionInputs<'_>) -> bool {
    let activation_dtype = inputs.queries.dtype();
    matches!(activation_dtype, MlxDtype::BFloat16 | MlxDtype::Float16)
        && inputs.key_slab.dtype() == activation_dtype
        && inputs.value_slab.dtype() == activation_dtype
}

/// A chain is never longer than the tree's rows, and the rows are what the
/// slab holds after the context. `maximum_chain` is padded to a power of
/// two and may pass the slab's end, so the fit uses the row count.
fn rows_fit_after_the_context(
    inputs: &RowExactTreeAttentionInputs<'_>,
    slab_shape: &[i32],
    row_count: i32,
) -> bool {
    inputs.context_length + row_count <= slab_shape[2]
}

fn chunk_and_tiles_divide(
    chunk_key_count: i32,
    prefix_tile_keys: i32,
    tiles_per_threadgroup: i32,
    row_tile_count: i32,
) -> bool {
    chunk_key_count > 0
        && chunk_key_count % KEY_TILE_COUNT == 0
        && (prefix_tile_keys == 64 || prefix_tile_keys == 128)
        && tiles_per_threadgroup > 0
        && row_tile_count % tiles_per_threadgroup == 0
}

/// `[key-value heads, padded vectors, 256]`: each key-value head's vectors
/// row by row, every query head of a row together, padded with zero vectors
/// to whole matrix tiles. Packing a row's vectors together lets a tile sit
/// out the passes of rows it does not hold: with heads one after another, a
/// 16-row tree put every row in every tile, and each of the 16 passes over a
/// key tile past the context multiplied all 96 vectors to use 6.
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

/// `[1, heads, rows, 256]` as each key-value head's vectors row by row,
/// `[key-value heads, rows * group, 256]` with `vector = row * group + head`.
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

fn template_arguments(
    shape: &TreeAttentionShape,
    maximum_chain: i32,
    activation_dtype: MlxDtype,
) -> Vec<MlxMetalKernelTemplateArgument> {
    vec![
        model_primitives::metal_kernel_template::dtype("T", activation_dtype),
        integer_argument("QUERY_GROUP", shape.query_group),
        integer_argument("ROW_TILES", shape.tiles_per_threadgroup),
        integer_argument("CHUNK_KEYS", shape.chunk_key_count),
        integer_argument("MAXIMUM_CHAIN", maximum_chain),
    ]
}

fn integer_argument(name: &'static str, value: i32) -> MlxMetalKernelTemplateArgument {
    MlxMetalKernelTemplateArgument::Integer {
        name,
        integer_template_argument: value,
    }
}

/// `per_call_inputs` are the packed queries, the context length and the scale.
fn run_partials(
    runtime: &MlxRuntime,
    kernels: &RowExactTreeAttentionKernels,
    inputs: &RowExactTreeAttentionInputs<'_>,
    shape: &TreeAttentionShape,
    per_call_inputs: &[&MlxArray; 3],
) -> Result<Vec<MlxArray>, MlxRuntimeError> {
    let [packed_queries, context_length, scale] = *per_call_inputs;
    let partial_rows = vec![
        shape.key_value_head_count,
        shape.chunk_count,
        shape.padded_vector_count,
    ];
    let mut output_rows = partial_rows.clone();
    output_rows.push(HEAD_SIZE);
    let activation_dtype = inputs.queries.dtype();
    let threadgroup_width = 2 * SIMDGROUP_WIDTH * shape.tiles_per_threadgroup;
    let mut partial_templates =
        template_arguments(shape, inputs.row_chains.maximum_chain(), activation_dtype);
    partial_templates.push(integer_argument("PREFIX_KEYS", shape.prefix_tile_keys));
    let mut outputs = runtime.apply_metal_kernel(
        &kernels.partials,
        &[
            packed_queries,
            inputs.key_slab,
            inputs.value_slab,
            context_length,
            scale,
            inputs.row_chains.row_chains(),
            inputs.row_chains.chain_lengths(),
            &runtime.array_from_i32(&[shape.chunk_count], &[1])?,
        ],
        &[
            MlxMetalKernelOutput::new(output_rows, MlxDtype::Float32),
            MlxMetalKernelOutput::new(partial_rows.clone(), MlxDtype::Float32),
            MlxMetalKernelOutput::new(partial_rows, MlxDtype::Float32),
            MlxMetalKernelOutput::new(
                vec![
                    shape.key_value_head_count * shape.chunk_count * shape.tile_group_count,
                    2,
                    shape.prefix_tile_keys,
                    HEAD_SIZE,
                ],
                activation_dtype,
            ),
        ],
        [
            threadgroup_width * shape.key_value_head_count,
            shape.chunk_count,
            shape.tile_group_count,
        ],
        [threadgroup_width, 1, 1],
        &partial_templates,
    )?;
    outputs.pop();
    Ok(outputs)
}

fn run_merge(
    runtime: &MlxRuntime,
    kernels: &RowExactTreeAttentionKernels,
    inputs: &RowExactTreeAttentionInputs<'_>,
    shape: &TreeAttentionShape,
    partials: &[MlxArray],
    context_length: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    let [chunk_outputs, chunk_maxima, chunk_sums] = partials else {
        return Err(attention_error(
            "the partials pass returned the wrong number of outputs".to_owned(),
        ));
    };
    let activation_dtype = inputs.queries.dtype();
    let vector_count = shape.vector_count();
    let mut outputs = runtime.apply_metal_kernel(
        &kernels.merge,
        &[
            chunk_outputs,
            chunk_maxima,
            chunk_sums,
            context_length,
            inputs.row_chains.chain_lengths(),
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
        &template_arguments(shape, inputs.row_chains.maximum_chain(), activation_dtype),
    )?;
    outputs
        .pop()
        .ok_or_else(|| attention_error("the merge pass returned no output".to_owned()))
}

fn attention_error(description: String) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: "attend over a draft tree row-exactly",
        description,
    }
}
