//! Which inputs the row-exact tree attention kernel takes. Anything it does
//! not take falls back to MLX's attention, so a refusal must be a clean
//! `false`, never an error halfway through a verify. The kernel's own
//! arithmetic is held to the one-row step and to float32 attention by
//! `cargo measure row-exact-tree-attention`.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::row_exact_one_row_attention::{
    RowExactOneRowAttentionInputs, row_exact_one_row_attention,
};
use super::row_exact_one_row_attention_tests::{
    f32_bit_patterns as array_f32_bit_patterns,
    gpu_supports_nax_one_row_attention as gpu_supports_nax_row_exact_attention,
};
use super::row_exact_tree_attention::{
    RowExactTreeAttentionInputs, RowExactTreeAttentionKernels, chunk_key_count_for_token_position,
    chunk_key_counts_for_rows, fits_attention_shape, launched_row_exact_tree_attention,
    row_exact_tree_attention, row_exact_tree_attention_accepts,
};
use crate::gated_delta::gated_delta_tree::TreeRowChains;

const HEAD_SIZE: i32 = 256;
const KEY_VALUE_HEAD_COUNT: i32 = 2;
const CONTEXT_LENGTH: i32 = 100;

fn test_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(512 * 1024 * 1024, 512 * 1024 * 1024)
            .expect("the tree attention test memory limits are valid"),
    )
    .expect("the direct MLX runtime initializes")
}

/// The shapes one acceptance check is made from.
struct Shapes {
    query_heads: i32,
    rows: usize,
    head_size: i32,
    slab_capacity: i32,
    query_dtype: MlxDtype,
    slab_dtype: MlxDtype,
}

impl Shapes {
    /// The 35B-A3B target's 4-row round, its slab filled exactly.
    fn fitting() -> Self {
        Self {
            query_heads: 16,
            rows: 4,
            head_size: HEAD_SIZE,
            slab_capacity: CONTEXT_LENGTH + 4,
            query_dtype: MlxDtype::BFloat16,
            slab_dtype: MlxDtype::BFloat16,
        }
    }

    fn accepted(&self, runtime: &MlxRuntime) -> bool {
        let mut parent_rows = vec![None];
        for row in 1..self.rows {
            parent_rows.push(Some(row - 1));
        }
        let row_chains = TreeRowChains::from_parent_rows(&parent_rows)
            .upload(runtime)
            .expect("the chains upload");
        let queries = zeros(
            runtime,
            &[1, self.query_heads, self.rows as i32, self.head_size],
            self.query_dtype,
        );
        let slab_shape = [1, KEY_VALUE_HEAD_COUNT, self.slab_capacity, self.head_size];
        let key_slab = zeros(runtime, &slab_shape, self.slab_dtype);
        let value_slab = zeros(runtime, &slab_shape, self.slab_dtype);
        row_exact_tree_attention_accepts(&RowExactTreeAttentionInputs {
            queries: &queries,
            key_slab: &key_slab,
            value_slab: &value_slab,
            context_length: CONTEXT_LENGTH,
            row_chains: &row_chains,
            scale: 1.0 / 16.0,
        })
    }
}

fn zeros(runtime: &MlxRuntime, shape: &[i32], dtype: MlxDtype) -> MlxArray {
    runtime.zeros(shape, dtype).expect("zeros build")
}

fn assert_tree_attention_shape_acceptance(runtime: &MlxRuntime) {
    assert_supported_tree_attention_shapes_accepted(runtime);
    assert_unsupported_tree_attention_shapes_refused(runtime);
}

fn assert_supported_tree_attention_shapes_accepted(runtime: &MlxRuntime) {
    // Positive & boundary: query_group = 4 across 1..16 rows (1..4 ROW_TILES, bf16 + fp16),
    // exact 4-row MoE slab, 3-row chain, 16-row group 6, 16-row group 8, and 8-row group 16.
    let accepted_cases = [
        Shapes::fitting(),
        Shapes {
            query_heads: 4 * KEY_VALUE_HEAD_COUNT,
            rows: 1,
            slab_capacity: CONTEXT_LENGTH + 1,
            ..Shapes::fitting()
        },
        Shapes {
            query_heads: 4 * KEY_VALUE_HEAD_COUNT,
            rows: 3,
            slab_capacity: CONTEXT_LENGTH + 3,
            ..Shapes::fitting()
        },
        Shapes {
            query_heads: 4 * KEY_VALUE_HEAD_COUNT,
            rows: 5,
            slab_capacity: CONTEXT_LENGTH + 5,
            query_dtype: MlxDtype::Float16,
            slab_dtype: MlxDtype::Float16,
            ..Shapes::fitting()
        },
        Shapes {
            query_heads: 4 * KEY_VALUE_HEAD_COUNT,
            rows: 9,
            slab_capacity: CONTEXT_LENGTH + 9,
            ..Shapes::fitting()
        },
        Shapes {
            query_heads: 4 * KEY_VALUE_HEAD_COUNT,
            rows: 16,
            slab_capacity: CONTEXT_LENGTH + 16,
            query_dtype: MlxDtype::Float16,
            slab_dtype: MlxDtype::Float16,
            ..Shapes::fitting()
        },
        Shapes {
            rows: 3,
            slab_capacity: CONTEXT_LENGTH + 3,
            ..Shapes::fitting()
        },
        Shapes {
            rows: 1,
            slab_capacity: CONTEXT_LENGTH + 1,
            ..Shapes::fitting()
        },
        Shapes {
            query_heads: 6 * KEY_VALUE_HEAD_COUNT,
            rows: 16,
            slab_capacity: CONTEXT_LENGTH + 16,
            ..Shapes::fitting()
        },
        Shapes {
            rows: 16,
            slab_capacity: CONTEXT_LENGTH + 16,
            ..Shapes::fitting()
        },
        Shapes {
            query_heads: 16 * KEY_VALUE_HEAD_COUNT,
            rows: 8,
            slab_capacity: CONTEXT_LENGTH + 8,
            ..Shapes::fitting()
        },
    ];
    for accepted in &accepted_cases {
        assert!(accepted.accepted(runtime));
    }
}

fn assert_unsupported_tree_attention_shapes_refused(runtime: &MlxRuntime) {
    // Negative: >16 rows (groups 4 and 6), short slab, unsupported query groups (3 and 12),
    // >8 rows at group 16, Float32 or mismatched dtypes, and non-256 head size.
    let refused_cases = [
        Shapes {
            query_heads: 4 * KEY_VALUE_HEAD_COUNT,
            rows: 17,
            slab_capacity: CONTEXT_LENGTH + 17,
            ..Shapes::fitting()
        },
        Shapes {
            query_heads: 6 * KEY_VALUE_HEAD_COUNT,
            rows: 17,
            slab_capacity: CONTEXT_LENGTH + 17,
            ..Shapes::fitting()
        },
        Shapes {
            slab_capacity: CONTEXT_LENGTH + 3,
            ..Shapes::fitting()
        },
        Shapes {
            query_heads: 3 * KEY_VALUE_HEAD_COUNT,
            ..Shapes::fitting()
        },
        Shapes {
            query_heads: 12 * KEY_VALUE_HEAD_COUNT,
            ..Shapes::fitting()
        },
        Shapes {
            query_heads: 16 * KEY_VALUE_HEAD_COUNT,
            rows: 9,
            slab_capacity: CONTEXT_LENGTH + 9,
            ..Shapes::fitting()
        },
        Shapes {
            query_dtype: MlxDtype::Float32,
            slab_dtype: MlxDtype::Float32,
            ..Shapes::fitting()
        },
        Shapes {
            query_dtype: MlxDtype::Float16,
            slab_dtype: MlxDtype::BFloat16,
            ..Shapes::fitting()
        },
        Shapes {
            head_size: 128,
            ..Shapes::fitting()
        },
    ];
    for refused in &refused_cases {
        assert!(!refused.accepted(runtime));
    }
}

#[test]
fn should_fit_the_four_attention_groups_the_kernel_is_proven_on() {
    // Group 4 (Qwen3.5-0.8B & Ternary-Bonsai-2-2B 8Q/2KV, Ternary-Bonsai-2-4B 16Q/4KV),
    // group 6 (dense 27B 24Q/4KV), group 8 (35B-A3B 16Q/2KV), and group 16 (Ornith 1.5 122B 32Q/2KV).
    assert!(fits_attention_shape(256, 8, 2));
    assert!(fits_attention_shape(256, 16, 4));
    assert!(fits_attention_shape(256, 24, 4));
    assert!(fits_attention_shape(256, 16, 2));
    assert!(fits_attention_shape(256, 32, 2));
}

#[test]
fn should_not_fit_another_head_size_group_or_an_uneven_grouping() {
    assert!(!fits_attention_shape(128, 16, 2));
    assert!(!fits_attention_shape(256, 6, 2));
    assert!(!fits_attention_shape(256, 24, 2));
    assert!(!fits_attention_shape(256, 4, 2));
    // Edge: 10 query heads do not divide over 4 key-value heads, and a
    // model with no key-value head has no group at all.
    assert!(!fits_attention_shape(256, 10, 4));
    assert!(!fits_attention_shape(256, 16, 0));
}

#[test]
fn should_scale_chunk_width_with_token_position() {
    assert_eq!(chunk_key_count_for_token_position(0), 256);
    assert_eq!(chunk_key_count_for_token_position(8_191), 256);
    assert_eq!(chunk_key_count_for_token_position(8_192), 512);
    assert_eq!(chunk_key_count_for_token_position(16_383), 512);
    assert_eq!(chunk_key_count_for_token_position(16_384), 1_024);
    assert_eq!(chunk_key_count_for_token_position(61_440), 1_024);
}

/// A one-token step and every row of a tree, including trees straddling 8,192
/// or 16,384, take the exact width of their own token position.
#[test]
fn should_give_each_tree_row_the_width_of_its_own_token() {
    assert_eq!(
        chunk_key_counts_for_rows(8_190, &[1, 2, 3]),
        vec![256, 256, 512]
    );
    assert_eq!(
        chunk_key_counts_for_rows(16_382, &[1, 2, 3]),
        vec![512, 512, 1_024]
    );
    assert_eq!(chunk_key_counts_for_rows(2_048, &[1, 16]), vec![256, 256]);
    assert_eq!(
        chunk_key_counts_for_rows(61_440, &[1, 16]),
        vec![1_024, 1_024]
    );
    assert_eq!(chunk_key_counts_for_rows(8_192, &[1]), vec![512]);
    assert_eq!(chunk_key_counts_for_rows(8_191, &[1]), vec![256]);
    assert_eq!(
        chunk_key_counts_for_rows(8_192, &[1])[0],
        chunk_key_counts_for_rows(8_190, &[1, 2, 3])[2]
    );
    assert_eq!(
        chunk_key_counts_for_rows(8_190, &[1, 3, 2, 3]),
        vec![256, 512, 256, 512]
    );
    assert_eq!(
        chunk_key_counts_for_rows(16_384, &[1])[0],
        chunk_key_counts_for_rows(16_382, &[1, 2, 3])[2]
    );
}

fn assert_zero_context_and_launch_refusals(runtime: &MlxRuntime) {
    let kernels = RowExactTreeAttentionKernels::declare().expect("kernels declare");
    let batch_two_queries = runtime
        .zeros(&[2, 24, 1, 256], MlxDtype::BFloat16)
        .expect("batch-2 queries");
    let single_queries = runtime
        .zeros(&[1, 24, 1, 256], MlxDtype::BFloat16)
        .expect("batch-1 queries");
    let slab = runtime
        .zeros(&[1, 4, 16, 256], MlxDtype::BFloat16)
        .expect("slab");
    let chains = TreeRowChains::from_parent_rows(&[None])
        .upload(runtime)
        .expect("chains");

    let zero_context = RowExactTreeAttentionInputs {
        queries: &single_queries,
        key_slab: &slab,
        value_slab: &slab,
        context_length: 0,
        row_chains: &chains,
        scale: 0.0625,
    };
    assert!(row_exact_tree_attention_accepts(&zero_context));

    // Negative: non-unit batch, negative context, and overflowing context + rows.
    for (queries, context_length) in [
        (&batch_two_queries, 8),
        (&single_queries, -1),
        (&single_queries, i32::MAX),
    ] {
        assert!(!row_exact_tree_attention_accepts(
            &RowExactTreeAttentionInputs {
                queries,
                key_slab: &slab,
                value_slab: &slab,
                context_length,
                row_chains: &chains,
                scale: 0.0625,
            }
        ));
    }

    // Negative launch arguments: invalid chunk_key_count, prefix_tile_keys, and
    // non-dividing query_tiles_per_threadgroup.
    for (chunk_keys, tiles_per_group, prefix_keys) in [
        (0, 0, 64),
        (-256, 0, 64),
        (32, 0, 64),
        (256, 0, 32),
        (256, 0, 128),
        (256, 2, 64),
    ] {
        assert!(
            launched_row_exact_tree_attention(
                runtime,
                &kernels,
                &zero_context,
                chunk_keys,
                tiles_per_group,
                prefix_keys,
            )
            .is_err(),
            "chunk={chunk_keys} tiles={tiles_per_group} prefix={prefix_keys} must be rejected"
        );
    }
}

#[test]
#[file_serial]
fn should_accept_supported_tree_attention_shapes_and_reject_invalid_inputs_and_launches() {
    let runtime = test_runtime();
    assert_tree_attention_shape_acceptance(&runtime);
    assert_zero_context_and_launch_refusals(&runtime);
}

fn branching_16_row_parents() -> [Option<usize>; 16] {
    [
        None,
        Some(0),
        Some(1),
        Some(2),
        Some(3),
        Some(0),
        Some(5),
        Some(6),
        Some(1),
        Some(8),
        Some(9),
        Some(10),
        Some(4),
        Some(12),
        Some(13),
        Some(14),
    ]
}

fn assert_every_tree_row_matches_its_one_row_step_bit_for_bit(
    runtime: &MlxRuntime,
    kernels: &RowExactTreeAttentionKernels,
    parent_rows: &[Option<usize>],
    key_value_heads: i32,
    query_group: i32,
    activation_dtype: MlxDtype,
    context_length: i32,
) {
    let row_count = parent_rows.len() as i32;
    let query_heads = key_value_heads * query_group;
    let slab_capacity = context_length + row_count;
    let host_chains = TreeRowChains::from_parent_rows(parent_rows);
    let uploaded_chains = host_chains.upload(runtime).expect("chains upload");
    let query_rng = runtime.random_key(3_765 + row_count as u64).unwrap();
    let key_rng = runtime.random_key(4_765 + context_length as u64).unwrap();
    let value_rng = runtime.random_key(5_765 + query_heads as u64).unwrap();
    let tree_queries = runtime
        .random_normal(
            &[1, query_heads, row_count, HEAD_SIZE],
            activation_dtype,
            0.0,
            1.0,
            &query_rng,
        )
        .expect("tree queries");
    let key_slab = runtime
        .random_normal(
            &[1, key_value_heads, slab_capacity, HEAD_SIZE],
            activation_dtype,
            0.0,
            1.0,
            &key_rng,
        )
        .expect("key slab");
    let value_slab = runtime
        .random_normal(
            &[1, key_value_heads, slab_capacity, HEAD_SIZE],
            activation_dtype,
            0.0,
            1.0,
            &value_rng,
        )
        .expect("value slab");
    let attention_scale = (HEAD_SIZE as f32).sqrt().recip();
    let tree_attended = row_exact_tree_attention(
        runtime,
        kernels,
        &RowExactTreeAttentionInputs {
            queries: &tree_queries,
            key_slab: &key_slab,
            value_slab: &value_slab,
            context_length,
            row_chains: &uploaded_chains,
            scale: attention_scale,
        },
    )
    .expect("tree attention runs");

    for row_index in 0..parent_rows.len() {
        assert_single_tree_row_matches_reconstructed_one_row_step(
            runtime,
            kernels,
            &host_chains,
            (&tree_queries, &key_slab, &value_slab, &tree_attended),
            context_length,
            attention_scale,
            row_index,
        );
    }
}

fn assert_single_tree_row_matches_reconstructed_one_row_step(
    runtime: &MlxRuntime,
    kernels: &RowExactTreeAttentionKernels,
    host_chains: &TreeRowChains,
    (tree_queries, key_slab, value_slab, tree_attended): (
        &MlxArray,
        &MlxArray,
        &MlxArray,
        &MlxArray,
    ),
    context_length: i32,
    attention_scale: f32,
    row_index: usize,
) {
    let chain_length = host_chains.chain_lengths[row_index] as usize;
    let chain_offset = row_index * (host_chains.maximum_chain as usize);
    let ancestor_chain = &host_chains.row_chains[chain_offset..chain_offset + chain_length];
    let mut visible_positions: Vec<i32> = (0..context_length).collect();
    for &ancestor_row in ancestor_chain {
        visible_positions.push(context_length + ancestor_row);
    }
    let visible_indices = runtime
        .array_from_i32(&visible_positions, &[visible_positions.len() as i32])
        .expect("visible indices");
    let row_index_array = runtime
        .array_from_i32(&[row_index as i32], &[1])
        .expect("row index");
    let linear_key_slab = runtime
        .take_axis(key_slab, &visible_indices, 2)
        .expect("gather linear keys");
    let linear_value_slab = runtime
        .take_axis(value_slab, &visible_indices, 2)
        .expect("gather linear values");
    let single_row_queries = runtime
        .take_axis(tree_queries, &row_index_array, 2)
        .expect("gather row query");
    let tree_row_attended = runtime
        .take_axis(tree_attended, &row_index_array, 2)
        .expect("gather attended row");
    let one_row_attended = row_exact_one_row_attention(
        runtime,
        kernels,
        &RowExactOneRowAttentionInputs {
            queries: &single_row_queries,
            key_slab: &linear_key_slab,
            value_slab: &linear_value_slab,
            context_length: context_length + (chain_length as i32) - 1,
            scale: attention_scale,
        },
    )
    .expect("one-row attention runs");

    assert_eq!(
        array_f32_bit_patterns(runtime, &tree_row_attended),
        array_f32_bit_patterns(runtime, &one_row_attended),
        "tree row {row_index} (chain_len={chain_length}, context={context_length}, dtype={:?}) diverged from 1-row step",
        tree_queries.dtype()
    );
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_one_row_step_bit_for_bit_for_query_group_four_across_16_row_trees_uneven_tiles_and_dtypes()
 {
    let runtime = test_runtime();
    let kernels = RowExactTreeAttentionKernels::declare().expect("kernels declare");
    if !gpu_supports_nax_row_exact_attention(&runtime, &kernels) {
        return;
    }
    let full_16_row_tree = branching_16_row_parents();

    // Positive: 16-row branching trees (`ROW_TILES = 4`) across 8Q/2KV and 16Q/4KV in bf16 + fp16.
    for (activation_dtype, key_value_heads) in [
        (MlxDtype::BFloat16, 2),
        (MlxDtype::Float16, 2),
        (MlxDtype::Float16, 4),
        (MlxDtype::BFloat16, 4),
    ] {
        assert_every_tree_row_matches_its_one_row_step_bit_for_bit(
            &runtime,
            &kernels,
            &full_16_row_tree,
            key_value_heads,
            4,
            activation_dtype,
            300,
        );
    }

    // Boundary: uneven row counts (2, 3, 5, 6, 11 rows -> partial 1/2/3-row tiles across
    // ROW_TILES = 1, 2, 3) and prefix tile (64), chunk (256), and width-tier (8,192) edges.
    for (row_count, activation_dtype, context_length) in [
        (2_usize, MlxDtype::Float16, 0_i32),
        (3, MlxDtype::BFloat16, 63),
        (3, MlxDtype::Float16, 64),
        (5, MlxDtype::Float16, 255),
        (11, MlxDtype::BFloat16, 256),
        (6, MlxDtype::Float16, 8_190),
    ] {
        assert_every_tree_row_matches_its_one_row_step_bit_for_bit(
            &runtime,
            &kernels,
            &full_16_row_tree[..row_count],
            2,
            4,
            activation_dtype,
            context_length,
        );
    }
}
