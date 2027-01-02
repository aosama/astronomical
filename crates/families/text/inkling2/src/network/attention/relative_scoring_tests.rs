use mlx_bridge::{MlxArray, MlxDtype};
use model_primitives::synthetic_weights_test_support::initialize_test_runtime;
use runtime_integration::MlxRuntime;
use serial_test::file_serial;

use super::{AttentionQueries, attend, queries_per_block};
use crate::request_memory::AttentionView;

const QUERY_HEADS: i32 = 4;
const KEY_HEADS: i32 = 2;
const HEAD_DIMENSION: i32 = 8;
const QUERY_COUNT: i32 = 7;
const EARLIER_KEYS: i32 = 9;
const RELATIVE_EXTENT: i32 = 5;
/// How far one attended channel may sit from the same channel scored with
/// another block size. MLX's matrix product rounds differently by row count
/// on some hosts: an x86-64 Linux runner measured one float32 step (6e-8 at
/// these magnitudes) between blocks of two queries and all seven at once,
/// while other runners of the same lane agreed exactly. A block that dropped,
/// repeated or misplaced a query is wrong by about the size of the rows
/// themselves, five orders of magnitude above this bound.
const LARGEST_BLOCK_SIZE_GAP: f32 = 1e-5;

fn random(runtime: &MlxRuntime, shape: &[i32], seed: u64) -> MlxArray {
    let key = runtime.random_key(seed).expect("a random key");
    runtime
        .random_normal(shape, MlxDtype::Float32, 0.0, 1.0, &key)
        .expect("random rows")
}

/// Attends `QUERY_COUNT` queries that follow `EARLIER_KEYS` stored keys,
/// with score arrays limited to `score_block_bytes`.
fn attended(runtime: &MlxRuntime, score_block_bytes: u64) -> Vec<f32> {
    let key_count = EARLIER_KEYS + QUERY_COUNT;
    let attention_view = AttentionView {
        keys: random(runtime, &[1, KEY_HEADS, key_count, HEAD_DIMENSION], 1),
        values: random(runtime, &[1, KEY_HEADS, key_count, HEAD_DIMENSION], 2),
        keys_slab: None,
        values_slab: None,
        query_positions: runtime
            .arange_f32(f64::from(EARLIER_KEYS), f64::from(key_count), 1.0)
            .expect("positions"),
        key_positions: runtime
            .arange_f32(0.0, f64::from(key_count), 1.0)
            .expect("positions"),
    };
    let queries = random(runtime, &[1, QUERY_HEADS, QUERY_COUNT, HEAD_DIMENSION], 3);
    let distance_bias = random(runtime, &[1, QUERY_COUNT, QUERY_HEADS, RELATIVE_EXTENT], 4);
    let sink_logits = random(runtime, &[1, QUERY_COUNT, QUERY_HEADS], 5);
    let rows = attend(
        runtime,
        &AttentionQueries {
            queries: &queries,
            distance_bias: &distance_bias,
            sink_logits: &sink_logits,
            query_positions: &attention_view.query_positions,
            score_scale: 0.35,
            score_block_bytes,
            visible_window_tokens: None,
        },
        &attention_view,
    )
    .expect("attention runs");
    assert_eq!(rows.shape(), [1, QUERY_COUNT, QUERY_HEADS, HEAD_DIMENSION]);
    rows.to_vec_f32().expect("rows are readable")
}

fn assert_block_size_does_not_matter(at_once: &[f32], in_blocks: &[f32], block_description: &str) {
    assert_eq!(at_once.len(), in_blocks.len());
    for (channel_index, (whole_channel, block_channel)) in at_once.iter().zip(in_blocks).enumerate()
    {
        let channel_gap = (whole_channel - block_channel).abs();
        assert!(
            channel_gap <= LARGEST_BLOCK_SIZE_GAP,
            "{block_description}: channel {channel_index} is {channel_gap} apart ({whole_channel} at once, {block_channel} in blocks)"
        );
    }
}

#[test]
fn should_size_a_block_by_the_bytes_of_one_score_array() {
    // 24 heads against 32,768 keys is 3,145,728 bytes a query.
    assert_eq!(queries_per_block(24, 32_768, 256 * 1_048_576), 85);
    // A whole 1,024-token chunk fits until the context passes 2,730 keys.
    assert_eq!(queries_per_block(24, 2_730, 256 * 1_048_576), 1_024);
    assert_eq!(queries_per_block(24, 2_731, 256 * 1_048_576), 1_023);
}

#[test]
fn should_never_cut_a_block_to_one_query_however_small_the_allowance() {
    assert_eq!(queries_per_block(24, 32_768, 0), 2);
    assert_eq!(queries_per_block(24, i32::MAX, 1), 2);
    assert_eq!(queries_per_block(0, 0, u64::MAX), i32::MAX);
}

#[test]
#[file_serial]
fn should_give_the_same_rows_scored_at_once_and_in_blocks() {
    let runtime = initialize_test_runtime();
    let at_once = attended(&runtime, u64::MAX);
    // Two queries a block: blocks of 2, 2 and 3, the last one taking the
    // query that would otherwise stand alone.
    let two_query_blocks = attended(&runtime, 0);
    assert_block_size_does_not_matter(&at_once, &two_query_blocks, "two queries a block");
    // Three queries a block: 3, then 4.
    let bytes_for_three_queries = 3 * QUERY_HEADS as u64 * (EARLIER_KEYS + QUERY_COUNT) as u64 * 4;
    assert_block_size_does_not_matter(
        &at_once,
        &attended(&runtime, bytes_for_three_queries),
        "three queries a block",
    );
}
