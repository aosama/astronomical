//! Fused draft-tree GDN prework GPU exactness contract (issues #2654, #2962).
//!
//! Proves `astro_family_qwen35_gated_delta_tree_prework.metal` reproduces BOTH:
//! 1. The composed `tree_convolution` + `normalized_heads_from_convolution`
//!    reference bit-for-bit across 1-row, 4-row, 8-row, and 16-row draft
//!    trees, including pseudo-random inputs far from zero (`magnitude = 20.0`).
//! 2. The one-row `gdn_decode_prework` step bit-for-bit along every node's
//!    ancestor chain, guaranteeing draft-tree verification stays exact to
//!    single-token decode.
//! 3. Clean eligibility and operand validation refusal for unsupported dtypes,
//!    window widths, head dimensions, row-count boundaries, mismatched scales,
//!    and malformed window arrays.

use std::time::Duration;

use mlx_bridge::{MlxArray, MlxCompiledElementwiseGraphs, MlxDtype};
use model_serving::{
    CustomMetalKernelProbe, GdnTreePreworkInputs, GdnTreePreworkProbe,
    is_gdn_tree_prework_eligible, qwen3_5_gdn_decode_prework, qwen3_5_gdn_tree_prework,
    qwen3_5_gdn_tree_prework_kernel,
};
use runtime_integration::MlxRuntime;
use tokio::time::timeout;

use super::gdn_decode_prework_numerics::{
    SweptInputs, assert_bitwise_equal, normalized_and_scaled, prepare_runtime_and_kernel,
    scale_array, slice_reshape,
};

const KEY_HEAD_COUNT: i32 = 16;
const VALUE_HEAD_COUNT: i32 = 64;
const HEAD_DIMENSION: i32 = 128;
const KEY_DIMENSION: i32 = KEY_HEAD_COUNT * HEAD_DIMENSION;
const CONVOLUTION_DIMENSION: i32 = 2 * KEY_DIMENSION + VALUE_HEAD_COUNT * HEAD_DIMENSION;
const CONVOLUTION_WINDOW: i32 = 4;
const KEPT_STATE_ROW_COUNT: i32 = CONVOLUTION_WINDOW - 1;
const MAX_SUPPORTED_TREE_ROWS: i32 = 64;
const RMS_NORM_EPSILON: f32 = 1e-6;
const TEST_TIMEOUT: Duration = Duration::from_secs(115);

fn trailing_column_fixture(
    runtime: &MlxRuntime,
    rng_state: &mut u64,
    token_count: i32,
) -> (MlxArray, MlxArray, MlxArray, MlxArray, MlxArray, MlxArray) {
    let trailing_columns = 4_160_i32;
    let state = swept_bf16(
        runtime,
        rng_state,
        &[1, KEPT_STATE_ROW_COUNT, CONVOLUTION_DIMENSION],
        2.0,
    );
    let weight = swept_bf16(
        runtime,
        rng_state,
        &[CONVOLUTION_DIMENSION, CONVOLUTION_WINDOW, 1],
        1.0,
    );
    let query_scale = scale_array(runtime, HEAD_DIMENSION as f32, MlxDtype::BFloat16);
    let key_scale = scale_array(runtime, (HEAD_DIMENSION as f32).sqrt(), MlxDtype::BFloat16);
    let fused = swept_bf16(
        runtime,
        rng_state,
        &[1, token_count, CONVOLUTION_DIMENSION + trailing_columns],
        2.5,
    );
    let sliced = runtime
        .slice(
            &fused,
            &[0, 0, 0],
            &[1, token_count, CONVOLUTION_DIMENSION],
            &[1, 1, 1],
        )
        .expect("slice qkv prefix");
    (fused, sliced, state, weight, query_scale, key_scale)
}

#[tokio::test]
async fn should_match_sliced_decode_prework_bit_for_bit_with_fused_trailing_columns() {
    timeout(TEST_TIMEOUT, async {
        let (runtime, _graphs, decode_kernel) = prepare_runtime_and_kernel().await;
        let mut rng_state: u64 = 0x5EED_C0DE_0042_0099;
        // Exercise both single-row decode (`T = 1`) and 32-row tiled prefill (`T = 32`).
        for token_count in [1_i32, 32_i32] {
            let (fused_combined, sliced_qkv, state, weight, query_scale, key_scale) =
                trailing_column_fixture(&runtime, &mut rng_state, token_count);
            let from_fused = qwen3_5_gdn_decode_prework(
                &runtime,
                &decode_kernel,
                KEY_HEAD_COUNT,
                VALUE_HEAD_COUNT,
                HEAD_DIMENSION,
                &fused_combined,
                &state,
                &weight,
                &query_scale,
                &key_scale,
            )
            .expect("fused decode prework with trailing columns");
            let from_sliced = qwen3_5_gdn_decode_prework(
                &runtime,
                &decode_kernel,
                KEY_HEAD_COUNT,
                VALUE_HEAD_COUNT,
                HEAD_DIMENSION,
                &sliced_qkv,
                &state,
                &weight,
                &query_scale,
                &key_scale,
            )
            .expect("sliced decode prework");
            assert_bitwise_equal(&runtime, &from_fused.queries, &from_sliced.queries, "q");
            assert_bitwise_equal(&runtime, &from_fused.keys, &from_sliced.keys, "k");
            assert_bitwise_equal(&runtime, &from_fused.values, &from_sliced.values, "v");
            assert_bitwise_equal(
                &runtime,
                &from_fused.next_convolution_state,
                &from_sliced.next_convolution_state,
                "next_state",
            );
        }
    })
    .await
    .expect("trailing-column decode prework parity test timed out");
}

#[tokio::test]
async fn should_match_sliced_tree_prework_bit_for_bit_with_fused_trailing_columns() {
    timeout(TEST_TIMEOUT, async {
        let (runtime, _graphs, _decode_kernel) = prepare_runtime_and_kernel().await;
        let tree_kernel =
            qwen3_5_gdn_tree_prework_kernel(RMS_NORM_EPSILON).expect("declare tree prework kernel");
        let mut rng_state: u64 = 0x5EED_C0DE_0042_0100;
        let (fused_tree, sliced_tree, state, weight, query_scale, key_scale) =
            trailing_column_fixture(&runtime, &mut rng_state, 4);
        let window_indices = build_window_sources(&[None, Some(0), Some(0), Some(1)]);
        let windows = runtime
            .array_from_i32(&window_indices, &[window_indices.len() as i32])
            .expect("windows upload");
        let run_tree = |input| {
            qwen3_5_gdn_tree_prework(
                &runtime,
                &tree_kernel,
                &GdnTreePreworkInputs {
                    key_head_count: KEY_HEAD_COUNT,
                    value_head_count: VALUE_HEAD_COUNT,
                    head_dimension: HEAD_DIMENSION,
                    mixed_queries_keys_values: input,
                    convolution_state: &state,
                    convolution_weight: &weight,
                    convolution_windows: &windows,
                    query_scale: &query_scale,
                    key_scale: &key_scale,
                },
            )
            .expect("tree prework")
        };
        let tree_from_fused = run_tree(&fused_tree);
        let tree_from_sliced = run_tree(&sliced_tree);
        assert_bitwise_equal(
            &runtime,
            &tree_from_fused.queries,
            &tree_from_sliced.queries,
            "tree q",
        );
        assert_bitwise_equal(
            &runtime,
            &tree_from_fused.keys,
            &tree_from_sliced.keys,
            "tree k",
        );
        assert_bitwise_equal(
            &runtime,
            &tree_from_fused.values,
            &tree_from_sliced.values,
            "tree v",
        );
    })
    .await
    .expect("trailing-column tree prework parity test timed out");
}

#[tokio::test]
async fn should_match_composed_tree_prework_and_one_row_decode_bit_for_bit_at_one_four_and_eight_rows()
 {
    timeout(TEST_TIMEOUT, async {
        verify_tree_parity(&[None], 1.5).await;
        verify_tree_parity(&[None, Some(0), Some(0), Some(1)], 1.5).await;
        verify_tree_parity(
            &[
                None,
                Some(0),
                Some(0),
                Some(1),
                Some(1),
                Some(2),
                Some(3),
                Some(6),
            ],
            1.5,
        )
        .await;
    })
    .await
    .expect("1-, 4-, and 8-row tree prework parity must complete within 115 seconds");
}

#[tokio::test]
async fn should_match_composed_tree_prework_bit_for_bit_at_sixteen_rows_far_from_zero() {
    timeout(TEST_TIMEOUT, async {
        let parent_rows: Vec<Option<usize>> = (0..16)
            .map(|row| if row == 0 { None } else { Some((row - 1) / 2) })
            .collect();
        for magnitude in [0.05_f32, 0.5, 3.0, 20.0] {
            verify_tree_parity(&parent_rows, magnitude).await;
        }
    })
    .await
    .expect("16-row far-from-zero tree prework parity must complete within 115 seconds");
}

#[tokio::test]
async fn should_match_composed_tree_prework_and_one_row_decode_bit_for_bit_in_float16() {
    timeout(TEST_TIMEOUT, async {
        let parent_rows: Vec<Option<usize>> = (0..16)
            .map(|row| if row == 0 { None } else { Some((row - 1) / 2) })
            .collect();
        verify_tree_parity_with_dtype(&[None, Some(0), Some(0), Some(1)], 1.5, MlxDtype::Float16)
            .await;
        for magnitude in [0.05_f32, 0.5, 3.0, 20.0] {
            verify_tree_parity_with_dtype(&parent_rows, magnitude, MlxDtype::Float16).await;
        }
    })
    .await
    .expect("float16 tree prework parity must complete within 115 seconds");
}

#[tokio::test]
async fn should_pass_the_load_time_capability_probe_on_the_gpu() {
    let (runtime, _graphs, _tree_kernel, _decode_kernel) = prepare_runtime_and_kernels().await;
    GdnTreePreworkProbe::new(&runtime)
        .probe()
        .expect("load-time gdn_tree_prework capability probe must pass bit-for-bit");
}

#[tokio::test]
async fn should_enforce_eligibility_boundaries_for_row_counts_dtypes_and_geometry() {
    let (_runtime, _graphs, tree_kernel, _decode_kernel) = prepare_runtime_and_kernels().await;
    for accepted_row_count in [1, 4, MAX_SUPPORTED_TREE_ROWS] {
        for accepted_dtype in [MlxDtype::BFloat16, MlxDtype::Float16] {
            assert!(is_gdn_tree_prework_eligible(
                Some(&tree_kernel),
                accepted_row_count,
                accepted_dtype,
                HEAD_DIMENSION,
                CONVOLUTION_WINDOW,
            ));
        }
    }
    for (row_count, dtype, head_dimension, window_width) in [
        (0, MlxDtype::BFloat16, HEAD_DIMENSION, CONVOLUTION_WINDOW),
        (
            MAX_SUPPORTED_TREE_ROWS + 1,
            MlxDtype::BFloat16,
            HEAD_DIMENSION,
            CONVOLUTION_WINDOW,
        ),
        (4, MlxDtype::Float32, HEAD_DIMENSION, CONVOLUTION_WINDOW),
        (4, MlxDtype::BFloat16, 64, CONVOLUTION_WINDOW),
        (4, MlxDtype::BFloat16, HEAD_DIMENSION, 3),
    ] {
        assert!(!is_gdn_tree_prework_eligible(
            Some(&tree_kernel),
            row_count,
            dtype,
            head_dimension,
            window_width,
        ));
    }
}

#[tokio::test]
async fn should_reject_malformed_convolution_windows_and_mismatched_scale_dtypes() {
    let (runtime, _graphs, tree_kernel, _decode_kernel) = prepare_runtime_and_kernels().await;
    let mut random_generator_state = 0x5EED_CAFE_1234_5678_u64;
    let mixed = swept_bf16(
        &runtime,
        &mut random_generator_state,
        &[1, 4, CONVOLUTION_DIMENSION],
        1.0,
    );
    let state = swept_bf16(
        &runtime,
        &mut random_generator_state,
        &[1, KEPT_STATE_ROW_COUNT, CONVOLUTION_DIMENSION],
        1.0,
    );
    let weight = swept_bf16(
        &runtime,
        &mut random_generator_state,
        &[CONVOLUTION_DIMENSION, CONVOLUTION_WINDOW, 1],
        1.0,
    );
    let valid_windows = runtime
        .array_from_i32(&[0; 16], &[16])
        .expect("valid windows upload");
    let short_windows = runtime
        .array_from_i32(&[0, 1, 2, 3], &[4])
        .expect("short windows upload");
    let float_windows = runtime
        .array_from_f32(&[0.0; 16], &[16])
        .expect("float windows upload");
    let bf16_query_scale = scale_array(&runtime, HEAD_DIMENSION as f32, MlxDtype::BFloat16);
    let bf16_key_scale = scale_array(&runtime, (HEAD_DIMENSION as f32).sqrt(), MlxDtype::BFloat16);
    let f32_scale = runtime
        .array_from_f32(&[(HEAD_DIMENSION as f32).recip()], &[])
        .expect("f32 scale builds");

    for (windows, query_scale, key_scale, description) in [
        (
            &short_windows,
            &bf16_query_scale,
            &bf16_key_scale,
            "mismatched convolution_windows length",
        ),
        (
            &float_windows,
            &bf16_query_scale,
            &bf16_key_scale,
            "non-int32 convolution_windows dtype",
        ),
        (
            &valid_windows,
            &f32_scale,
            &bf16_key_scale,
            "non-bfloat16 query_scale dtype",
        ),
    ] {
        let launch_result = qwen3_5_gdn_tree_prework(
            &runtime,
            &tree_kernel,
            &GdnTreePreworkInputs {
                key_head_count: KEY_HEAD_COUNT,
                value_head_count: VALUE_HEAD_COUNT,
                head_dimension: HEAD_DIMENSION,
                mixed_queries_keys_values: &mixed,
                convolution_state: &state,
                convolution_weight: &weight,
                convolution_windows: windows,
                query_scale,
                key_scale,
            },
        );
        assert!(launch_result.is_err(), "{description} must fail validation");
    }
}

async fn verify_tree_parity(parent_rows: &[Option<usize>], magnitude: f32) {
    verify_tree_parity_with_dtype(parent_rows, magnitude, MlxDtype::BFloat16).await;
}

struct TreeParityArrays {
    mixed: MlxArray,
    state: MlxArray,
    weight: MlxArray,
    windows: MlxArray,
    query_scale: MlxArray,
    key_scale: MlxArray,
}

fn build_tree_parity_arrays(
    runtime: &MlxRuntime,
    parent_rows: &[Option<usize>],
    magnitude: f32,
    dtype: MlxDtype,
) -> TreeParityArrays {
    let row_count = parent_rows.len() as i32;
    let mut random_generator_state =
        0x2545_F491_4F6C_DD1D_u64 ^ (row_count as u64).wrapping_mul(0x9E37_79B9);
    let mut swept = SweptInputs {
        runtime,
        generator_state: &mut random_generator_state,
    };
    let mixed = swept.typed_array(&[1, row_count, CONVOLUTION_DIMENSION], magnitude, dtype);
    let state = swept.typed_array(
        &[1, KEPT_STATE_ROW_COUNT, CONVOLUTION_DIMENSION],
        magnitude,
        dtype,
    );
    let weight = swept.typed_array(&[CONVOLUTION_DIMENSION, CONVOLUTION_WINDOW, 1], 1.0, dtype);
    let window_indices = build_window_sources(parent_rows);
    let windows = runtime
        .array_from_i32(&window_indices, &[window_indices.len() as i32])
        .expect("windows upload");
    let query_scale = scale_array(runtime, HEAD_DIMENSION as f32, dtype);
    let key_scale = scale_array(runtime, (HEAD_DIMENSION as f32).sqrt(), dtype);
    TreeParityArrays {
        mixed,
        state,
        weight,
        windows,
        query_scale,
        key_scale,
    }
}

async fn verify_tree_parity_with_dtype(
    parent_rows: &[Option<usize>],
    magnitude: f32,
    dtype: MlxDtype,
) {
    let (runtime, graphs, tree_kernel, decode_kernel) = prepare_runtime_and_kernels().await;
    let row_count = parent_rows.len() as i32;
    let arrays = build_tree_parity_arrays(&runtime, parent_rows, magnitude, dtype);
    let fused = qwen3_5_gdn_tree_prework(
        &runtime,
        &tree_kernel,
        &GdnTreePreworkInputs {
            key_head_count: KEY_HEAD_COUNT,
            value_head_count: VALUE_HEAD_COUNT,
            head_dimension: HEAD_DIMENSION,
            mixed_queries_keys_values: &arrays.mixed,
            convolution_state: &arrays.state,
            convolution_weight: &arrays.weight,
            convolution_windows: &arrays.windows,
            query_scale: &arrays.query_scale,
            key_scale: &arrays.key_scale,
        },
    )
    .expect("fused tree prework succeeds");
    let (composed_queries, composed_keys, composed_values) = composed_tree_reference(
        &runtime,
        &graphs,
        row_count,
        &arrays.mixed,
        &arrays.state,
        &arrays.weight,
        &arrays.windows,
        &arrays.query_scale,
        &arrays.key_scale,
    );
    assert_bitwise_equal(
        &runtime,
        &fused.queries,
        &composed_queries,
        "composed queries",
    );
    assert_bitwise_equal(&runtime, &fused.keys, &composed_keys, "composed keys");
    assert_bitwise_equal(&runtime, &fused.values, &composed_values, "composed values");
    if row_count <= 8 {
        verify_against_one_row_decode(
            &runtime,
            &decode_kernel,
            parent_rows,
            &arrays.mixed,
            &arrays.state,
            &arrays.weight,
            &arrays.query_scale,
            &arrays.key_scale,
            &fused,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_against_one_row_decode(
    runtime: &MlxRuntime,
    decode_kernel: &mlx_bridge::MlxMetalKernel,
    parent_rows: &[Option<usize>],
    mixed: &MlxArray,
    initial_state: &MlxArray,
    weight: &MlxArray,
    query_scale: &MlxArray,
    key_scale: &MlxArray,
    fused: &model_serving::GdnTreePreworkOutput,
) {
    for row_index in 0..parent_rows.len() {
        let chain = ancestor_chain(parent_rows, row_index);
        let mut rolling_state = initial_state.retain().expect("retain state");
        let mut last_step = None;
        for node in chain {
            let row_qkv = runtime
                .slice(
                    mixed,
                    &[0, node as i32, 0],
                    &[1, node as i32 + 1, CONVOLUTION_DIMENSION],
                    &[1, 1, 1],
                )
                .expect("slice single row");
            let step = qwen3_5_gdn_decode_prework(
                runtime,
                decode_kernel,
                KEY_HEAD_COUNT,
                VALUE_HEAD_COUNT,
                HEAD_DIMENSION,
                &row_qkv,
                &rolling_state,
                weight,
                query_scale,
                key_scale,
            )
            .expect("1-row decode prework succeeds");
            rolling_state = step.next_convolution_state;
            last_step = Some((step.queries, step.keys, step.values));
        }
        let (expected_queries, expected_keys, expected_values) =
            last_step.expect("chain is non-empty");
        let tree_queries = slice_row(runtime, &fused.queries, row_index as i32);
        let tree_keys = slice_row(runtime, &fused.keys, row_index as i32);
        let tree_values = slice_row(runtime, &fused.values, row_index as i32);
        assert_bitwise_equal(
            runtime,
            &tree_queries,
            &expected_queries,
            "row vs 1-row decode queries",
        );
        assert_bitwise_equal(
            runtime,
            &tree_keys,
            &expected_keys,
            "row vs 1-row decode keys",
        );
        assert_bitwise_equal(
            runtime,
            &tree_values,
            &expected_values,
            "row vs 1-row decode values",
        );
    }
}

fn slice_row(runtime: &MlxRuntime, array: &MlxArray, row_index: i32) -> MlxArray {
    let shape = array.shape();
    runtime
        .slice(
            array,
            &[0, row_index, 0, 0],
            &[shape[0], row_index + 1, shape[2], shape[3]],
            &[1, 1, 1, 1],
        )
        .expect("slice output row")
}

fn ancestor_chain(parent_rows: &[Option<usize>], row: usize) -> Vec<usize> {
    let mut chain = Vec::new();
    let mut cursor = Some(row);
    while let Some(node) = cursor {
        chain.push(node);
        cursor = parent_rows[node];
    }
    chain.reverse();
    chain
}

fn build_window_sources(parent_rows: &[Option<usize>]) -> Vec<i32> {
    let mut sources = Vec::with_capacity(parent_rows.len() * CONVOLUTION_WINDOW as usize);
    for row in 0..parent_rows.len() {
        let mut reversed = Vec::with_capacity(CONVOLUTION_WINDOW as usize);
        let mut chain_row = Some(row);
        let mut state_row = KEPT_STATE_ROW_COUNT as usize;
        while reversed.len() < CONVOLUTION_WINDOW as usize {
            match chain_row {
                Some(current) => {
                    reversed.push(KEPT_STATE_ROW_COUNT + current as i32);
                    chain_row = parent_rows[current];
                }
                None => {
                    state_row -= 1;
                    reversed.push(state_row as i32);
                }
            }
        }
        reversed.reverse();
        sources.extend(reversed);
    }
    sources
}

#[allow(clippy::too_many_arguments)]
fn composed_tree_reference(
    runtime: &MlxRuntime,
    graphs: &MlxCompiledElementwiseGraphs,
    row_count: i32,
    mixed: &MlxArray,
    state: &MlxArray,
    weight: &MlxArray,
    windows: &MlxArray,
    query_scale: &MlxArray,
    key_scale: &MlxArray,
) -> (MlxArray, MlxArray, MlxArray) {
    let activated = composed_tree_convolution_and_silu(
        runtime, graphs, row_count, mixed, state, weight, windows,
    );
    split_and_normalize_heads(runtime, &activated, row_count, query_scale, key_scale)
}

fn composed_tree_convolution_and_silu(
    runtime: &MlxRuntime,
    graphs: &MlxCompiledElementwiseGraphs,
    row_count: i32,
    mixed: &MlxArray,
    state: &MlxArray,
    weight: &MlxArray,
    windows: &MlxArray,
) -> MlxArray {
    let sources = runtime
        .concatenate_axis(&[state, mixed], 1)
        .expect("concat state and mixed");
    let gathered = runtime
        .take_axis(&sources, windows, 1)
        .expect("gather windows");
    let reshaped = runtime
        .reshape(
            &gathered,
            &[row_count, CONVOLUTION_WINDOW, CONVOLUTION_DIMENSION],
        )
        .expect("reshape windows");
    let convolved = runtime
        .conv1d(&reshaped, weight, 1, 0, 1, CONVOLUTION_DIMENSION)
        .expect("conv1d");
    let convolved_rows = runtime
        .reshape(&convolved, &[1, row_count, CONVOLUTION_DIMENSION])
        .expect("reshape convolved");
    runtime
        .apply_compiled_silu(graphs, &convolved_rows)
        .expect("silu")
}

fn split_and_normalize_heads(
    runtime: &MlxRuntime,
    activated: &MlxArray,
    row_count: i32,
    query_scale: &MlxArray,
    key_scale: &MlxArray,
) -> (MlxArray, MlxArray, MlxArray) {
    let queries = slice_reshape(
        runtime,
        activated,
        0,
        KEY_DIMENSION,
        row_count,
        KEY_HEAD_COUNT,
        HEAD_DIMENSION,
    );
    let keys = slice_reshape(
        runtime,
        activated,
        KEY_DIMENSION,
        KEY_DIMENSION * 2,
        row_count,
        KEY_HEAD_COUNT,
        HEAD_DIMENSION,
    );
    let values = slice_reshape(
        runtime,
        activated,
        KEY_DIMENSION * 2,
        CONVOLUTION_DIMENSION,
        row_count,
        VALUE_HEAD_COUNT,
        HEAD_DIMENSION,
    );
    let normalized_queries = normalized_and_scaled(runtime, &queries, query_scale);
    let normalized_keys = normalized_and_scaled(runtime, &keys, key_scale);
    (normalized_queries, normalized_keys, values)
}

async fn prepare_runtime_and_kernels() -> (
    crate::common::DirectMlxTestRuntime,
    MlxCompiledElementwiseGraphs,
    mlx_bridge::MlxMetalKernel,
    mlx_bridge::MlxMetalKernel,
) {
    let (runtime, graphs, decode_kernel) = prepare_runtime_and_kernel().await;
    let tree_kernel =
        qwen3_5_gdn_tree_prework_kernel(RMS_NORM_EPSILON).expect("tree prework kernel declares");
    (runtime, graphs, tree_kernel, decode_kernel)
}

fn swept_bf16(
    runtime: &MlxRuntime,
    random_generator_state: &mut u64,
    shape: &[i32],
    magnitude: f32,
) -> MlxArray {
    SweptInputs {
        runtime,
        generator_state: random_generator_state,
    }
    .array(shape, magnitude)
}
