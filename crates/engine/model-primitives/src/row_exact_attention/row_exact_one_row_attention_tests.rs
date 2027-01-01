//! Unit and GPU parity tests for the zero-SRAM single-row path of row-exact
//! attention (`row_exact_one_row_attention`, issue #2651).

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::row_exact_one_row_attention::{
    RowExactOneRowAttentionInputs, row_exact_one_row_attention, row_exact_one_row_attention_accepts,
};
use super::row_exact_tree_attention::{
    HEAD_SIZE, RowExactTreeAttentionInputs, RowExactTreeAttentionKernels,
    launched_row_exact_tree_attention, row_exact_tree_attention, row_exact_tree_attention_accepts,
};
use crate::gated_delta::gated_delta_tree::TreeRowChains;

fn test_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(512 * 1024 * 1024, 512 * 1024 * 1024)
            .expect("the one-row attention test memory limits are valid"),
    )
    .expect("the direct MLX runtime initializes")
}

fn bf16_zeros(runtime: &MlxRuntime, shape: &[i32]) -> MlxArray {
    runtime
        .zeros(shape, MlxDtype::BFloat16)
        .expect("zeros build")
}

pub(super) fn f32_bit_patterns(runtime: &MlxRuntime, array: &MlxArray) -> Vec<u32> {
    let cast = runtime
        .astype(array, MlxDtype::Float32)
        .expect("cast to float32");
    runtime.evaluate_arrays(&[&cast]).expect("array evaluates");
    cast.to_vec_f32()
        .expect("float32 reads back")
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

fn assert_one_row_matches_tree_anchor(
    runtime: &MlxRuntime,
    kernels: &RowExactTreeAttentionKernels,
    two_row_chain: &crate::gated_delta::gated_delta_tree::UploadedTreeRowChains,
    query_group: i32,
    activation_dtype: MlxDtype,
    context_length: i32,
) {
    let query_heads = query_group * 2;
    let slab_capacity = context_length + 2;
    let query_key = runtime.random_key(2_651).expect("query key builds");
    let key_slab_key = runtime.random_key(2_652).expect("key slab key builds");
    let value_slab_key = runtime.random_key(2_653).expect("value slab key builds");
    let tree_queries = runtime
        .random_normal(
            &[1, query_heads, 2, HEAD_SIZE],
            activation_dtype,
            0.0,
            1.0,
            &query_key,
        )
        .expect("tree queries build");
    let one_row_queries = runtime
        .slice(
            &tree_queries,
            &[0, 0, 0, 0],
            &[1, query_heads, 1, HEAD_SIZE],
            &[1, 1, 1, 1],
        )
        .expect("anchor query slices");
    let key_slab = runtime
        .random_normal(
            &[1, 2, slab_capacity, HEAD_SIZE],
            activation_dtype,
            0.0,
            1.0,
            &key_slab_key,
        )
        .expect("keys build");
    let value_slab = runtime
        .random_normal(
            &[1, 2, slab_capacity, HEAD_SIZE],
            activation_dtype,
            0.0,
            1.0,
            &value_slab_key,
        )
        .expect("values build");
    let scale = (HEAD_SIZE as f32).sqrt().recip();

    let tree_output = row_exact_tree_attention(
        runtime,
        kernels,
        &RowExactTreeAttentionInputs {
            queries: &tree_queries,
            key_slab: &key_slab,
            value_slab: &value_slab,
            context_length,
            row_chains: two_row_chain,
            scale,
        },
    )
    .expect("multi-row tree attention runs");
    let tree_anchor = runtime
        .slice(
            &tree_output,
            &[0, 0, 0, 0],
            &[1, query_heads, 1, HEAD_SIZE],
            &[1, 1, 1, 1],
        )
        .expect("tree anchor slices");
    let one_row_output = row_exact_one_row_attention(
        runtime,
        kernels,
        &RowExactOneRowAttentionInputs {
            queries: &one_row_queries,
            key_slab: &key_slab,
            value_slab: &value_slab,
            context_length,
            scale,
        },
    )
    .expect("one-row attention runs");

    assert_eq!(
        f32_bit_patterns(runtime, &tree_anchor),
        f32_bit_patterns(runtime, &one_row_output),
        "bit-exact mismatch for group={query_group} dtype={activation_dtype:?} context={context_length}"
    );
}

#[test]
#[file_serial]
fn should_accept_one_row_inputs_across_supported_groups_dtypes_and_boundaries() {
    let runtime = test_runtime();
    for activation_dtype in [MlxDtype::BFloat16, MlxDtype::Float16] {
        for query_group in [4, 6, 8, 16] {
            for (context_length, slab_capacity) in
                [(0, 1), (63, 64), (64, 65), (255, 256), (256, 257)]
            {
                let queries = runtime
                    .zeros(&[1, query_group * 2, 1, HEAD_SIZE], activation_dtype)
                    .expect("queries build");
                let key_slab = runtime
                    .zeros(&[1, 2, slab_capacity, HEAD_SIZE], activation_dtype)
                    .expect("keys build");
                let value_slab = runtime
                    .zeros(&[1, 2, slab_capacity, HEAD_SIZE], activation_dtype)
                    .expect("values build");
                let inputs = RowExactOneRowAttentionInputs {
                    queries: &queries,
                    key_slab: &key_slab,
                    value_slab: &value_slab,
                    context_length,
                    scale: 1.0 / 16.0,
                };
                assert!(
                    row_exact_one_row_attention_accepts(&inputs),
                    "expected accept for dtype={activation_dtype:?} group={query_group} context={context_length}"
                );
            }
        }
        for unsupported_query_group in [3, 12] {
            let queries = runtime
                .zeros(
                    &[1, unsupported_query_group * 2, 1, HEAD_SIZE],
                    activation_dtype,
                )
                .expect("queries build");
            let slab = runtime
                .zeros(&[1, 2, 64, HEAD_SIZE], activation_dtype)
                .expect("slab builds");
            assert!(!row_exact_one_row_attention_accepts(
                &RowExactOneRowAttentionInputs {
                    queries: &queries,
                    key_slab: &slab,
                    value_slab: &slab,
                    context_length: 10,
                    scale: 1.0 / 16.0,
                }
            ));
        }
    }
}

#[test]
#[file_serial]
fn should_reject_invalid_one_row_context_bounds_and_batch_dimensions() {
    let runtime = test_runtime();
    let kernels = RowExactTreeAttentionKernels::declare().expect("kernels declare");
    let valid_queries = bf16_zeros(&runtime, &[1, 12, 1, HEAD_SIZE]);
    let valid_slab = bf16_zeros(&runtime, &[1, 2, 64, HEAD_SIZE]);
    let single_chain = TreeRowChains::from_parent_rows(&[None])
        .upload(&runtime)
        .expect("chain uploads");

    for invalid_context in [-1, 64, i32::MAX] {
        let invalid_inputs = RowExactOneRowAttentionInputs {
            queries: &valid_queries,
            key_slab: &valid_slab,
            value_slab: &valid_slab,
            context_length: invalid_context,
            scale: 1.0 / 16.0,
        };
        assert!(!row_exact_one_row_attention_accepts(&invalid_inputs));
        assert!(row_exact_one_row_attention(&runtime, &kernels, &invalid_inputs).is_err());
    }

    let batch_two_queries = bf16_zeros(&runtime, &[2, 12, 1, HEAD_SIZE]);
    let batch_two_slab = bf16_zeros(&runtime, &[2, 2, 64, HEAD_SIZE]);
    assert!(!row_exact_one_row_attention_accepts(
        &RowExactOneRowAttentionInputs {
            queries: &batch_two_queries,
            key_slab: &batch_two_slab,
            value_slab: &batch_two_slab,
            context_length: 10,
            scale: 1.0 / 16.0,
        }
    ));
    assert!(!row_exact_tree_attention_accepts(
        &RowExactTreeAttentionInputs {
            queries: &batch_two_queries,
            key_slab: &batch_two_slab,
            value_slab: &batch_two_slab,
            context_length: 10,
            row_chains: &single_chain,
            scale: 1.0 / 16.0,
        }
    ));
    assert!(!row_exact_tree_attention_accepts(
        &RowExactTreeAttentionInputs {
            queries: &valid_queries,
            key_slab: &valid_slab,
            value_slab: &valid_slab,
            context_length: -1,
            row_chains: &single_chain,
            scale: 1.0 / 16.0,
        }
    ));
}

#[test]
#[file_serial]
fn should_reject_invalid_one_row_shapes_dtypes_and_chunk_divisibility() {
    let runtime = test_runtime();
    let kernels = RowExactTreeAttentionKernels::declare().expect("kernels declare");
    let valid_queries = bf16_zeros(&runtime, &[1, 12, 1, HEAD_SIZE]);
    let valid_slab = bf16_zeros(&runtime, &[1, 2, 64, HEAD_SIZE]);
    let fp16_slab = runtime
        .zeros(&[1, 2, 64, HEAD_SIZE], MlxDtype::Float16)
        .expect("fp16 slab builds");
    let invalid_cases = [
        (
            bf16_zeros(&runtime, &[1, 12, 2, HEAD_SIZE]),
            valid_slab.retain().expect("retain"),
            valid_slab.retain().expect("retain"),
        ),
        (
            bf16_zeros(&runtime, &[1, 10, 1, HEAD_SIZE]),
            valid_slab.retain().expect("retain"),
            valid_slab.retain().expect("retain"),
        ),
        (
            bf16_zeros(&runtime, &[1, 12, 1, 128]),
            bf16_zeros(&runtime, &[1, 2, 64, 128]),
            bf16_zeros(&runtime, &[1, 2, 64, 128]),
        ),
        (
            bf16_zeros(&runtime, &[12, 1, HEAD_SIZE]),
            valid_slab.retain().expect("retain"),
            valid_slab.retain().expect("retain"),
        ),
        (
            valid_queries.retain().expect("retain"),
            fp16_slab.retain().expect("retain"),
            valid_slab.retain().expect("retain"),
        ),
        (
            valid_queries.retain().expect("retain"),
            valid_slab.retain().expect("retain"),
            fp16_slab,
        ),
        (
            valid_queries.retain().expect("retain"),
            valid_slab.retain().expect("retain"),
            bf16_zeros(&runtime, &[1, 2, 32, HEAD_SIZE]),
        ),
    ];
    for (queries, key_slab, value_slab) in &invalid_cases {
        let inputs = RowExactOneRowAttentionInputs {
            queries,
            key_slab,
            value_slab,
            context_length: 10,
            scale: 1.0 / 16.0,
        };
        assert!(!row_exact_one_row_attention_accepts(&inputs));
    }

    let single_chain = TreeRowChains::from_parent_rows(&[None])
        .upload(&runtime)
        .expect("chain uploads");
    assert!(
        launched_row_exact_tree_attention(
            &runtime,
            &kernels,
            &RowExactTreeAttentionInputs {
                queries: &valid_queries,
                key_slab: &valid_slab,
                value_slab: &valid_slab,
                context_length: 10,
                row_chains: &single_chain,
                scale: 1.0 / 16.0,
            },
            96,
            0,
            64,
        )
        .is_err(),
        "chunk_key_count=96 is not divisible by prefix_tile_keys=64 and must be rejected"
    );
}

pub(super) fn gpu_supports_nax_one_row_attention(
    runtime: &MlxRuntime,
    kernels: &RowExactTreeAttentionKernels,
) -> bool {
    let probe_queries = bf16_zeros(runtime, &[1, 8, 1, HEAD_SIZE]);
    let probe_slab = bf16_zeros(runtime, &[1, 2, 4, HEAD_SIZE]);
    let probe_output = match row_exact_one_row_attention(
        runtime,
        kernels,
        &RowExactOneRowAttentionInputs {
            queries: &probe_queries,
            key_slab: &probe_slab,
            value_slab: &probe_slab,
            context_length: 0,
            scale: 1.0 / 16.0,
        },
    ) {
        Ok(attended) => attended,
        Err(runtime_error) if runtime_error.to_string().contains("Unable to load kernel") => {
            return false;
        }
        Err(runtime_error) => panic!("unexpected one-row NAX probe launch error: {runtime_error}"),
    };
    match runtime.evaluate_arrays(&[&probe_output]) {
        Ok(()) => true,
        Err(runtime_error) if runtime_error.to_string().contains("Unable to load kernel") => false,
        Err(runtime_error) => panic!("unexpected one-row NAX probe eval error: {runtime_error}"),
    }
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_multi_row_tree_anchor_bit_for_bit_across_tile_and_chunk_boundaries() {
    let runtime = test_runtime();
    let kernels = RowExactTreeAttentionKernels::declare().expect("kernels declare");
    if !gpu_supports_nax_one_row_attention(&runtime, &kernels) {
        return;
    }
    let two_row_chain = TreeRowChains::from_parent_rows(&[None, Some(0)])
        .upload(&runtime)
        .expect("two-row chain uploads");

    // Covers QUERY_GROUP <= 8 (4, 6, 8) and > 8 (16), bf16 + fp16, multi-chunk
    // merge for every group, and tile (64), chunk (256), and chunk-width tier
    // (8,192 / 16,384) boundaries.
    for (query_group, activation_dtype, context_length) in [
        (4, MlxDtype::BFloat16, 0),
        (4, MlxDtype::BFloat16, 257),
        (4, MlxDtype::Float16, 256),
        (4, MlxDtype::Float16, 8_192),
        (6, MlxDtype::BFloat16, 0),
        (6, MlxDtype::BFloat16, 63),
        (6, MlxDtype::BFloat16, 255),
        (6, MlxDtype::Float16, 256),
        (6, MlxDtype::BFloat16, 8_191),
        (6, MlxDtype::BFloat16, 8_192),
        (6, MlxDtype::BFloat16, 16_383),
        (6, MlxDtype::BFloat16, 16_384),
        (8, MlxDtype::BFloat16, 64),
        (8, MlxDtype::BFloat16, 256),
        (16, MlxDtype::BFloat16, 257),
    ] {
        assert_one_row_matches_tree_anchor(
            &runtime,
            &kernels,
            &two_row_chain,
            query_group,
            activation_dtype,
            context_length,
        );
    }
}
