//! GPU exactness and validation tests for `astro_primitive_shared_kv_sparse_sdpa_paged`
//! and `astro_primitive_shared_kv_sparse_sdpa_reduce`.

use mlx_bridge::MlxDtype;
use runtime_integration::MlxRuntime;
use serial_test::file_serial;

use super::test_helpers::{cast_deterministic_array, max_abs_diff, test_runtime};
use super::{
    SHARED_KV_SKIP_PHYSICAL_SLOT, SharedKvSparseSdpaInputs, SharedKvSparseSdpaKernels,
    shared_kv_sparse_sdpa_paged,
};

struct ReferenceArgs<'a> {
    queries: &'a [f32],
    shared_kv_pool: &'a [f32],
    tail_slab: &'a [f32],
    kept_slots: &'a [u32],
    tail_counts: &'a [i32],
    tail_offsets: &'a [i32],
    query_heads: usize,
    query_count: usize,
    total_dim: usize,
    rope_dim: usize,
    tokens_per_block: usize,
    kept_block_count: usize,
    attention_scale: f32,
}

fn collect_visible_kv_rows<'a>(args: &ReferenceArgs<'a>, query_index: usize) -> Vec<&'a [f32]> {
    let mut visible_rows = Vec::new();
    for kept_position in 0..args.kept_block_count {
        let physical_slot = args.kept_slots[query_index * args.kept_block_count + kept_position];
        if physical_slot == SHARED_KV_SKIP_PHYSICAL_SLOT {
            continue;
        }
        let slot_base = (physical_slot as usize) * args.tokens_per_block * args.total_dim;
        for sub_token in 0..args.tokens_per_block {
            let row_start = slot_base + sub_token * args.total_dim;
            visible_rows.push(&args.shared_kv_pool[row_start..row_start + args.total_dim]);
        }
    }
    let tail_count = args.tail_counts[query_index].clamp(0, args.tokens_per_block as i32) as usize;
    let tail_start = args.tail_offsets[query_index].max(0) as usize;
    for sub_token in 0..tail_count {
        let row_start = (tail_start + sub_token) * args.total_dim;
        visible_rows.push(&args.tail_slab[row_start..row_start + args.total_dim]);
    }
    visible_rows
}

fn host_shared_kv_sdpa_reference(args: &ReferenceArgs<'_>) -> Vec<f32> {
    let value_dim = args.total_dim - args.rope_dim;
    let mut output = vec![0.0_f32; args.query_heads * args.query_count * value_dim];
    for query_head in 0..args.query_heads {
        for query_index in 0..args.query_count {
            let visible_rows = collect_visible_kv_rows(args, query_index);
            if visible_rows.is_empty() {
                continue;
            }
            let query_base = (query_head * args.query_count + query_index) * args.total_dim;
            let mut scores = Vec::with_capacity(visible_rows.len());
            let mut max_score = f32::NEG_INFINITY;
            for kv_row in &visible_rows {
                let mut dot = 0.0_f32;
                for dim_index in 0..args.total_dim {
                    dot += args.queries[query_base + dim_index] * kv_row[dim_index];
                }
                let scaled = dot * args.attention_scale;
                scores.push(scaled);
                if scaled > max_score {
                    max_score = scaled;
                }
            }
            let mut exp_sum = 0.0_f32;
            let mut weights = Vec::with_capacity(scores.len());
            for score in scores {
                let weight = (score - max_score).exp();
                weights.push(weight);
                exp_sum += weight;
            }
            let output_base = (query_head * args.query_count + query_index) * value_dim;
            for (weight, kv_row) in weights.iter().zip(visible_rows.iter()) {
                let norm_weight = weight / exp_sum;
                for value_index in 0..value_dim {
                    output[output_base + value_index] +=
                        norm_weight * kv_row[args.rope_dim + value_index];
                }
            }
        }
    }
    output
}

struct SharedKvExactnessCase {
    query_heads: usize,
    query_count: usize,
    total_dim: usize,
    rope_dim: usize,
    tokens_per_block: usize,
    pool_slots: usize,
    kept_block_count: usize,
    dtype: MlxDtype,
    max_tolerance: f32,
}

struct PreparedCaseTensors {
    queries_mlx: mlx_bridge::MlxArray,
    queries_rt: Vec<f32>,
    pool_mlx: mlx_bridge::MlxArray,
    pool_rt: Vec<f32>,
    tail_mlx: mlx_bridge::MlxArray,
    tail_rt: Vec<f32>,
    kept_slots: Vec<u32>,
    tail_counts: Vec<i32>,
    tail_offsets: Vec<i32>,
    kept_mlx: mlx_bridge::MlxArray,
    counts_mlx: mlx_bridge::MlxArray,
    offsets_mlx: mlx_bridge::MlxArray,
}

fn build_slot_and_tail_schedule(case: &SharedKvExactnessCase) -> (Vec<u32>, Vec<i32>, Vec<i32>) {
    let mut kept_slots = Vec::with_capacity(case.query_count * case.kept_block_count);
    let mut tail_counts = Vec::with_capacity(case.query_count);
    let mut tail_offsets = Vec::with_capacity(case.query_count);
    for query_row in 0..case.query_count {
        for kept_position in 0..case.kept_block_count {
            if query_row % 2 == 1 && kept_position == case.kept_block_count - 1 {
                kept_slots.push(SHARED_KV_SKIP_PHYSICAL_SLOT);
            } else {
                kept_slots.push(((query_row * 3 + kept_position * 5) % case.pool_slots) as u32);
            }
        }
        tail_counts.push(((query_row % case.tokens_per_block) + 1) as i32);
        tail_offsets.push((query_row % 2) as i32);
    }
    (kept_slots, tail_counts, tail_offsets)
}

fn prepare_case_tensors(runtime: &MlxRuntime, case: &SharedKvExactnessCase) -> PreparedCaseTensors {
    let tail_capacity = case.tokens_per_block + 2;
    let (queries_mlx, queries_rt) = cast_deterministic_array(
        runtime,
        &[
            1,
            case.query_heads as i32,
            case.query_count as i32,
            case.total_dim as i32,
        ],
        0.4,
        case.dtype,
    );
    let (pool_mlx, pool_rt) = cast_deterministic_array(
        runtime,
        &[
            case.pool_slots as i32,
            case.tokens_per_block as i32,
            case.total_dim as i32,
        ],
        1.3,
        case.dtype,
    );
    let (tail_mlx, tail_rt) = cast_deterministic_array(
        runtime,
        &[1, tail_capacity as i32, case.total_dim as i32],
        2.7,
        case.dtype,
    );
    let (kept_slots, tail_counts, tail_offsets) = build_slot_and_tail_schedule(case);
    let kept_mlx = runtime
        .array_from_u32(
            &kept_slots,
            &[1, case.query_count as i32, case.kept_block_count as i32],
        )
        .expect("kept");
    let counts_mlx = runtime
        .array_from_i32(&tail_counts, &[case.query_count as i32])
        .expect("counts");
    let offsets_mlx = runtime
        .array_from_i32(&tail_offsets, &[case.query_count as i32])
        .expect("offsets");
    PreparedCaseTensors {
        queries_mlx,
        queries_rt,
        pool_mlx,
        pool_rt,
        tail_mlx,
        tail_rt,
        kept_slots,
        tail_counts,
        tail_offsets,
        kept_mlx,
        counts_mlx,
        offsets_mlx,
    }
}

fn assert_shared_kv_sdpa_case_matches_reference(
    runtime: &MlxRuntime,
    kernels: &SharedKvSparseSdpaKernels,
    case: &SharedKvExactnessCase,
) {
    let attention_scale = 1.0_f32 / (case.total_dim as f32).sqrt();
    let tensors = prepare_case_tensors(runtime, case);
    let gpu_output = shared_kv_sparse_sdpa_paged(
        runtime,
        kernels,
        &SharedKvSparseSdpaInputs {
            queries: &tensors.queries_mlx,
            shared_kv_pool: &tensors.pool_mlx,
            tail_shared_kv_slab: &tensors.tail_mlx,
            kept_physical_slots: &tensors.kept_mlx,
            tail_counts: &tensors.counts_mlx,
            tail_offsets: &tensors.offsets_mlx,
            rope_dim: case.rope_dim as i32,
            attention_scale,
        },
    )
    .expect("shared-KV SDPA succeeds");
    let gpu_f32 = runtime
        .array_to_vec_f32(
            &runtime
                .astype(&gpu_output, MlxDtype::Float32)
                .expect("f32 output"),
        )
        .expect("read gpu");
    let expected = host_shared_kv_sdpa_reference(&ReferenceArgs {
        queries: &tensors.queries_rt,
        shared_kv_pool: &tensors.pool_rt,
        tail_slab: &tensors.tail_rt,
        kept_slots: &tensors.kept_slots,
        tail_counts: &tensors.tail_counts,
        tail_offsets: &tensors.tail_offsets,
        query_heads: case.query_heads,
        query_count: case.query_count,
        total_dim: case.total_dim,
        rope_dim: case.rope_dim,
        tokens_per_block: case.tokens_per_block,
        kept_block_count: case.kept_block_count,
        attention_scale,
    });
    assert_eq!(gpu_f32.len(), expected.len());
    let diff = max_abs_diff(&gpu_f32, &expected);
    assert!(
        diff <= case.max_tolerance,
        "shared-KV SDPA mismatch for dtype={:?} D={} R={} C={} kept={}: max_diff={diff} > {}",
        case.dtype,
        case.total_dim,
        case.rope_dim,
        case.tokens_per_block,
        case.kept_block_count,
        case.max_tolerance
    );
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_reject_invalid_rope_splits_and_mismatched_shapes() {
    let runtime = test_runtime();
    let kernels = SharedKvSparseSdpaKernels::declare().expect("kernel declares");
    let queries = runtime
        .zeros(&[1, 4, 2, 128], MlxDtype::BFloat16)
        .expect("q");
    let pool = runtime
        .zeros(&[4, 4, 128], MlxDtype::BFloat16)
        .expect("pool");
    let tail = runtime
        .zeros(&[1, 4, 128], MlxDtype::BFloat16)
        .expect("tail");
    let kept = runtime.zeros(&[1, 2, 2], MlxDtype::UInt32).expect("kept");
    let counts = runtime.zeros(&[2], MlxDtype::Int32).expect("counts");
    let offsets = runtime.zeros(&[2], MlxDtype::Int32).expect("offsets");

    for bad_rope_dim in [0, 16, 128, 160] {
        let bad_inputs = SharedKvSparseSdpaInputs {
            queries: &queries,
            shared_kv_pool: &pool,
            tail_shared_kv_slab: &tail,
            kept_physical_slots: &kept,
            tail_counts: &counts,
            tail_offsets: &offsets,
            rope_dim: bad_rope_dim,
            attention_scale: 0.1,
        };
        assert!(shared_kv_sparse_sdpa_paged(&runtime, &kernels, &bad_inputs).is_err());
    }

    let wrong_dtype_pool = runtime
        .zeros(&[4, 4, 128], MlxDtype::Float32)
        .expect("pool f32");
    let mismatched_dtype = SharedKvSparseSdpaInputs {
        queries: &queries,
        shared_kv_pool: &wrong_dtype_pool,
        tail_shared_kv_slab: &tail,
        kept_physical_slots: &kept,
        tail_counts: &counts,
        tail_offsets: &offsets,
        rope_dim: 32,
        attention_scale: 0.1,
    };
    assert!(shared_kv_sparse_sdpa_paged(&runtime, &kernels, &mismatched_dtype).is_err());
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_handle_empty_kept_blocks_skip_sentinels_and_non_multiple_head_counts() {
    let runtime = test_runtime();
    let kernels = SharedKvSparseSdpaKernels::declare().expect("kernel declares");
    let query_heads = 5_usize; // Non-multiple of TG_HEADS=4 exercises inactive SIMDgroup guard.
    let query_count = 2_usize;
    let total_dim = 64_usize;
    let rope_dim = 32_usize;
    let value_dim = total_dim - rope_dim;
    let tokens_per_block = 4_usize;
    let scale = 1.0_f32 / (total_dim as f32).sqrt();

    let (q_mlx, q_host) = cast_deterministic_array(
        &runtime,
        &[1, query_heads as i32, query_count as i32, total_dim as i32],
        0.2,
        MlxDtype::Float32,
    );
    let (pool_mlx, pool_host) = cast_deterministic_array(
        &runtime,
        &[2, tokens_per_block as i32, total_dim as i32],
        0.9,
        MlxDtype::Float32,
    );
    let (tail_mlx, tail_host) = cast_deterministic_array(
        &runtime,
        &[1, tokens_per_block as i32, total_dim as i32],
        1.7,
        MlxDtype::Float32,
    );

    let empty_kept = runtime
        .zeros(&[1, query_count as i32, 0], MlxDtype::UInt32)
        .expect("empty kept");
    let counts = runtime.array_from_i32(&[0, 3], &[2]).expect("counts");
    let offsets = runtime.array_from_i32(&[0, 1], &[2]).expect("offsets");

    let output = shared_kv_sparse_sdpa_paged(
        &runtime,
        &kernels,
        &SharedKvSparseSdpaInputs {
            queries: &q_mlx,
            shared_kv_pool: &pool_mlx,
            tail_shared_kv_slab: &tail_mlx,
            kept_physical_slots: &empty_kept,
            tail_counts: &counts,
            tail_offsets: &offsets,
            rope_dim: rope_dim as i32,
            attention_scale: scale,
        },
    )
    .expect("tail-only launch succeeds");
    assert_eq!(
        output.shape(),
        vec![1, query_heads as i32, query_count as i32, value_dim as i32]
    );
    let gpu_host = runtime.array_to_vec_f32(&output).expect("gpu output");
    assert!(gpu_host.iter().all(|value| value.is_finite()));
    let expected = host_shared_kv_sdpa_reference(&ReferenceArgs {
        queries: &q_host,
        shared_kv_pool: &pool_host,
        tail_slab: &tail_host,
        kept_slots: &[],
        tail_counts: &[0, 3],
        tail_offsets: &[0, 1],
        query_heads,
        query_count,
        total_dim,
        rope_dim,
        tokens_per_block,
        kept_block_count: 0,
        attention_scale: scale,
    });
    let diff = max_abs_diff(&gpu_host, &expected);
    assert!(diff < 1e-5, "tail-only/masked-head mismatch: {diff}");
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_fp32_reference_on_mflashkv_shared_rope_split_geometry() {
    let runtime = test_runtime();
    let kernels = SharedKvSparseSdpaKernels::declare().expect("kernel declares");
    // Exact MFlashKV Pillar 2 geometry covering SPLIT_K=4 and SPLIT_K=16 paths.
    let cases = [
        SharedKvExactnessCase {
            query_heads: 8,
            query_count: 4,
            total_dim: 256,
            rope_dim: 64,
            tokens_per_block: 16,
            pool_slots: 12,
            kept_block_count: 5,
            dtype: MlxDtype::Float32,
            max_tolerance: 1e-5,
        },
        SharedKvExactnessCase {
            query_heads: 16,
            query_count: 1,
            total_dim: 256,
            rope_dim: 64,
            tokens_per_block: 16,
            pool_slots: 48,
            kept_block_count: 36,
            dtype: MlxDtype::BFloat16,
            max_tolerance: 2e-2,
        },
        SharedKvExactnessCase {
            query_heads: 8,
            query_count: 2,
            total_dim: 256,
            rope_dim: 64,
            tokens_per_block: 16,
            pool_slots: 12,
            kept_block_count: 5,
            dtype: MlxDtype::Float16,
            max_tolerance: 5e-3,
        },
        SharedKvExactnessCase {
            query_heads: 6,
            query_count: 3,
            total_dim: 128,
            rope_dim: 32,
            tokens_per_block: 4,
            pool_slots: 12,
            kept_block_count: 5,
            dtype: MlxDtype::BFloat16,
            max_tolerance: 2e-2,
        },
    ];
    for case in &cases {
        assert_shared_kv_sdpa_case_matches_reference(&runtime, &kernels, case);
    }
}
