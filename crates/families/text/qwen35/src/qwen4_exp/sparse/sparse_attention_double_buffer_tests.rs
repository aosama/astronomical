//! Edge, negative, and multi-row GPU parity tests for the double-buffered
//! contiguous sparse block SDPA kernel.

use mlx_bridge::{MlxArray, MlxDtype};
use serial_test::file_serial;

use super::{
    SparseAttentionKernels, SparseBlockSdpaInputs, assert_contiguous_matches_paged_sdpa,
    deterministic_proof_bf16, test_runtime,
};

fn make_sdpa_inputs<'a>(
    qkv: (&'a MlxArray, &'a MlxArray, &'a MlxArray),
    meta: (&'a MlxArray, &'a MlxArray, &'a MlxArray),
    compress_ratio: i32,
    attention_scale: f32,
) -> SparseBlockSdpaInputs<'a> {
    SparseBlockSdpaInputs {
        queries: qkv.0,
        key_slab: qkv.1,
        value_slab: qkv.2,
        kept_blocks: meta.0,
        query_ends: meta.1,
        complete_counts: meta.2,
        compress_ratio,
        attention_scale,
    }
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_reject_over_sram_and_zero_empty_double_buffered_sdpa_on_gpu() {
    let runtime = test_runtime();
    let kernels = SparseAttentionKernels::declare().expect("kernels declare");
    let scale = (256.0_f32).sqrt().recip();
    let q1 = deterministic_proof_bf16(&runtime, &[1, 16, 1, 256], 0.3).unwrap();
    let k_big = deterministic_proof_bf16(&runtime, &[1, 2, 32, 256], 0.5).unwrap();
    let v_big = deterministic_proof_bf16(&runtime, &[1, 2, 32, 256], 0.7).unwrap();
    let kept_one = runtime.array_from_u32(&[0], &[1, 1, 1]).unwrap();
    let q_end = runtime.array_from_i32(&[16], &[1]).unwrap();
    let comp_one = runtime.array_from_i32(&[1], &[1]).unwrap();
    let oversized = make_sdpa_inputs(
        (&q1, &k_big, &v_big),
        (&kept_one, &q_end, &comp_one),
        16,
        scale,
    );
    assert!(
        kernels
            .sparse_block_sdpa(&runtime, &oversized)
            .unwrap()
            .is_none()
    );

    // Edge: 0 live blocks (`kept_blocks` all >= complete_count, `tail_count == 0`) -> finite zeros.
    let k_slab = deterministic_proof_bf16(&runtime, &[1, 2, 24, 256], 1.1).unwrap();
    let v_slab = deterministic_proof_bf16(&runtime, &[1, 2, 24, 256], 1.3).unwrap();
    let oob_kept = runtime.array_from_u32(&[10, 11], &[1, 1, 2]).unwrap();
    let comp_four = runtime.array_from_i32(&[4], &[1]).unwrap();
    let empty_in = make_sdpa_inputs(
        (&q1, &k_slab, &v_slab),
        (&oob_kept, &q_end, &comp_four),
        4,
        scale,
    );
    let empty_out = kernels
        .sparse_block_sdpa(&runtime, &empty_in)
        .unwrap()
        .expect("runs");
    let empty_f32 = runtime.astype(&empty_out, MlxDtype::Float32).unwrap();
    runtime.evaluate_arrays(&[&empty_f32]).unwrap();
    assert!(empty_f32.to_vec_f32().unwrap().iter().all(|&v| v == 0.0));
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_paged_sdpa_for_single_block_and_multi_row_fast_prefetch_on_gpu() {
    let runtime = test_runtime();
    let kernels = SparseAttentionKernels::declare().expect("kernels declare");
    let scale = (256.0_f32).sqrt().recip();
    let k_slab = deterministic_proof_bf16(&runtime, &[1, 2, 24, 256], 1.1).unwrap();
    let v_slab = deterministic_proof_bf16(&runtime, &[1, 2, 24, 256], 1.3).unwrap();

    // Edge: 1 live block (`has_next = false`, no tail, `constant`-space `kept_blocks`).
    let q1 = deterministic_proof_bf16(&runtime, &[1, 16, 1, 256], 0.3).unwrap();
    let single_kept = runtime.array_from_u32(&[2], &[1, 1, 1]).unwrap();
    let q_end = runtime.array_from_i32(&[16], &[1]).unwrap();
    let comp_four = runtime.array_from_i32(&[4], &[1]).unwrap();
    let single_in = make_sdpa_inputs(
        (&q1, &k_slab, &v_slab),
        (&single_kept, &q_end, &comp_four),
        4,
        scale,
    );
    assert_contiguous_matches_paged_sdpa(&runtime, &kernels, &single_in, 4, 0);

    // Positive: `Q = 4, D = 256` exercises `fast_prefetch = true` across 4 verify rows + tail.
    let q4 = deterministic_proof_bf16(&runtime, &[1, 16, 4, 256], 0.9).unwrap();
    let kept_q4 = runtime
        .array_from_u32(
            &[0, 1, 2, 3, 1, 2, 3, 0, 2, 3, 0, 1, 3, 0, 1, 2],
            &[1, 4, 4],
        )
        .unwrap();
    let q_ends_4 = runtime.array_from_i32(&[19, 19, 19, 19], &[4]).unwrap();
    let comps_4 = runtime.array_from_i32(&[4, 4, 4, 4], &[4]).unwrap();
    let multi_in = make_sdpa_inputs(
        (&q4, &k_slab, &v_slab),
        (&kept_q4, &q_ends_4, &comps_4),
        4,
        scale,
    );
    assert_contiguous_matches_paged_sdpa(&runtime, &kernels, &multi_in, 4, 3);
}
