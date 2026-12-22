use memory_policy::kv_cache_format::AstroDecoderStateCacheKvFormat;
use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use crate::qwen3_5_core::model_math::quantized_kv_attention::QuantizedKvAttentionKernels;

use super::{
    QuantizedPagedSparseBlockSdpaInputs, QuantizedSparseAttentionKernels,
    QuantizedSparseBlockSdpaInputs,
};

fn sparse_test_runtime() -> MlxRuntime {
    let limits = MlxMemoryLimits::new(1 << 30, 1 << 28).expect("valid sparse test limits");
    MlxRuntime::initialize(limits).expect("MLX runtime initializes")
}

fn sparse_max_abs_diff(runtime: &MlxRuntime, actual: &MlxArray, expected: &MlxArray) -> f32 {
    let a = runtime
        .array_to_vec_f32(&runtime.astype(actual, MlxDtype::Float32).expect("cast a"))
        .expect("read a");
    let b = runtime
        .array_to_vec_f32(&runtime.astype(expected, MlxDtype::Float32).expect("cast b"))
        .expect("read b");
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn split_to_paged_pool_and_tail(
    runtime: &MlxRuntime,
    slab: &MlxArray,
    kv_heads: i32,
    complete_blocks: i32,
    compress: i32,
) -> (MlxArray, MlxArray) {
    let total_tokens = slab.shape()[2];
    let width = slab.shape()[3];
    let prefix_tokens = complete_blocks * compress;
    let prefix = runtime
        .slice(
            slab,
            &[0, 0, 0, 0],
            &[1, kv_heads, prefix_tokens, width],
            &[1, 1, 1, 1],
        )
        .expect("prefix slice");
    let reshaped = runtime
        .reshape(&prefix, &[kv_heads, complete_blocks, compress, width])
        .expect("reshape prefix");
    let pool = runtime
        .transpose_axes(&reshaped, &[1, 0, 2, 3])
        .expect("transpose pool");
    let tail = runtime
        .slice(
            slab,
            &[0, 0, prefix_tokens, 0],
            &[1, kv_heads, total_tokens, width],
            &[1, 1, 1, 1],
        )
        .expect("tail slice");
    (pool, tail)
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_contiguous_and_paged_quantized_sparse_block_sdpa_bit_for_bit() {
    let runtime = sparse_test_runtime();
    let quant_kernels = QuantizedKvAttentionKernels::declare().expect("declare quant");
    let sparse_kernels = QuantizedSparseAttentionKernels::declare().expect("declare sparse");
    let head_dim = 64_i32;
    let kv_heads = 2_i32;
    let query_heads = 4_i32;
    let compress = 4_i32;
    let complete_blocks = 6_i32;
    let tail_tokens = 2_i32;
    let total_tokens = complete_blocks * compress + tail_tokens;
    let scale = (head_dim as f32).sqrt().recip();

    let queries = runtime
        .random_normal(
            &[1, query_heads, 4, head_dim],
            MlxDtype::BFloat16,
            0.0,
            0.6,
            &runtime.random_key(401).expect("q"),
        )
        .expect("q");
    let keys = runtime
        .random_normal(
            &[1, kv_heads, total_tokens, head_dim],
            MlxDtype::BFloat16,
            0.0,
            0.6,
            &runtime.random_key(402).expect("k"),
        )
        .expect("k");
    let values = runtime
        .random_normal(
            &[1, kv_heads, total_tokens, head_dim],
            MlxDtype::BFloat16,
            0.0,
            0.6,
            &runtime.random_key(403).expect("v"),
        )
        .expect("v");

    let kept_blocks = runtime
        .array_from_u32(&[0, 2, 5, 0, 2, 5, 0, 2, 5, 0, 2, 5], &[1, 4, 3])
        .expect("kept");
    let query_ends = runtime
        .array_from_i32(&[total_tokens; 4], &[4])
        .expect("ends");
    let complete_counts = runtime
        .array_from_i32(&[complete_blocks; 4], &[4])
        .expect("complete");
    let tail_counts = runtime.array_from_i32(&[tail_tokens; 4], &[4]).expect("tc");
    let tail_offsets = runtime.array_from_i32(&[0; 4], &[4]).expect("to");

    for kv_format in [
        AstroDecoderStateCacheKvFormat::Int8,
        AstroDecoderStateCacheKvFormat::K8V5,
        AstroDecoderStateCacheKvFormat::Kv4,
    ] {
        let pk = quant_kernels
            .quantize_pack(&runtime, &keys, kv_format, false)
            .expect("pack k");
        let pv = quant_kernels
            .quantize_pack(&runtime, &values, kv_format, true)
            .expect("pack v");
        let contiguous_out = sparse_kernels
            .attend_contiguous(
                &runtime,
                &quant_kernels,
                &QuantizedSparseBlockSdpaInputs {
                    queries: &queries,
                    key_slab: &pk,
                    value_slab: &pv,
                    kept_blocks: &kept_blocks,
                    query_ends: &query_ends,
                    complete_counts: &complete_counts,
                    attention_scale: scale,
                    compress_ratio: compress,
                    kv_format,
                },
            )
            .expect("contiguous sparse");

        let (k_pool, tail_k) =
            split_to_paged_pool_and_tail(&runtime, &pk, kv_heads, complete_blocks, compress);
        let (v_pool, tail_v) =
            split_to_paged_pool_and_tail(&runtime, &pv, kv_heads, complete_blocks, compress);
        let paged_out = sparse_kernels
            .attend_paged(
                &runtime,
                &quant_kernels,
                &QuantizedPagedSparseBlockSdpaInputs {
                    queries: &queries,
                    key_pool: &k_pool,
                    value_pool: &v_pool,
                    tail_key_slab: &tail_k,
                    tail_value_slab: &tail_v,
                    kept_physical_slots: &kept_blocks,
                    tail_counts: &tail_counts,
                    tail_offsets: &tail_offsets,
                    attention_scale: scale,
                    compress_ratio: compress,
                    kv_format,
                },
            )
            .expect("paged sparse");
        let diff = sparse_max_abs_diff(&runtime, &contiguous_out, &paged_out);
        assert_eq!(
            diff, 0.0,
            "{kv_format:?} paged sparse must match contiguous sparse bit-for-bit"
        );
    }
}

#[test]
#[file_serial]
fn should_reject_invalid_quantized_sparse_block_sdpa_geometry_and_query_counts() {
    let runtime = sparse_test_runtime();
    let quant_kernels = QuantizedKvAttentionKernels::declare().expect("declare quant");
    let sparse_kernels = QuantizedSparseAttentionKernels::declare().expect("declare sparse");
    let head_dim = 64_i32;
    let scale = (head_dim as f32).sqrt().recip();
    let kv_format = AstroDecoderStateCacheKvFormat::K8V5;
    let key_bytes = kv_format
        .packed_key_bytes_per_head(head_dim as usize, 2)
        .expect("key bytes") as i32;
    let val_bytes = kv_format
        .packed_value_bytes_per_head(head_dim as usize, 2)
        .expect("val bytes") as i32;
    let valid_k = runtime
        .zeros(&[1, 1, 16, key_bytes], MlxDtype::UInt8)
        .expect("k");
    let valid_v = runtime
        .zeros(&[1, 1, 16, val_bytes], MlxDtype::UInt8)
        .expect("v");

    // Negative 1: Q > 16 must fail closed because merge kernel assumes Q <= 16.
    let q_too_wide = runtime
        .zeros(&[1, 4, 17, head_dim], MlxDtype::BFloat16)
        .expect("q17");
    let kept_17 = runtime.array_from_u32(&[0; 17], &[1, 17, 1]).expect("k17");
    let ends_17 = runtime.array_from_i32(&[16; 17], &[17]).expect("e17");
    let comp_17 = runtime.array_from_i32(&[4; 17], &[17]).expect("c17");
    assert!(
        sparse_kernels
            .attend_contiguous(
                &runtime,
                &quant_kernels,
                &QuantizedSparseBlockSdpaInputs {
                    queries: &q_too_wide,
                    key_slab: &valid_k,
                    value_slab: &valid_v,
                    kept_blocks: &kept_17,
                    query_ends: &ends_17,
                    complete_counts: &comp_17,
                    attention_scale: scale,
                    compress_ratio: 4,
                    kv_format,
                },
            )
            .is_err(),
        "Q > 16 must be rejected"
    );

    // Negative 2: Unquantized format and wrong packed value byte width must fail closed.
    let valid_q = runtime
        .zeros(&[1, 4, 2, head_dim], MlxDtype::BFloat16)
        .expect("q2");
    let kept_2 = runtime.array_from_u32(&[0, 0], &[1, 2, 1]).expect("k2");
    let ends_2 = runtime.array_from_i32(&[16, 16], &[2]).expect("e2");
    let comp_2 = runtime.array_from_i32(&[4, 4], &[2]).expect("c2");
    assert!(
        sparse_kernels
            .attend_contiguous(
                &runtime,
                &quant_kernels,
                &QuantizedSparseBlockSdpaInputs {
                    queries: &valid_q,
                    key_slab: &valid_k,
                    value_slab: &valid_v,
                    kept_blocks: &kept_2,
                    query_ends: &ends_2,
                    complete_counts: &comp_2,
                    attention_scale: scale,
                    compress_ratio: 4,
                    kv_format: AstroDecoderStateCacheKvFormat::Unquantized,
                },
            )
            .is_err(),
        "Unquantized format must be rejected"
    );
    let wrong_width_v = runtime
        .zeros(&[1, 1, 16, val_bytes + 4], MlxDtype::UInt8)
        .expect("bad v");
    assert!(
        sparse_kernels
            .attend_contiguous(
                &runtime,
                &quant_kernels,
                &QuantizedSparseBlockSdpaInputs {
                    queries: &valid_q,
                    key_slab: &valid_k,
                    value_slab: &wrong_width_v,
                    kept_blocks: &kept_2,
                    query_ends: &ends_2,
                    complete_counts: &comp_2,
                    attention_scale: scale,
                    compress_ratio: 4,
                    kv_format,
                },
            )
            .is_err(),
        "mismatched packed byte width must be rejected"
    );
}
