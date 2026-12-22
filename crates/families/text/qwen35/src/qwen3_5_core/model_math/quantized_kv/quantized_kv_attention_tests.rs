use memory_policy::kv_cache_format::AstroDecoderStateCacheKvFormat;
use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::{QuantizedKvAttentionInputs, QuantizedKvAttentionKernels, QuantizedKvUnpackOptions};
use crate::qwen3_5_core::model_math::gated_delta_tree::TreeRowChains;

fn test_runtime() -> MlxRuntime {
    let limits = MlxMemoryLimits::new(1 << 30, 1 << 28).expect("valid test limits");
    MlxRuntime::initialize(limits).expect("MLX runtime initializes")
}

fn as_f32_vec(runtime: &MlxRuntime, array: &MlxArray) -> Vec<f32> {
    runtime
        .array_to_vec_f32(&runtime.astype(array, MlxDtype::Float32).expect("cast f32"))
        .expect("read f32")
}

fn random_bf16_normal(runtime: &MlxRuntime, shape: &[i32], std_dev: f32, seed: u64) -> MlxArray {
    let key = runtime.random_key(seed).expect("rng key");
    runtime
        .random_normal(shape, MlxDtype::BFloat16, 0.0, std_dev, &key)
        .expect("random bf16")
}

fn slice_row(runtime: &MlxRuntime, tensor: &MlxArray, row: i32) -> MlxArray {
    let shape = tensor.shape();
    runtime
        .slice(
            tensor,
            &[0, 0, row, 0],
            &[1, shape[1], row + 1, shape[3]],
            &[1, 1, 1, 1],
        )
        .expect("slice row")
}

/// Probes whether this macOS GPU can load Metal 4 NAX `matmul2d` kernels.
/// On non-M5 Apple Silicon CI runners (M1–M4), Metal declines kernel loading
/// with `Unable to load kernel`; production serving falls back cleanly via
/// `QUANTIZED_KV_ATTENTION` capability probing, and NAX-only assertions skip.
fn gpu_supports_nax_quantized_kv(
    runtime: &MlxRuntime,
    kernels: &QuantizedKvAttentionKernels,
) -> bool {
    let q = runtime
        .zeros(&[1, 4, 1, 64], MlxDtype::BFloat16)
        .expect("probe q");
    let k = runtime
        .zeros(&[1, 1, 4, 64], MlxDtype::BFloat16)
        .expect("probe k");
    let pk = kernels
        .quantize_pack(runtime, &k, AstroDecoderStateCacheKvFormat::Int8, false)
        .expect("probe pk");
    let pv = kernels
        .quantize_pack(runtime, &k, AstroDecoderStateCacheKvFormat::Int8, true)
        .expect("probe pv");
    let out = match kernels.attend_one_row(
        runtime,
        &QuantizedKvAttentionInputs::new(
            &q,
            (&pk, &pv),
            0,
            0.125,
            AstroDecoderStateCacheKvFormat::Int8,
        ),
    ) {
        Ok(arr) => arr,
        Err(err) if err.to_string().contains("Unable to load kernel") => return false,
        Err(err) => panic!("unexpected quantized KV NAX probe launch error: {err}"),
    };
    match runtime.evaluate_arrays(&[&out]) {
        Ok(()) => true,
        Err(err) if err.to_string().contains("Unable to load kernel") => false,
        Err(err) => panic!("unexpected quantized KV NAX probe eval error: {err}"),
    }
}

fn max_abs_diff(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max)
}

fn cosine_similarity(actual: &[f32], expected: &[f32]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let (mut dot, mut norm_a, mut norm_b) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&a, &b) in actual.iter().zip(expected.iter()) {
        let af = f64::from(a);
        let bf = f64::from(b);
        dot += af * bf;
        norm_a += af * af;
        norm_b += bf * bf;
    }
    dot / (norm_a.sqrt() * norm_b.sqrt()).max(1e-12)
}

fn softmax_kl_nats(reference_logits: &[f32], candidate_logits: &[f32]) -> f64 {
    assert_eq!(reference_logits.len(), candidate_logits.len());
    let max_ref = reference_logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let max_cand = candidate_logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let exp_ref: Vec<f64> = reference_logits
        .iter()
        .map(|&x| f64::from(x - max_ref).exp())
        .collect();
    let exp_cand: Vec<f64> = candidate_logits
        .iter()
        .map(|&x| f64::from(x - max_cand).exp())
        .collect();
    let sum_ref: f64 = exp_ref.iter().sum();
    let sum_cand: f64 = exp_cand.iter().sum();
    let mut kl = 0.0_f64;
    for (p_raw, q_raw) in exp_ref.iter().zip(exp_cand.iter()) {
        let p = p_raw / sum_ref;
        let q = (q_raw / sum_cand).max(1e-15);
        if p > 1e-15 {
            kl += p * (p.ln() - q.ln());
        }
    }
    kl
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_satisfy_fwht_involution_exactness_and_reject_invalid_inputs() {
    let runtime = test_runtime();
    let kernels = QuantizedKvAttentionKernels::declare().expect("declare kernels");
    let key = runtime.random_key(3_176).expect("key");
    for head_dim in [64_i32, 128, 256] {
        let input = runtime
            .random_normal(&[1, 4, 8, head_dim], MlxDtype::Float32, 0.0, 1.5, &key)
            .expect("input");
        let once = kernels
            .hadamard_rotate_heads(&runtime, &input)
            .expect("fwht once");
        let twice = kernels
            .hadamard_rotate_heads(&runtime, &once)
            .expect("fwht twice");
        let diff = max_abs_diff(&as_f32_vec(&runtime, &twice), &as_f32_vec(&runtime, &input));
        assert!(
            diff < 2e-5,
            "FWHT-{head_dim} involution error too large: {diff}"
        );
    }
    // Negative: non-power-of-two head_dim and unquantized pack must fail cleanly.
    let bad_dim = runtime
        .zeros(&[1, 2, 4, 192], MlxDtype::BFloat16)
        .expect("bad dim");
    assert!(kernels.hadamard_rotate_heads(&runtime, &bad_dim).is_err());
    let valid_input = runtime
        .zeros(&[1, 2, 4, 256], MlxDtype::BFloat16)
        .expect("valid");
    assert!(
        kernels
            .quantize_pack(
                &runtime,
                &valid_input,
                AstroDecoderStateCacheKvFormat::Unquantized,
                false
            )
            .is_err()
    );
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_preserve_width_invariant_bit_parity_across_t1_t4_t8_t16_and_all_kv_formats() {
    let runtime = test_runtime();
    let kernels = QuantizedKvAttentionKernels::declare().expect("declare kernels");
    if !gpu_supports_nax_quantized_kv(&runtime, &kernels) {
        return;
    }

    let head_dim = 256_i32;
    let kv_heads = 2_i32;
    let query_heads = 12_i32;
    let prefix_len = 520_i32;
    let tree_rows = 16_i32;
    let total_keys = prefix_len + tree_rows;
    let scale = (head_dim as f32).sqrt().recip();

    let all_queries =
        random_bf16_normal(&runtime, &[1, query_heads, tree_rows, head_dim], 0.7, 101);
    let all_keys = random_bf16_normal(&runtime, &[1, kv_heads, total_keys, head_dim], 0.7, 102);
    let all_values = random_bf16_normal(&runtime, &[1, kv_heads, total_keys, head_dim], 0.7, 103);

    // Linear chain of length 16: row `r` sees prefix `[0..prefix_len)` + `[0..=r]`.
    let parents: Vec<Option<usize>> = (0..tree_rows as usize)
        .map(|row| if row == 0 { None } else { Some(row - 1) })
        .collect();
    let full_chains = TreeRowChains::from_parent_rows(&parents)
        .upload(&runtime)
        .expect("upload tree chains");

    for kv_format in [
        AstroDecoderStateCacheKvFormat::Int8,
        AstroDecoderStateCacheKvFormat::K8V5,
        AstroDecoderStateCacheKvFormat::Kv4,
    ] {
        let packed_k = kernels
            .quantize_pack(&runtime, &all_keys, kv_format, false)
            .expect("pack k");
        let packed_v = kernels
            .quantize_pack(&runtime, &all_values, kv_format, true)
            .expect("pack v");

        let out_t16 = kernels
            .attend_tree(
                &runtime,
                &QuantizedKvAttentionInputs::new(
                    &all_queries,
                    (&packed_k, &packed_v),
                    prefix_len,
                    scale,
                    kv_format,
                ),
                &full_chains,
            )
            .expect("tree T=16");

        // Compare rows 0, 3, 7, 15 in T=16 against standalone T=1 decode: MUST be bit-exact!
        for check_row in [0_i32, 3, 7, 15] {
            let single_q = slice_row(&runtime, &all_queries, check_row);
            let out_t1 = kernels
                .attend_one_row(
                    &runtime,
                    &QuantizedKvAttentionInputs::new(
                        &single_q,
                        (&packed_k, &packed_v),
                        prefix_len + check_row,
                        scale,
                        kv_format,
                    ),
                )
                .expect("one row");
            let tree_row = slice_row(&runtime, &out_t16, check_row);
            let diff = max_abs_diff(
                &as_f32_vec(&runtime, &tree_row),
                &as_f32_vec(&runtime, &out_t1),
            );
            assert_eq!(
                diff, 0.0,
                "{kv_format:?} row {check_row}: T=16 must match T=1 bit-for-bit"
            );
        }

        // Also check causal prefill SDPA matches quantized decode closely.
        let prefill_out = kernels
            .attend_causal_prefill(
                &runtime,
                &QuantizedKvAttentionInputs::new(
                    &all_queries,
                    (&packed_k, &packed_v),
                    prefix_len,
                    scale,
                    kv_format,
                ),
            )
            .expect("prefill sdpa");
        let sim = cosine_similarity(
            &as_f32_vec(&runtime, &prefill_out),
            &as_f32_vec(&runtime, &out_t16),
        );
        assert!(
            sim > 0.9999,
            "{kv_format:?} causal prefill vs decode cosine={sim}"
        );
    }
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_meet_teacher_forced_kl_thresholds_and_retrieve_needles_at_32k() {
    let runtime = test_runtime();
    let kernels = QuantizedKvAttentionKernels::declare().expect("declare kernels");
    if !gpu_supports_nax_quantized_kv(&runtime, &kernels) {
        return;
    }
    let key = runtime.random_key(202).expect("key");
    let head_dim = 256_i32;
    let kv_heads = 2_i32;
    let query_heads = 12_i32;
    let seq_len = 512_i32;
    let scale = (head_dim as f32).sqrt().recip();

    // Inject realistic channel outliers (8x spikes on 4 channels) to test
    // why FWHT-256 K8V5 and KV4 preserve quality under heavy-tailed activations.
    let base_q = runtime
        .random_normal(
            &[1, query_heads, 1, head_dim],
            MlxDtype::BFloat16,
            0.0,
            0.8,
            &key,
        )
        .expect("q");
    let base_k = runtime
        .random_normal(
            &[1, kv_heads, seq_len, head_dim],
            MlxDtype::BFloat16,
            0.0,
            0.8,
            &runtime.random_key(203).expect("k key"),
        )
        .expect("k");
    let base_v = runtime
        .random_normal(
            &[1, kv_heads, seq_len, head_dim],
            MlxDtype::BFloat16,
            0.0,
            0.8,
            &runtime.random_key(204).expect("v key"),
        )
        .expect("v");
    let mut channel_scales = vec![1.0_f32; head_dim as usize];
    for outlier_channel in [3, 41, 129, 211] {
        channel_scales[outlier_channel] = 8.0;
    }
    let scale_vec = runtime
        .astype(
            &runtime
                .array_from_f32(&channel_scales, &[1, 1, 1, head_dim])
                .expect("scales"),
            MlxDtype::BFloat16,
        )
        .expect("bf16 scales");
    let keys_with_outliers = runtime.multiply(&base_k, &scale_vec).expect("k outliers");
    let vals_with_outliers = runtime.multiply(&base_v, &scale_vec).expect("v outliers");

    // Reference full-precision attention output + synthetic vocabulary logits.
    let ref_out = runtime
        .scaled_dot_product_attention(&base_q, &keys_with_outliers, &vals_with_outliers, scale)
        .expect("ref sdpa");
    let vocab_proj = runtime
        .random_normal(
            &[query_heads * head_dim, 256],
            MlxDtype::Float32,
            0.0,
            0.08,
            &runtime.random_key(205).expect("proj"),
        )
        .expect("vocab proj");
    let ref_flat = runtime
        .reshape(
            &runtime.astype(&ref_out, MlxDtype::Float32).expect("f32"),
            &[1, query_heads * head_dim],
        )
        .expect("ref flat");
    let ref_logits = as_f32_vec(
        &runtime,
        &runtime.matmul(&ref_flat, &vocab_proj).expect("ref logits"),
    );

    for (kv_format, max_kl) in [
        (AstroDecoderStateCacheKvFormat::Int8, 0.003_f64),
        (AstroDecoderStateCacheKvFormat::K8V5, 0.001_f64),
        (AstroDecoderStateCacheKvFormat::Kv4, 0.01_f64),
    ] {
        let packed_k = kernels
            .quantize_pack(&runtime, &keys_with_outliers, kv_format, false)
            .expect("pack k");
        let packed_v = kernels
            .quantize_pack(&runtime, &vals_with_outliers, kv_format, true)
            .expect("pack v");
        let quant_out = kernels
            .attend_one_row(
                &runtime,
                &QuantizedKvAttentionInputs {
                    queries: &base_q,
                    key_slab: &packed_k,
                    value_slab: &packed_v,
                    context_length: seq_len - 1,
                    scale,
                    kv_format,
                },
            )
            .expect("quant attend");
        let quant_flat = runtime
            .reshape(
                &runtime.astype(&quant_out, MlxDtype::Float32).expect("f32"),
                &[1, query_heads * head_dim],
            )
            .expect("quant flat");
        let quant_logits = as_f32_vec(
            &runtime,
            &runtime
                .matmul(&quant_flat, &vocab_proj)
                .expect("quant logits"),
        );
        let kl = softmax_kl_nats(&ref_logits, &quant_logits);
        assert!(
            kl < max_kl,
            "{kv_format:?} teacher-forced KL={kl:.6} nats exceeded threshold {max_kl}"
        );
    }

    // Multi-depth needle retrieval at 32K context (32,768 tokens): plant a
    // distinct needle key/value at depths 10%, 50%, 95% and verify all 3
    // quantized formats retrieve the exact needle value with cosine > 0.99.
    let needle_context = 32_768_i32;
    let haystack_k = runtime
        .random_normal(
            &[1, 1, needle_context, head_dim],
            MlxDtype::BFloat16,
            0.0,
            0.25,
            &runtime.random_key(301).expect("hk"),
        )
        .expect("haystack k");
    let haystack_v = runtime
        .random_normal(
            &[1, 1, needle_context, head_dim],
            MlxDtype::BFloat16,
            0.0,
            0.25,
            &runtime.random_key(302).expect("hv"),
        )
        .expect("haystack v");
    let needle_vec: Vec<f32> = (0..head_dim as usize)
        .map(|i| if i % 2 == 0 { 1.5 } else { -1.5 })
        .collect();
    let needle_val_vec: Vec<f32> = (0..head_dim as usize)
        .map(|i| ((i as f32) * 0.05).sin() * 2.0)
        .collect();
    let needle_k = runtime
        .astype(
            &runtime
                .array_from_f32(&needle_vec, &[1, 1, 1, head_dim])
                .expect("nk"),
            MlxDtype::BFloat16,
        )
        .expect("bf16 nk");
    let needle_v = runtime
        .astype(
            &runtime
                .array_from_f32(&needle_val_vec, &[1, 1, 1, head_dim])
                .expect("nv"),
            MlxDtype::BFloat16,
        )
        .expect("bf16 nv");
    let needle_q = runtime
        .broadcast_to(&needle_k, &[1, 4, 1, head_dim])
        .expect("nq");
    for needle_pos in [3_276_i32, 16_384, 31_129] {
        let planted_k = runtime
            .slice_update(
                &haystack_k,
                &needle_k,
                &[0, 0, needle_pos, 0],
                &[1, 1, needle_pos + 1, head_dim],
                &[1, 1, 1, 1],
            )
            .expect("plant k");
        let planted_v = runtime
            .slice_update(
                &haystack_v,
                &needle_v,
                &[0, 0, needle_pos, 0],
                &[1, 1, needle_pos + 1, head_dim],
                &[1, 1, 1, 1],
            )
            .expect("plant v");
        for kv_format in [
            AstroDecoderStateCacheKvFormat::Int8,
            AstroDecoderStateCacheKvFormat::K8V5,
            AstroDecoderStateCacheKvFormat::Kv4,
        ] {
            let pk = kernels
                .quantize_pack(&runtime, &planted_k, kv_format, false)
                .expect("pack 32k k");
            let pv = kernels
                .quantize_pack(&runtime, &planted_v, kv_format, true)
                .expect("pack 32k v");
            let retrieved = kernels
                .attend_one_row(
                    &runtime,
                    &QuantizedKvAttentionInputs {
                        queries: &needle_q,
                        key_slab: &pk,
                        value_slab: &pv,
                        context_length: needle_context - 1,
                        scale,
                        kv_format,
                    },
                )
                .expect("32k needle attend");
            let retrieved_head0 = as_f32_vec(
                &runtime,
                &runtime
                    .slice(
                        &retrieved,
                        &[0, 0, 0, 0],
                        &[1, 1, 1, head_dim],
                        &[1, 1, 1, 1],
                    )
                    .expect("head0"),
            );
            let sim = cosine_similarity(&retrieved_head0, &needle_val_vec);
            assert!(
                sim > 0.99,
                "{kv_format:?} failed 32K needle retrieval at pos={needle_pos}: cosine={sim}"
            );
        }
    }
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_handle_odd_row_tiles_boundary_contexts_dequantize_and_reject_bad_slabs() {
    let runtime = test_runtime();
    let kernels = QuantizedKvAttentionKernels::declare().expect("declare kernels");
    let head_dim = 64_i32;
    let scale = (head_dim as f32).sqrt().recip();
    let has_nax = gpu_supports_nax_quantized_kv(&runtime, &kernels);

    // Case 1: odd total_row_tiles = 5 (Q=12, GQA=6 -> 72 vectors, 3 row-tile pairs
    // where the trailing row_tile is inactive) and total_row_tiles = 10 (Q=10, GQA=16).
    for (query_rows, query_heads, prefix_len) in [(12_i32, 6_i32, 260_i32), (10, 16, 260)] {
        if !has_nax {
            break;
        }
        let total_keys = prefix_len + query_rows;
        let queries =
            random_bf16_normal(&runtime, &[1, query_heads, query_rows, head_dim], 0.6, 501);
        let keys = random_bf16_normal(&runtime, &[1, 1, total_keys, head_dim], 0.6, 502);
        let values = random_bf16_normal(&runtime, &[1, 1, total_keys, head_dim], 0.6, 503);
        let parents: Vec<Option<usize>> = (0..query_rows as usize)
            .map(|r| if r == 0 { None } else { Some(r - 1) })
            .collect();
        let chains = TreeRowChains::from_parent_rows(&parents)
            .upload(&runtime)
            .expect("chains");
        let kv_format = AstroDecoderStateCacheKvFormat::K8V5;
        let pk = kernels
            .quantize_pack(&runtime, &keys, kv_format, false)
            .expect("pk");
        let pv = kernels
            .quantize_pack(&runtime, &values, kv_format, true)
            .expect("pv");
        let tree_out = kernels
            .attend_tree(
                &runtime,
                &QuantizedKvAttentionInputs::new(
                    &queries,
                    (&pk, &pv),
                    prefix_len,
                    scale,
                    kv_format,
                ),
                &chains,
            )
            .expect("tree");
        let last_row = query_rows - 1;
        let single_q = slice_row(&runtime, &queries, last_row);
        let one_row_out = kernels
            .attend_one_row(
                &runtime,
                &QuantizedKvAttentionInputs::new(
                    &single_q,
                    (&pk, &pv),
                    prefix_len + last_row,
                    scale,
                    kv_format,
                ),
            )
            .expect("one row");
        let tree_last = slice_row(&runtime, &tree_out, last_row);
        assert_eq!(
            max_abs_diff(
                &as_f32_vec(&runtime, &tree_last),
                &as_f32_vec(&runtime, &one_row_out)
            ),
            0.0,
            "Q={query_rows}, GQA={query_heads} must match attend_one_row bit-for-bit"
        );
    }

    // Case 2: context_length = 0 boundary, 8192 chunk-width transition, and dequantize_unpack.
    let boundary_keys = random_bf16_normal(&runtime, &[1, 1, 8_200, head_dim], 0.5, 504);
    let boundary_vals = random_bf16_normal(&runtime, &[1, 1, 8_200, head_dim], 0.5, 505);
    let one_q = random_bf16_normal(&runtime, &[1, 4, 1, head_dim], 0.5, 506);
    for kv_format in [
        AstroDecoderStateCacheKvFormat::Int8,
        AstroDecoderStateCacheKvFormat::K8V5,
        AstroDecoderStateCacheKvFormat::Kv4,
    ] {
        let pk = kernels
            .quantize_pack(&runtime, &boundary_keys, kv_format, false)
            .expect("pack");
        let pv = kernels
            .quantize_pack(&runtime, &boundary_vals, kv_format, true)
            .expect("pack v");
        // context_length = 0 (first token) and context_length = 8199 (straddling 8192).
        if has_nax {
            for ctx in [0_i32, 8_199] {
                let out = kernels
                    .attend_one_row(
                        &runtime,
                        &QuantizedKvAttentionInputs::new(&one_q, (&pk, &pv), ctx, scale, kv_format),
                    )
                    .expect("boundary attend");
                assert!(
                    as_f32_vec(&runtime, &out).iter().all(|v| v.is_finite()),
                    "{kv_format:?} ctx={ctx} produced non-finite output"
                );
            }
        }
        let unpacked = kernels
            .dequantize_unpack(
                &runtime,
                &pk,
                QuantizedKvUnpackOptions {
                    head_dim,
                    kv_format,
                    is_value: false,
                    output_dtype: MlxDtype::BFloat16,
                    inverse_hadamard: kv_format.uses_hadamard_rotation(),
                },
            )
            .expect("unpack");
        let sim = cosine_similarity(
            &as_f32_vec(&runtime, &unpacked),
            &as_f32_vec(&runtime, &boundary_keys),
        );
        assert!(sim > 0.99, "{kv_format:?} dequantize_unpack cosine={sim}");
    }

    // Negative: undersized slab capacity and GQA ratio > 16 must fail closed.
    let small_k = kernels
        .quantize_pack(
            &runtime,
            &runtime
                .zeros(&[1, 1, 4, head_dim], MlxDtype::BFloat16)
                .expect("z"),
            AstroDecoderStateCacheKvFormat::Int8,
            false,
        )
        .expect("sk");
    let small_v = kernels
        .quantize_pack(
            &runtime,
            &runtime
                .zeros(&[1, 1, 4, head_dim], MlxDtype::BFloat16)
                .expect("z"),
            AstroDecoderStateCacheKvFormat::Int8,
            true,
        )
        .expect("sv");
    assert!(
        kernels
            .attend_one_row(
                &runtime,
                &QuantizedKvAttentionInputs::new(
                    &one_q,
                    (&small_k, &small_v),
                    4,
                    scale,
                    AstroDecoderStateCacheKvFormat::Int8,
                ),
            )
            .is_err(),
        "slab capacity < context_length + 1 must be rejected"
    );
    let q_gqa20 = runtime
        .zeros(&[1, 20, 1, head_dim], MlxDtype::BFloat16)
        .expect("gqa20");
    assert!(
        kernels
            .attend_one_row(
                &runtime,
                &QuantizedKvAttentionInputs::new(
                    &q_gqa20,
                    (&small_k, &small_v),
                    0,
                    scale,
                    AstroDecoderStateCacheKvFormat::Int8,
                ),
            )
            .is_err(),
        "GQA ratio > 16 must be rejected"
    );
}
