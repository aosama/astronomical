//! Unit and GPU exactness tests for `CausalPrefillSdpaD256Kernel`.

use mlx_bridge::MlxDtype;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::causal_prefill_sdpa_d256::{
    CAUSAL_PREFILL_SDPA_D256_HEAD_DIM, CAUSAL_PREFILL_SDPA_D256_MIN_ACTIVE_KEYS,
    CAUSAL_PREFILL_SDPA_D256_MIN_QUERY_TOKENS, CausalPrefillSdpaD256Inputs,
    CausalPrefillSdpaD256Kernel, causal_prefill_sdpa_d256_accepts,
    prove_causal_prefill_sdpa_d256_kernel,
};

fn test_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(512 * 1024 * 1024, 512 * 1024 * 1024)
            .expect("test memory limits are valid"),
    )
    .expect("MLX runtime initializes")
}

#[test]
#[file_serial]
fn should_accept_and_refuse_causal_prefill_sdpa_d256_preconditions_at_boundaries() {
    let runtime = test_runtime();
    let scale = (CAUSAL_PREFILL_SDPA_D256_HEAD_DIM as f32).sqrt().recip();

    let make_tensor = |shape: &[i32], dtype: MlxDtype| {
        runtime
            .zeros(shape, dtype)
            .expect("zeros allocates test tensor")
    };

    // Boundary positive: exact minimum query tokens (64) and active keys (1024) inside larger slab.
    let q_min = make_tensor(
        &[
            1,
            24,
            CAUSAL_PREFILL_SDPA_D256_MIN_QUERY_TOKENS,
            CAUSAL_PREFILL_SDPA_D256_HEAD_DIM,
        ],
        MlxDtype::BFloat16,
    );
    let kv_slab = make_tensor(
        &[
            1,
            4,
            CAUSAL_PREFILL_SDPA_D256_MIN_ACTIVE_KEYS + 256,
            CAUSAL_PREFILL_SDPA_D256_HEAD_DIM,
        ],
        MlxDtype::BFloat16,
    );
    assert!(causal_prefill_sdpa_d256_accepts(
        &CausalPrefillSdpaD256Inputs {
            queries: &q_min,
            key_slab: &kv_slab,
            value_slab: &kv_slab,
            active_keys: CAUSAL_PREFILL_SDPA_D256_MIN_ACTIVE_KEYS,
            scale,
        }
    ));

    // Boundary negative: query_len = 63 refused.
    let q_short = make_tensor(
        &[
            1,
            24,
            CAUSAL_PREFILL_SDPA_D256_MIN_QUERY_TOKENS - 1,
            CAUSAL_PREFILL_SDPA_D256_HEAD_DIM,
        ],
        MlxDtype::BFloat16,
    );
    assert!(!causal_prefill_sdpa_d256_accepts(
        &CausalPrefillSdpaD256Inputs {
            queries: &q_short,
            key_slab: &kv_slab,
            value_slab: &kv_slab,
            active_keys: CAUSAL_PREFILL_SDPA_D256_MIN_ACTIVE_KEYS,
            scale,
        }
    ));

    // Boundary negative: active_keys = 1023 refused.
    assert!(!causal_prefill_sdpa_d256_accepts(
        &CausalPrefillSdpaD256Inputs {
            queries: &q_min,
            key_slab: &kv_slab,
            value_slab: &kv_slab,
            active_keys: CAUSAL_PREFILL_SDPA_D256_MIN_ACTIVE_KEYS - 1,
            scale,
        }
    ));

    // Negative: active_keys > kv_capacity refused.
    assert!(!causal_prefill_sdpa_d256_accepts(
        &CausalPrefillSdpaD256Inputs {
            queries: &q_min,
            key_slab: &kv_slab,
            value_slab: &kv_slab,
            active_keys: CAUSAL_PREFILL_SDPA_D256_MIN_ACTIVE_KEYS + 257,
            scale,
        }
    ));

    // Negative: wrong head_dim (128), Float32 dtype, batch != 1, non-divisible GQA, non-finite scale.
    let q_d128 = make_tensor(&[1, 24, 64, 128], MlxDtype::BFloat16);
    let kv_d128 = make_tensor(&[1, 4, 1024, 128], MlxDtype::BFloat16);
    assert!(!causal_prefill_sdpa_d256_accepts(
        &CausalPrefillSdpaD256Inputs {
            queries: &q_d128,
            key_slab: &kv_d128,
            value_slab: &kv_d128,
            active_keys: 1024,
            scale,
        }
    ));

    let q_f32 = make_tensor(&[1, 24, 64, 256], MlxDtype::Float32);
    let kv_f32 = make_tensor(&[1, 4, 1024, 256], MlxDtype::Float32);
    assert!(!causal_prefill_sdpa_d256_accepts(
        &CausalPrefillSdpaD256Inputs {
            queries: &q_f32,
            key_slab: &kv_f32,
            value_slab: &kv_f32,
            active_keys: 1024,
            scale,
        }
    ));

    let q_b2 = make_tensor(&[2, 24, 64, 256], MlxDtype::BFloat16);
    assert!(!causal_prefill_sdpa_d256_accepts(
        &CausalPrefillSdpaD256Inputs {
            queries: &q_b2,
            key_slab: &kv_slab,
            value_slab: &kv_slab,
            active_keys: 1024,
            scale,
        }
    ));

    let q_non_div = make_tensor(&[1, 10, 64, 256], MlxDtype::BFloat16);
    assert!(!causal_prefill_sdpa_d256_accepts(
        &CausalPrefillSdpaD256Inputs {
            queries: &q_non_div,
            key_slab: &kv_slab,
            value_slab: &kv_slab,
            active_keys: 1024,
            scale,
        }
    ));

    assert!(!causal_prefill_sdpa_d256_accepts(
        &CausalPrefillSdpaD256Inputs {
            queries: &q_min,
            key_slab: &kv_slab,
            value_slab: &kv_slab,
            active_keys: 1024,
            scale: 0.0,
        }
    ));
}

#[test]
#[file_serial]
fn should_match_fp32_and_mlx_reference_on_uneven_strided_slabs_and_outliers() {
    let runtime = test_runtime();
    let mut kernel = CausalPrefillSdpaD256Kernel::declare().expect("kernel declares");
    let supported =
        prove_causal_prefill_sdpa_d256_kernel(&runtime, &kernel).expect("probe executes cleanly");
    if !supported {
        // Pre-M5 Mac: Metal 4 NAX tensor ops are unavailable and probe failed closed cleanly.
        assert!(!kernel.is_enabled());
        return;
    }
    kernel.set_enabled(true);
    let scale = (CAUSAL_PREFILL_SDPA_D256_HEAD_DIM as f32).sqrt().recip();

    // Positive + edge cases: uneven tail Q=37 / K=1037 inside strided slab (capacity=1280),
    // odd GQA=1 (`GQA_IN_TG=0`), even GQA=6 (`GQA_IN_TG=1`), FP16, and std=2.0 outliers.
    for (seed, dtype, query_heads, kv_heads, query_len, active_keys, kv_capacity, std_dev) in [
        (
            801_u64,
            MlxDtype::BFloat16,
            24,
            4,
            37,
            1_037,
            1_280,
            0.5_f32,
        ),
        (
            811_u64,
            MlxDtype::BFloat16,
            24,
            4,
            37,
            1_037,
            1_280,
            2.0_f32,
        ),
        (821_u64, MlxDtype::BFloat16, 4, 4, 37, 1_037, 1_280, 0.5_f32),
        (831_u64, MlxDtype::Float16, 16, 2, 73, 1_089, 1_280, 0.5_f32),
        (
            841_u64,
            MlxDtype::BFloat16,
            16,
            2,
            64,
            1_024,
            1_024,
            0.5_f32,
        ),
    ] {
        let queries = runtime
            .random_normal(
                &[1, query_heads, query_len, CAUSAL_PREFILL_SDPA_D256_HEAD_DIM],
                dtype,
                0.0,
                std_dev,
                &runtime.random_key(seed).unwrap(),
            )
            .unwrap();
        let key_slab = runtime
            .random_normal(
                &[1, kv_heads, kv_capacity, CAUSAL_PREFILL_SDPA_D256_HEAD_DIM],
                dtype,
                0.0,
                std_dev,
                &runtime.random_key(seed + 1).unwrap(),
            )
            .unwrap();
        let value_slab = runtime
            .random_normal(
                &[1, kv_heads, kv_capacity, CAUSAL_PREFILL_SDPA_D256_HEAD_DIM],
                dtype,
                0.0,
                std_dev,
                &runtime.random_key(seed + 2).unwrap(),
            )
            .unwrap();
        let active_k = runtime
            .slice(
                &key_slab,
                &[0, 0, 0, 0],
                &[1, kv_heads, active_keys, CAUSAL_PREFILL_SDPA_D256_HEAD_DIM],
                &[1, 1, 1, 1],
            )
            .unwrap();
        let active_v = runtime
            .slice(
                &value_slab,
                &[0, 0, 0, 0],
                &[1, kv_heads, active_keys, CAUSAL_PREFILL_SDPA_D256_HEAD_DIM],
                &[1, 1, 1, 1],
            )
            .unwrap();
        let cand_out = kernel
            .run_unchecked_threshold(
                &runtime,
                &CausalPrefillSdpaD256Inputs {
                    queries: &queries,
                    key_slab: &key_slab,
                    value_slab: &value_slab,
                    active_keys,
                    scale,
                },
            )
            .unwrap();
        let mlx_out = runtime
            .causal_scaled_dot_product_attention(&queries, &active_k, &active_v, scale)
            .unwrap();
        let q_f32 = runtime.astype(&queries, MlxDtype::Float32).unwrap();
        let k_f32 = runtime.astype(&active_k, MlxDtype::Float32).unwrap();
        let v_f32 = runtime.astype(&active_v, MlxDtype::Float32).unwrap();
        let fp32_ref = runtime
            .causal_scaled_dot_product_attention(&q_f32, &k_f32, &v_f32, scale)
            .unwrap();
        let cand_f32 = runtime.astype(&cand_out, MlxDtype::Float32).unwrap();
        let mlx_f32 = runtime.astype(&mlx_out, MlxDtype::Float32).unwrap();
        runtime
            .evaluate_arrays(&[&cand_f32, &mlx_f32, &fp32_ref])
            .unwrap();
        let cand_vals = cand_f32.to_vec_f32().unwrap();
        let mlx_vals = mlx_f32.to_vec_f32().unwrap();
        let fp32_vals = fp32_ref.to_vec_f32().unwrap();
        let max_cand_vs_f32 = cand_vals
            .iter()
            .zip(fp32_vals.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let max_mlx_vs_f32 = mlx_vals
            .iter()
            .zip(fp32_vals.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_cand_vs_f32 <= max_mlx_vs_f32 * 1.5 + 1.0e-3,
            "seed={seed} dtype={dtype:?}: cand_vs_f32={max_cand_vs_f32:.6e} exceeded mlx_vs_f32={max_mlx_vs_f32:.6e}"
        );
    }
}

#[test]
#[ignore = "GPU exactness contract across BF16/FP16, GQA=1/6/8, strided slabs, and 2K-4K shapes"]
#[file_serial]
fn should_satisfy_causal_prefill_sdpa_d256_nax_gpu_contract() {
    let runtime = test_runtime();
    let mut kernel = CausalPrefillSdpaD256Kernel::declare().expect("kernel declares");
    let supported =
        prove_causal_prefill_sdpa_d256_kernel(&runtime, &kernel).expect("probe executes cleanly");
    if !supported {
        return;
    }
    kernel.set_enabled(true);
    let scale = (CAUSAL_PREFILL_SDPA_D256_HEAD_DIM as f32).sqrt().recip();

    for (seed, dtype, query_heads, kv_heads, query_len, active_keys, kv_capacity) in [
        (901_u64, MlxDtype::BFloat16, 24, 4, 2_048, 4_096, 4_352),
        (911_u64, MlxDtype::BFloat16, 16, 2, 1_024, 2_048, 2_304),
        (921_u64, MlxDtype::Float16, 24, 4, 256, 2_048, 2_304),
        (931_u64, MlxDtype::Float16, 4, 4, 128, 1_024, 1_280),
    ] {
        let queries = runtime
            .random_normal(
                &[1, query_heads, query_len, CAUSAL_PREFILL_SDPA_D256_HEAD_DIM],
                dtype,
                0.0,
                0.5,
                &runtime.random_key(seed).unwrap(),
            )
            .unwrap();
        let key_slab = runtime
            .random_normal(
                &[1, kv_heads, kv_capacity, CAUSAL_PREFILL_SDPA_D256_HEAD_DIM],
                dtype,
                0.0,
                0.5,
                &runtime.random_key(seed + 1).unwrap(),
            )
            .unwrap();
        let value_slab = runtime
            .random_normal(
                &[1, kv_heads, kv_capacity, CAUSAL_PREFILL_SDPA_D256_HEAD_DIM],
                dtype,
                0.0,
                0.5,
                &runtime.random_key(seed + 2).unwrap(),
            )
            .unwrap();
        let active_k = runtime
            .slice(
                &key_slab,
                &[0, 0, 0, 0],
                &[1, kv_heads, active_keys, CAUSAL_PREFILL_SDPA_D256_HEAD_DIM],
                &[1, 1, 1, 1],
            )
            .unwrap();
        let active_v = runtime
            .slice(
                &value_slab,
                &[0, 0, 0, 0],
                &[1, kv_heads, active_keys, CAUSAL_PREFILL_SDPA_D256_HEAD_DIM],
                &[1, 1, 1, 1],
            )
            .unwrap();
        let cand_out = kernel
            .run(
                &runtime,
                &CausalPrefillSdpaD256Inputs {
                    queries: &queries,
                    key_slab: &key_slab,
                    value_slab: &value_slab,
                    active_keys,
                    scale,
                },
            )
            .unwrap();
        let mlx_out = runtime
            .causal_scaled_dot_product_attention(&queries, &active_k, &active_v, scale)
            .unwrap();
        let cand_f32 = runtime.astype(&cand_out, MlxDtype::Float32).unwrap();
        let mlx_f32 = runtime.astype(&mlx_out, MlxDtype::Float32).unwrap();
        runtime.evaluate_arrays(&[&cand_f32, &mlx_f32]).unwrap();
        let cand_vals = cand_f32.to_vec_f32().unwrap();
        let mlx_vals = mlx_f32.to_vec_f32().unwrap();
        let max_diff = cand_vals
            .iter()
            .zip(mlx_vals.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff <= 1.0e-2,
            "seed={seed} dtype={dtype:?}: max_diff={max_diff:.6e} exceeded 1e-2"
        );
    }
}
