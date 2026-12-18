//! CPU-safe input validation tests for [`QuantizedKvAttentionKernels`].
//!
//! These run on every platform (including Linux CPU-only MLX CI) because they
//! reject invalid shapes, formats, capacities, and GQA ratios before launching
//! any custom Metal kernel.

use memory_policy::kv_cache_format::AstroDecoderStateCacheKvFormat;
use mlx_bridge::MlxDtype;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::{QuantizedKvAttentionInputs, QuantizedKvAttentionKernels};

fn validation_runtime() -> MlxRuntime {
    let limits = MlxMemoryLimits::new(1 << 30, 1 << 28).expect("valid test limits");
    MlxRuntime::initialize(limits).expect("MLX runtime initializes")
}

#[test]
#[file_serial]
fn should_reject_invalid_fwht_head_dim_and_unquantized_pack_without_metal() {
    let runtime = validation_runtime();
    let kernels = QuantizedKvAttentionKernels::declare().expect("declare kernels");
    let bad_dim = runtime
        .zeros(&[1, 2, 4, 192], MlxDtype::BFloat16)
        .expect("bad dim");
    let bad_dim_err = kernels
        .hadamard_rotate_heads(&runtime, &bad_dim)
        .expect_err("non-power-of-two head_dim must fail before kernel launch");
    assert!(!bad_dim_err.to_string().contains("No Metal"));
    let valid_input = runtime
        .zeros(&[1, 2, 4, 256], MlxDtype::BFloat16)
        .expect("valid");
    let unquantized_err = kernels
        .quantize_pack(
            &runtime,
            &valid_input,
            AstroDecoderStateCacheKvFormat::Unquantized,
            false,
        )
        .expect_err("unquantized format must be rejected before kernel launch");
    assert!(!unquantized_err.to_string().contains("No Metal"));
}

#[test]
#[file_serial]
fn should_reject_undersized_slabs_and_excessive_gqa_ratio_without_metal() {
    let runtime = validation_runtime();
    let kernels = QuantizedKvAttentionKernels::declare().expect("declare kernels");
    let head_dim = 64_i32;
    let scale = (head_dim as f32).sqrt().recip();
    let kv_format = AstroDecoderStateCacheKvFormat::Int8;
    let key_bytes = kv_format
        .packed_key_bytes_per_head(head_dim as usize, 2)
        .expect("key bytes") as i32;
    let value_bytes = kv_format
        .packed_value_bytes_per_head(head_dim as usize, 2)
        .expect("value bytes") as i32;
    let small_k = runtime
        .zeros(&[1, 1, 4, key_bytes], MlxDtype::UInt8)
        .expect("small k");
    let small_v = runtime
        .zeros(&[1, 1, 4, value_bytes], MlxDtype::UInt8)
        .expect("small v");
    let one_q = runtime
        .zeros(&[1, 4, 1, head_dim], MlxDtype::BFloat16)
        .expect("one q");
    let capacity_err = kernels
        .attend_one_row(
            &runtime,
            &QuantizedKvAttentionInputs::new(&one_q, (&small_k, &small_v), 4, scale, kv_format),
        )
        .expect_err("slab capacity < context_length + 1 must be rejected");
    assert!(!capacity_err.to_string().contains("No Metal"));

    let q_gqa20 = runtime
        .zeros(&[1, 20, 1, head_dim], MlxDtype::BFloat16)
        .expect("gqa20");
    let gqa_err = kernels
        .attend_one_row(
            &runtime,
            &QuantizedKvAttentionInputs::new(&q_gqa20, (&small_k, &small_v), 0, scale, kv_format),
        )
        .expect_err("GQA ratio > 16 must be rejected");
    assert!(!gqa_err.to_string().contains("No Metal"));
}
