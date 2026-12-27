//! Unit tests for raw-byte MLX array construction (`array_from_raw_bytes`).

use mlx_bridge::MlxDtype;

use super::array_storage::{
    allocate_detached_uint8_slabs, array_from_raw_bytes, evaluated_array_storage_mut,
};
use crate::{MlxMemoryLimits, MlxRuntime};

fn initialized_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(512 * 1024 * 1024, 512 * 1024 * 1024)
            .expect("valid test memory limits"),
    )
    .expect("MLX runtime should initialize")
}

#[test]
#[ignore = "runs on the GPU after MLX runtime start"]
fn should_construct_typed_mlx_arrays_from_exact_little_endian_raw_bytes() {
    let _runtime = initialized_runtime();
    let float_values = [1.5_f32, -2.25_f32, 0.0_f32, 42.0_f32];
    let mut float_bytes = Vec::with_capacity(float_values.len() * 4);
    for float_value in float_values {
        float_bytes.extend_from_slice(&float_value.to_le_bytes());
    }
    let float_array =
        array_from_raw_bytes(&float_bytes, &[2, 2], MlxDtype::Float32).expect("f32 array");
    assert_eq!(float_array.shape(), vec![2, 2]);
    assert_eq!(float_array.dtype(), MlxDtype::Float32);
    assert_eq!(
        float_array.to_vec_f32().expect("readback"),
        float_values.to_vec()
    );

    let bf16_bits: [u16; 3] = [0x3f80, 0xc000, 0x4040]; // 1.0, -2.0, 3.0 in bfloat16
    let mut bf16_bytes = Vec::with_capacity(bf16_bits.len() * 2);
    for bits in bf16_bits {
        bf16_bytes.extend_from_slice(&bits.to_le_bytes());
    }
    let bf16_array =
        array_from_raw_bytes(&bf16_bytes, &[1, 3], MlxDtype::BFloat16).expect("bf16 array");
    assert_eq!(bf16_array.shape(), vec![1, 3]);
    assert_eq!(bf16_array.dtype(), MlxDtype::BFloat16);
    assert_eq!(
        bf16_array.to_vec_bf16_bits().expect("bf16 bits"),
        bf16_bits.to_vec()
    );
}

#[test]
#[ignore = "runs on the GPU after MLX runtime start"]
fn should_construct_zero_element_array_from_empty_byte_slice() {
    let _runtime = initialized_runtime();
    let empty_array = array_from_raw_bytes(&[], &[0, 4], MlxDtype::UInt32).expect("empty u32");
    assert_eq!(empty_array.shape(), vec![0, 4]);
    assert_eq!(empty_array.dtype(), MlxDtype::UInt32);
    assert_eq!(empty_array.byte_count(), 0);
}

#[test]
fn should_reject_mismatched_byte_length_and_invalid_shape_dimensions() {
    let mismatch_error = array_from_raw_bytes(&[1, 2, 3], &[1], MlxDtype::UInt32)
        .expect_err("3 bytes cannot fill one u32");
    assert!(mismatch_error.to_string().contains("expected 4 bytes"));

    let negative_dim_error =
        array_from_raw_bytes(&[], &[-1, 4], MlxDtype::UInt8).expect_err("negative dim");
    assert!(negative_dim_error.to_string().contains("nonnegative"));

    let overflow_error =
        array_from_raw_bytes(&[], &[i32::MAX, i32::MAX, i32::MAX], MlxDtype::UInt64)
            .expect_err("shape product overflow");
    assert!(overflow_error.to_string().contains("overflow"));
}

#[test]
#[ignore = "runs on the GPU after MLX runtime start"]
fn should_allocate_detached_uint8_slabs_whose_evaluated_views_alias_in_place_writes() {
    let runtime = initialized_runtime();
    let mut slabs = allocate_detached_uint8_slabs(&runtime, 2, 64).expect("two 64-byte slabs");
    assert_eq!(slabs.len(), 2);
    assert_eq!(slabs[0].byte_count(), 64);

    let first_values: [f32; 4] = [1.25, -2.5, 3.75, -4.0];
    let slab_bytes = evaluated_array_storage_mut(&mut slabs[0]).expect("mutable slab storage");
    for (index, value) in first_values.iter().enumerate() {
        slab_bytes[16 + index * 4..16 + (index + 1) * 4].copy_from_slice(&value.to_le_bytes());
    }

    let byte_slice = runtime
        .slice(&slabs[0], &[16], &[32], &[1])
        .expect("byte slice");
    let typed_view = runtime
        .view(&byte_slice, MlxDtype::Float32)
        .expect("f32 view");
    let shaped_view = runtime.reshape(&typed_view, &[2, 2]).expect("2x2 view");
    runtime
        .evaluate_arrays(&[&shaped_view])
        .expect("evaluate view");
    assert_eq!(
        shaped_view.to_vec_f32().expect("first readback"),
        first_values.to_vec()
    );

    // Overwrite the slab in place and verify the already-evaluated view reads
    // the updated bytes directly without rebuilding or copying.
    let updated_values: [f32; 4] = [9.5, -8.25, 7.0, 6.125];
    let slab_bytes = evaluated_array_storage_mut(&mut slabs[0]).expect("mutable slab storage");
    for (index, value) in updated_values.iter().enumerate() {
        slab_bytes[16 + index * 4..16 + (index + 1) * 4].copy_from_slice(&value.to_le_bytes());
    }
    assert_eq!(
        shaped_view.to_vec_f32().expect("aliased readback"),
        updated_values.to_vec()
    );

    let zero_error = allocate_detached_uint8_slabs(&runtime, 1, 0)
        .expect_err("zero-byte slab allocation must fail");
    assert!(zero_error.to_string().contains("positive"));
    assert!(
        allocate_detached_uint8_slabs(&runtime, 0, 64)
            .expect("zero slots")
            .is_empty()
    );
}
