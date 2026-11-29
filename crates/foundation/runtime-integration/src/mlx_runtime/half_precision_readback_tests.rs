use mlx_bridge::{MlxArray, MlxBindingsContext, MlxDtype};

use super::{copy_bfloat16_bits, copy_float16_bits};

/// Zero, negative zero, one, infinity, a NaN payload, a subnormal, and two
/// high patterns. The contract is the bits, so every pattern is stored as
/// given for both float16 and bfloat16.
const STORED_BITS: [u16; 8] = [
    0x0000, 0x8000, 0x3c00, 0x7c00, 0x7e00, 0x0001, 0xfbff, 0x7fff,
];

fn cpu_context() -> MlxBindingsContext {
    MlxBindingsContext::on_cpu().expect("the CPU stream exists")
}

fn float16_bits(context: &MlxBindingsContext, bits: &[u16], shape: &[i32]) -> Vec<u16> {
    let array = MlxArray::from_f16_bits(bits, shape).expect("the float16 array builds");
    copy_float16_bits(context, &array).expect("the float16 bits copy")
}

fn bfloat16_bits(context: &MlxBindingsContext, bits: &[u16], shape: &[i32]) -> Vec<u16> {
    let array = MlxArray::from_bf16_bits(bits, shape).expect("the bfloat16 array builds");
    copy_bfloat16_bits(context, &array).expect("the bfloat16 bits copy")
}

#[test]
fn should_read_contiguous_half_precision_bits_unchanged() {
    let context = cpu_context();
    let shape = [STORED_BITS.len() as i32];

    assert_eq!(float16_bits(&context, &STORED_BITS, &shape), STORED_BITS);
    assert_eq!(bfloat16_bits(&context, &STORED_BITS, &shape), STORED_BITS);
}

/// A non-contiguous read. On aarch64 `to_vec_f16_bits` materializes through
/// MLX's CPU stream, and a float16 transpose there aborts the process on
/// Apple silicon (SIGTRAP in the unit lane). The uint16 view this test
/// exists for is the non-aarch64 path.
#[test]
#[cfg(not(target_arch = "aarch64"))]
fn should_read_a_transposed_matrix_in_logical_order() {
    let context = cpu_context();
    let stored = [0x3c00_u16, 0x4000, 0x4200, 0x4400];
    let float16_matrix = MlxArray::from_f16_bits(&stored, &[2, 2]).expect("the matrix builds");
    let transposed = context
        .transpose(&float16_matrix)
        .expect("the transpose builds");
    assert!(
        !transposed
            .is_row_contiguous()
            .expect("contiguity is reported"),
        "the transpose should be a strided view"
    );

    let logical_order = [stored[0], stored[2], stored[1], stored[3]];
    assert_eq!(
        copy_float16_bits(&context, &transposed).expect("the transposed bits copy"),
        logical_order
    );

    let bfloat16_matrix = MlxArray::from_bf16_bits(&stored, &[2, 2]).expect("the matrix builds");
    let transposed_bfloat16 = context
        .transpose(&bfloat16_matrix)
        .expect("the transpose builds");
    assert_eq!(
        copy_bfloat16_bits(&context, &transposed_bfloat16).expect("the transposed bits copy"),
        logical_order
    );
}

#[test]
fn should_read_an_empty_float16_array_as_no_bits() {
    let context = cpu_context();
    assert_eq!(float16_bits(&context, &[], &[0]), Vec::<u16>::new());
}

#[test]
fn should_refuse_a_float32_array_as_float16_bits() {
    let context = cpu_context();
    let float32_array = MlxArray::from_f32(&[1.0], &[1]).expect("the float32 array builds");
    let read_failure =
        copy_float16_bits(&context, &float32_array).expect_err("float32 is not float16");
    assert_eq!(float32_array.dtype(), MlxDtype::Float32);
    assert!(
        read_failure.to_string().contains("Float32"),
        "the refusal should name the array dtype, got {read_failure}"
    );
}
