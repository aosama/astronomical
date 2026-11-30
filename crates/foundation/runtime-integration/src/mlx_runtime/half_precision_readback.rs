//! Host readback of float16 and bfloat16 bit patterns.
//!
//! MLX-C declares `mlx_array_data_float16` and `mlx_array_data_bfloat16` only
//! when `mlx/c/half.h` defines `HAS_FLOAT16` and `HAS_BFLOAT16`. Those macros
//! are 64-bit ARM (`__aarch64__`, plus the corresponding ARM feature macros).
//! `mlx-bridge` mirrors the headers with `#[cfg(target_arch = "aarch64")]` on
//! `to_vec_f16_bits` and `to_vec_bf16_bits`, so a non-ARM build has no typed
//! reader (issue #2424).
//!
//! Elsewhere the same bits are read by viewing the array as uint16. MLX's
//! `view` reinterprets storage and does not convert values; when the element
//! sizes match it keeps the strides, and `to_vec_u16` then copies logical
//! row-major order, including a strided view. The 64-bit ARM path calls the
//! typed readers directly, so an Apple silicon read is the call it was.

use mlx_bridge::{MlxArray, MlxBindingsContext, MlxCError, MlxDtype};

/// Copies a float16 array's raw IEEE binary16 bits, in row-major order.
///
/// # Errors
/// Returns the captured MLX-C description when the array is not float16 or
/// the copy fails.
#[inline]
pub fn copy_float16_bits(
    context: &MlxBindingsContext,
    array: &MlxArray,
) -> Result<Vec<u16>, MlxCError> {
    copy_half_precision_bits(context, array, MlxDtype::Float16)
}

/// Copies a bfloat16 array's raw bits, in row-major order.
///
/// # Errors
/// Returns the captured MLX-C description when the array is not bfloat16 or
/// the copy fails.
#[inline]
pub fn copy_bfloat16_bits(
    context: &MlxBindingsContext,
    array: &MlxArray,
) -> Result<Vec<u16>, MlxCError> {
    copy_half_precision_bits(context, array, MlxDtype::BFloat16)
}

#[cfg(target_arch = "aarch64")]
fn copy_half_precision_bits(
    _context: &MlxBindingsContext,
    array: &MlxArray,
    half_dtype: MlxDtype,
) -> Result<Vec<u16>, MlxCError> {
    match half_dtype {
        MlxDtype::Float16 => array.to_vec_f16_bits(),
        MlxDtype::BFloat16 => array.to_vec_bf16_bits(),
        other_dtype => Err(unexpected_half_dtype(other_dtype)),
    }
}

/// MLX-C's typed half-precision readers are absent here. A uint16 view is a
/// reinterpret of the same two-byte elements, not a numeric conversion.
#[cfg(not(target_arch = "aarch64"))]
fn copy_half_precision_bits(
    context: &MlxBindingsContext,
    array: &MlxArray,
    half_dtype: MlxDtype,
) -> Result<Vec<u16>, MlxCError> {
    if array.dtype() != half_dtype {
        return Err(dtype_mismatch(array, half_dtype));
    }
    let bit_patterns = context.view(array, MlxDtype::UInt16)?;
    bit_patterns.to_vec_u16()
}

#[cfg(not(target_arch = "aarch64"))]
fn dtype_mismatch(array: &MlxArray, half_dtype: MlxDtype) -> MlxCError {
    MlxCError {
        operation: "copy half-precision bits",
        description: format!("array dtype is {:?}, not {half_dtype:?}", array.dtype()),
    }
}

#[cfg(target_arch = "aarch64")]
fn unexpected_half_dtype(half_dtype: MlxDtype) -> MlxCError {
    MlxCError {
        operation: "copy half-precision bits",
        description: format!("{half_dtype:?} is not a 16-bit float"),
    }
}

// These tests drive MLX's CPU stream. On Apple silicon a float16 array there
// aborts the process (SIGTRAP), including an empty one, so they run only
// where the uint16 view is the read path.
#[cfg(all(test, not(target_arch = "aarch64")))]
#[path = "half_precision_readback_tests.rs"]
mod half_precision_readback_tests;
