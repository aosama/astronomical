//! Float32 matrix products stay float32 on every backend (issues #2723 and #2776).
//!
//! MLX's default runs a float32 product of two or more rows on TF32 tensor
//! units. TF32 keeps a 10-bit mantissa, so that product misses a float32
//! result by about one part in a thousand. One row, and the CPU, stay at
//! float32. The switch is `MLX_ENABLE_TF32`, read on every product by Metal
//! and by CUDA. Forbidding it once, before any product runs, is the whole fix.

use std::sync::OnceLock;

use crate::MlxRuntimeError;

/// Forbids TF32 once per process. A later call repeats the first result.
///
/// # Errors
///
/// Fails when MLX rejects the setting. The refusal is remembered, so a retry
/// reports the same failure instead of attempting the setting again.
pub(crate) fn forbid_tf32_for_float32_products() -> Result<(), MlxRuntimeError> {
    static FORBIDDEN: OnceLock<Result<(), String>> = OnceLock::new();
    match remembered_result(&FORBIDDEN, forbid_tf32) {
        Ok(()) => Ok(()),
        Err(description) => Err(MlxRuntimeError::Float32MatrixPrecision { description }),
    }
}

fn forbid_tf32() -> Result<(), String> {
    mlx_c_fork::set_tf32_enabled(false).map_err(|mlx_error| mlx_error.to_string())
}

/// Runs `apply` the first time and returns that result forever after, including
/// a failure. The lock is an argument so the remembering can be tested without
/// calling MLX.
fn remembered_result(
    remembered: &OnceLock<Result<(), String>>,
    apply: fn() -> Result<(), String>,
) -> Result<(), String> {
    remembered.get_or_init(apply).clone()
}

#[cfg(test)]
#[path = "float32_matrix_precision_tests.rs"]
mod tests;
