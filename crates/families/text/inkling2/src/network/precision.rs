//! The number-type rule of the forward, in one place.
//!
//! Activations travel in the compact type the weights are stored in
//! (bfloat16 in the published packs). Anything that sums many terms or
//! divides (norms, clips, softmax, gates, residual sums) is done wide, in
//! float32, and narrowed again. The recorded reference replies are matched
//! token for token only with exactly these rounding points; a step that
//! widens or narrows somewhere else moves every later layer.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

/// The rows in float32.
pub(crate) fn widened(runtime: &MlxRuntime, rows: &MlxArray) -> Result<MlxArray, MlxRuntimeError> {
    Ok(runtime.astype(rows, MlxDtype::Float32)?)
}

/// The rows in `compact_dtype`, the type activations travel in.
pub(crate) fn narrowed(
    runtime: &MlxRuntime,
    rows: &MlxArray,
    compact_dtype: MlxDtype,
) -> Result<MlxArray, MlxRuntimeError> {
    Ok(runtime.astype(rows, compact_dtype)?)
}

pub(crate) fn wide_scalar(runtime: &MlxRuntime, scalar: f32) -> Result<MlxArray, MlxRuntimeError> {
    Ok(runtime.array_from_f32(&[scalar], &[])?)
}

/// Rows scaled to unit root-mean-square with no learned weight, wide.
/// Residual blocks and message gates compare rows in this form.
pub(crate) fn unit_rms(
    runtime: &MlxRuntime,
    rows: &MlxArray,
    epsilon: f32,
) -> Result<MlxArray, MlxRuntimeError> {
    Ok(runtime.rms_norm_without_weight(&widened(runtime, rows)?, epsilon)?)
}
