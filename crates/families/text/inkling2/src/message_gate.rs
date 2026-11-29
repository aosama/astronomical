//! How a later core pass hears the pass before it.
//!
//! On core passes two and three each core layer receives four messages
//! (for its query, key, value and expert inputs), mixed over depth from the
//! previous pass. A gate decides, per channel, how much of the stream to
//! forget and how much of the message to add.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::array_helpers::{float32, float32_scalar, unweighted_rms};
use crate::layer_weights::MessageGate;

/// Mixes `message` into `stream`; both are `[1, tokens, hidden]` float32.
pub(crate) fn apply_message_gate(
    runtime: &MlxRuntime,
    stream: &MlxArray,
    message: &MlxArray,
    message_gate: &MessageGate,
    rms_norm_epsilon: f32,
) -> Result<MlxArray, MlxRuntimeError> {
    let reduced = gate_reduction(runtime, stream, message, message_gate, rms_norm_epsilon)?;
    let forget = runtime.tanh(&runtime.matmul(&reduced, &message_gate.forget)?)?;
    let gain = runtime.tanh(&runtime.matmul(&reduced, &message_gate.gain)?)?;
    let one = float32_scalar(runtime, 1.0)?;
    let kept_stream = runtime.multiply(&runtime.subtract(&one, &forget)?, stream)?;
    let added_message = runtime.multiply(&gain, message)?;
    Ok(runtime.add(&kept_stream, &added_message)?)
}

/// What both gates read: the stream and the message, each unit-RMS, side by
/// side and reduced to the gate's rank.
fn gate_reduction(
    runtime: &MlxRuntime,
    stream: &MlxArray,
    message: &MlxArray,
    message_gate: &MessageGate,
    rms_norm_epsilon: f32,
) -> Result<MlxArray, MlxRuntimeError> {
    let compared = runtime.concatenate_axis(
        &[
            &unweighted_rms(runtime, stream, rms_norm_epsilon)?,
            &unweighted_rms(runtime, message, rms_norm_epsilon)?,
        ],
        -1,
    )?;
    // The reduction runs in its stored type, as the reference does; the two
    // gates read it back in float32.
    let reduced = runtime.matmul(
        &runtime.astype(&compared, message_gate.reduce.dtype())?,
        &message_gate.reduce,
    )?;
    float32(runtime, &reduced)
}
