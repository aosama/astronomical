//! How a layer takes in a message from the core pass before it.
//!
//! A gate decides, per channel, how much of the stream to forget and how
//! much of the message to add.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::precision::{narrowed, unit_rms, wide_scalar, widened};
use super::tensors::TensorScope;
use super::weight_arrays::WeightArrays;

/// One gate. Each matrix is held transposed, ready to multiply rows from
/// the left; `forget` and `gain` are concatenated along the output axis at
/// load time so one matmul produces both gate logits.
pub(crate) struct MessageGate {
    reduce: MlxArray,
    forget_and_gain: MlxArray,
}

impl MessageGate {
    pub(crate) fn load(tensors: &TensorScope<'_, '_>) -> Result<Self, MlxRuntimeError> {
        let forget = tensors.transposed("forget_gate_proj.weight")?;
        let gain = tensors.transposed("message_gate_proj.weight")?;
        let forget_and_gain = tensors.runtime().concatenate_axis(&[&forget, &gain], 1)?;
        Ok(Self {
            reduce: tensors.transposed("down_proj.weight")?,
            forget_and_gain,
        })
    }

    /// Mixes `message` into `stream`; both are `[1, tokens, hidden]`, wide.
    pub(crate) fn apply(
        &self,
        runtime: &MlxRuntime,
        stream: &MlxArray,
        message: &MlxArray,
        rms_norm_epsilon: f32,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let reduced = self.reduction(runtime, stream, message, rms_norm_epsilon)?;
        let fg_logits = runtime.matmul(&reduced, &self.forget_and_gain)?;
        if let Some(fused) = try_message_gate_apply(runtime, &fg_logits, stream, message)? {
            return Ok(fused);
        }
        apply_message_gate_composed(runtime, &fg_logits, stream, message)
    }

    /// What both gates read: the stream and the message, each unit-RMS,
    /// side by side and reduced to the gate's rank.
    fn reduction(
        &self,
        runtime: &MlxRuntime,
        stream: &MlxArray,
        message: &MlxArray,
        rms_norm_epsilon: f32,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let compared = runtime.concatenate_axis(
            &[
                &unit_rms(runtime, stream, rms_norm_epsilon)?,
                &unit_rms(runtime, message, rms_norm_epsilon)?,
            ],
            -1,
        )?;
        // The reduction runs in the matrix's compact type; the two gates
        // read it back wide.
        let reduced = runtime.matmul(
            &narrowed(runtime, &compared, self.reduce.dtype())?,
            &self.reduce,
        )?;
        widened(runtime, &reduced)
    }
}

fn apply_message_gate_composed(
    runtime: &MlxRuntime,
    fg_logits: &MlxArray,
    stream: &MlxArray,
    message: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    let shape = stream.shape();
    let hidden = shape[2];
    let forget_logits = runtime.slice(
        fg_logits,
        &[0, 0, 0],
        &[shape[0], shape[1], hidden],
        &[1, 1, 1],
    )?;
    let gain_logits = runtime.slice(
        fg_logits,
        &[0, 0, hidden],
        &[shape[0], shape[1], hidden * 2],
        &[1, 1, 1],
    )?;
    let forget = runtime.tanh(&forget_logits)?;
    let gain = runtime.tanh(&gain_logits)?;
    let one = wide_scalar(runtime, 1.0)?;
    let kept_stream = runtime.multiply(&runtime.subtract(&one, &forget)?, stream)?;
    let added_message = runtime.multiply(&gain, message)?;
    Ok(runtime.add(&kept_stream, &added_message)?)
}

#[cfg(target_os = "macos")]
thread_local! {
    static MESSAGE_GATE_APPLY_KERNEL: std::cell::OnceCell<Option<mlx_bridge::MlxMetalKernel>> =
        const { std::cell::OnceCell::new() };
}

#[cfg(target_os = "macos")]
fn try_message_gate_apply(
    runtime: &MlxRuntime,
    fg_logits: &MlxArray,
    stream: &MlxArray,
    message: &MlxArray,
) -> Result<Option<MlxArray>, MlxRuntimeError> {
    use mlx_bridge::{MlxDtype, MlxMetalKernelOutput};

    let s_shape = stream.shape();
    let fg_shape = fg_logits.shape();
    let is_supported = fg_logits.dtype() == MlxDtype::Float32
        && stream.dtype() == MlxDtype::Float32
        && message.dtype() == MlxDtype::Float32
        && s_shape.len() == 3
        && s_shape[0] == 1
        && s_shape[1] > 0
        && s_shape[2] > 0
        && message.shape() == s_shape
        && fg_shape == [1, s_shape[1], s_shape[2] * 2];
    if !is_supported {
        return Ok(None);
    }
    let token_count = s_shape[1];
    let hidden = s_shape[2];
    crate::metal_kernels::with_cached_metal_kernel(
        &MESSAGE_GATE_APPLY_KERNEL,
        &crate::metal_kernels::ASTRO_FAMILY_INKLING2_MESSAGE_GATE_APPLY,
        |kernel| {
            const THREADS_X: i32 = 256;
            let grid_x = ((hidden + THREADS_X - 1) / THREADS_X) * THREADS_X;
            let outputs = runtime.apply_metal_kernel(
                kernel,
                &[fg_logits, stream, message],
                &[MlxMetalKernelOutput::new(
                    vec![1, token_count, hidden],
                    MlxDtype::Float32,
                )],
                [grid_x, token_count, 1],
                [THREADS_X, 1, 1],
                &[],
            )?;
            Ok(outputs.into_iter().next())
        },
    )
}

#[cfg(not(target_os = "macos"))]
fn try_message_gate_apply(
    _runtime: &MlxRuntime,
    _fg_logits: &MlxArray,
    _stream: &MlxArray,
    _message: &MlxArray,
) -> Result<Option<MlxArray>, MlxRuntimeError> {
    Ok(None)
}

impl WeightArrays for MessageGate {
    fn append_weight_arrays<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        arrays.extend([&self.reduce, &self.forget_and_gain]);
    }
}

#[cfg(all(test, target_os = "macos"))]
pub(crate) mod message_gate_tests {
    use serial_test::file_serial;

    use super::{apply_message_gate_composed, try_message_gate_apply};
    use crate::network::attention::relative_sink_sdpa_kernels::relative_sink_sdpa_kernels_tests::test_mlx_runtime;

    #[test]
    #[file_serial]
    fn should_match_composed_message_gate_apply() {
        let runtime = test_mlx_runtime();
        let tokens = 8_i32;
        let hidden = 512_i32;
        let fg_vals: Vec<f32> = (0..(tokens * hidden * 2))
            .map(|i| (((i * 23) % 101) as f32 - 50.0) * 0.1)
            .collect();
        let s_vals: Vec<f32> = (0..(tokens * hidden))
            .map(|i| (((i * 17) % 83) as f32 - 41.0) * 0.05)
            .collect();
        let m_vals: Vec<f32> = (0..(tokens * hidden))
            .map(|i| (((i * 31) % 73) as f32 - 36.0) * 0.05)
            .collect();
        let fg = runtime
            .array_from_f32(&fg_vals, &[1, tokens, hidden * 2])
            .expect("fg");
        let stream = runtime
            .array_from_f32(&s_vals, &[1, tokens, hidden])
            .expect("stream");
        let message = runtime
            .array_from_f32(&m_vals, &[1, tokens, hidden])
            .expect("message");
        let expected =
            apply_message_gate_composed(&runtime, &fg, &stream, &message).expect("composed");
        let actual = try_message_gate_apply(&runtime, &fg, &stream, &message)
            .expect("fused")
            .expect("kernel active");
        let exp_v = expected.to_vec_f32().expect("exp");
        let act_v = actual.to_vec_f32().expect("act");
        let max_diff = exp_v
            .iter()
            .zip(&act_v)
            .map(|(e, a)| (e - a).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff < 1e-5, "message_gate_apply max_diff={max_diff}");
    }
}

/// Which of a core layer's four inputs a message is for. The discriminant
/// is the message's place among the four.
#[derive(Clone, Copy)]
pub(crate) enum MessageTarget {
    Query = 0,
    Key = 1,
    Value = 2,
    ExpertInput = 3,
}

/// The four gates of a layer of the core.
pub(crate) struct LoopMessageGates {
    query: MessageGate,
    key: MessageGate,
    value: MessageGate,
    expert_input: MessageGate,
}

impl LoopMessageGates {
    pub(crate) fn load(layer_tensors: &TensorScope<'_, '_>) -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            query: MessageGate::load(&layer_tensors.scope("q_message_gate"))?,
            key: MessageGate::load(&layer_tensors.scope("k_message_gate"))?,
            value: MessageGate::load(&layer_tensors.scope("v_message_gate"))?,
            expert_input: MessageGate::load(&layer_tensors.scope("mlp_message_gate"))?,
        })
    }

    pub(crate) fn gate_for(&self, target: MessageTarget) -> &MessageGate {
        match target {
            MessageTarget::Query => &self.query,
            MessageTarget::Key => &self.key,
            MessageTarget::Value => &self.value,
            MessageTarget::ExpertInput => &self.expert_input,
        }
    }
}

impl WeightArrays for LoopMessageGates {
    fn append_weight_arrays<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        for gate in [&self.query, &self.key, &self.value, &self.expert_input] {
            gate.append_weight_arrays(arrays);
        }
    }
}
