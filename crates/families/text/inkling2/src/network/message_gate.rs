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
/// the left.
pub(crate) struct MessageGate {
    reduce: MlxArray,
    forget: MlxArray,
    gain: MlxArray,
}

impl MessageGate {
    pub(crate) fn load(tensors: &TensorScope<'_, '_>) -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            reduce: tensors.transposed("down_proj.weight")?,
            forget: tensors.transposed("forget_gate_proj.weight")?,
            gain: tensors.transposed("message_gate_proj.weight")?,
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
        let forget = runtime.tanh(&runtime.matmul(&reduced, &self.forget)?)?;
        let gain = runtime.tanh(&runtime.matmul(&reduced, &self.gain)?)?;
        let one = wide_scalar(runtime, 1.0)?;
        let kept_stream = runtime.multiply(&runtime.subtract(&one, &forget)?, stream)?;
        let added_message = runtime.multiply(&gain, message)?;
        Ok(runtime.add(&kept_stream, &added_message)?)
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

impl WeightArrays for MessageGate {
    fn append_weight_arrays<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        arrays.extend([&self.reduce, &self.forget, &self.gain]);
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
