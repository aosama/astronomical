//! The query, key and value inputs of a layer's attention: a mixture over
//! depth, then loop messages, then a learned norm.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::{ForwardContext, Layer};
use crate::network::array_ops::select_along_axis;
use crate::network::attention::AttentionInputs;
use crate::network::block_stream::BlockStream;
use crate::network::depth_mixer::DepthSources;
use crate::network::message_gate::MessageTarget;
use crate::network::precision::narrowed;
use crate::network::tensors::TensorScope;
use crate::network::weight_arrays::WeightArrays;
use crate::pack::AttentionSpan;

/// The learned norms on the attention inputs.
pub(super) enum AttentionInputNorms {
    /// A sliding layer mixes one stream and norms it once for all three
    /// inputs.
    Shared { norm: MlxArray },
    /// A whole-context layer mixes and norms query, key and value apart.
    PerInput {
        query: MlxArray,
        key: MlxArray,
        value: MlxArray,
    },
}

impl AttentionInputNorms {
    pub(super) fn load(
        tensors: &TensorScope<'_, '_>,
        attention_span: AttentionSpan,
    ) -> Result<Self, MlxRuntimeError> {
        Ok(match attention_span {
            AttentionSpan::SlidingWindow => Self::Shared {
                norm: tensors.required("input_layernorm.weight")?,
            },
            AttentionSpan::WholeContext => Self::PerInput {
                query: tensors.required("q_input_layernorm.weight")?,
                key: tensors.required("k_input_layernorm.weight")?,
                value: tensors.required("v_input_layernorm.weight")?,
            },
        })
    }

    /// The norm of each input, in query, key, value order.
    fn in_input_order(&self) -> [&MlxArray; 3] {
        match self {
            Self::Shared { norm } => [norm, norm, norm],
            Self::PerInput { query, key, value } => [query, key, value],
        }
    }

    /// How many streams the layer mixes over depth.
    fn mixed_stream_count(&self) -> i32 {
        match self {
            Self::Shared { .. } => 1,
            Self::PerInput { .. } => 3,
        }
    }
}

impl WeightArrays for AttentionInputNorms {
    fn append_weight_arrays<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        match self {
            Self::Shared { norm } => arrays.push(norm),
            Self::PerInput { query, key, value } => arrays.extend([query, key, value]),
        }
    }
}

const INPUT_TARGETS: [MessageTarget; 3] = [
    MessageTarget::Query,
    MessageTarget::Key,
    MessageTarget::Value,
];

impl Layer {
    pub(super) fn attention_inputs(
        &self,
        context: &ForwardContext<'_>,
        stream: &BlockStream,
        normed_partial: &MlxArray,
        loop_messages: Option<&MlxArray>,
    ) -> Result<AttentionInputs, MlxRuntimeError> {
        let runtime = context.runtime;
        let epsilon = context.description.rms_norm_epsilon;
        let compact_dtype = stream.partial_block.dtype();
        let mixed_streams = self.mixed_streams(runtime, stream, normed_partial)?;
        let norms = self.attention_input_norms.in_input_order();
        if loop_messages.is_none() && self.attention_input_norms.mixed_stream_count() == 1 {
            // One stream, one norm, no messages: the three inputs are the
            // same rows, so they are computed once.
            let shared =
                normed_input(runtime, &mixed_streams[0], norms[0], epsilon, compact_dtype)?;
            return Ok(AttentionInputs {
                query: shared.retain()?,
                key: shared.retain()?,
                value: shared,
            });
        }
        let mut normed_inputs = Vec::with_capacity(INPUT_TARGETS.len());
        for (input_index, target) in INPUT_TARGETS.into_iter().enumerate() {
            // A layer that mixes one stream feeds it to all three inputs.
            let mixed_stream = &mixed_streams[input_index.min(mixed_streams.len() - 1)];
            let heard_stream = match loop_messages {
                Some(messages) => self.heard(runtime, mixed_stream, messages, target, epsilon)?,
                None => mixed_stream.retain()?,
            };
            normed_inputs.push(normed_input(
                runtime,
                &heard_stream,
                norms[input_index],
                epsilon,
                compact_dtype,
            )?);
        }
        let value = normed_inputs.remove(2);
        let key = normed_inputs.remove(1);
        let query = normed_inputs.remove(0);
        Ok(AttentionInputs { query, key, value })
    }

    /// One stream for a sliding layer, three for a whole-context layer.
    fn mixed_streams(
        &self,
        runtime: &MlxRuntime,
        stream: &BlockStream,
        normed_partial: &MlxArray,
    ) -> Result<Vec<MlxArray>, MlxRuntimeError> {
        let Some(mixer) = &self.attention_input_mixer else {
            return Ok(vec![stream.partial_block.retain()?]);
        };
        let mixtures = mixer.mixtures(
            runtime,
            &DepthSources {
                completed_blocks: stream.completed()?,
                normed_partial_block: normed_partial,
            },
        )?;
        let stream_count = self
            .attention_input_norms
            .mixed_stream_count()
            .min(mixer.query_count());
        let mut mixed_streams = Vec::with_capacity(stream_count as usize);
        for stream_index in 0..stream_count {
            mixed_streams.push(select_along_axis(runtime, &mixtures, 2, stream_index)?);
        }
        Ok(mixed_streams)
    }
}

fn normed_input(
    runtime: &MlxRuntime,
    stream: &MlxArray,
    norm_weight: &MlxArray,
    rms_norm_epsilon: f32,
    compact_dtype: MlxDtype,
) -> Result<MlxArray, MlxRuntimeError> {
    let normed = runtime.rms_norm(stream, norm_weight, rms_norm_epsilon)?;
    narrowed(runtime, &normed, compact_dtype)
}
