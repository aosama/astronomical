//! One layer: attend, then run the routed experts.

mod attention_inputs;

use mlx_bridge::{MlxArray, MlxDtype};
use model_primitives::PerformanceAttribution;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use self::attention_inputs::AttentionInputNorms;
use super::array_ops::{forward_error, select_along_axis};
use super::attention::Attention;
use super::block_stream::BlockStream;
use super::depth_mixer::{DepthMixer, DepthSources};
use super::experts::{ExpertStore, LayerExperts, Router, routed_expert_mixture};
use super::message_gate::{LoopMessageGates, MessageTarget};
use super::precision::{narrowed, unit_rms, widened};
use super::short_convolution::FixedConvolution;
use super::tensors::TensorScope;
use super::weight_arrays::WeightArrays;
use crate::pack::{LayerDescription, PackDescription};
use crate::request_memory::{ConvolutionWindow, SlotMemory};

/// What every layer of one forward shares.
pub(crate) struct ForwardContext<'forward> {
    pub(crate) runtime: &'forward MlxRuntime,
    pub(crate) description: &'forward PackDescription,
    pub(crate) experts: &'forward dyn ExpertStore,
    pub(crate) performance_attribution: &'forward mut PerformanceAttribution,
}

pub(crate) struct Layer {
    index: usize,
    opens_residual_block: bool,
    /// Mixes the attention inputs over depth. The first layer has none: no
    /// block is complete before it, so it attends to its input directly.
    attention_input_mixer: Option<DepthMixer>,
    attention_input_norms: AttentionInputNorms,
    attention: Attention,
    post_attention_convolution: FixedConvolution,
    expert_input_mixer: DepthMixer,
    expert_input_norm: MlxArray,
    router: Router,
    post_expert_convolution: FixedConvolution,
    /// Present on the layers of a repeated core.
    message_gates: Option<LoopMessageGates>,
}

impl Layer {
    pub(crate) fn load(
        tensors: &TensorScope<'_, '_>,
        index: usize,
        layer_description: &LayerDescription,
        description: &PackDescription,
    ) -> Result<Self, MlxRuntimeError> {
        let hidden_size = description.hidden_size;
        let span = layer_description.attention_span;
        let attention_input_mixer = if index == 0 {
            None
        } else {
            Some(DepthMixer::load(
                tensors,
                "attention_input.query",
                hidden_size,
            )?)
        };
        let in_repeated_core = description
            .core
            .as_ref()
            .is_some_and(|core| core.layers.contains(&index));
        let message_gates = if in_repeated_core {
            Some(LoopMessageGates::load(tensors)?)
        } else {
            None
        };
        Ok(Self {
            index,
            opens_residual_block: layer_description.opens_residual_block,
            attention_input_mixer,
            attention_input_norms: AttentionInputNorms::load(tensors, span)?,
            attention: Attention::load(&tensors.scope("self_attn"), span, description)?,
            post_attention_convolution: FixedConvolution::load(
                &tensors.scope("post_attention_convolution"),
            )?,
            expert_input_mixer: DepthMixer::load(tensors, "mlp_input.query", hidden_size)?,
            expert_input_norm: tensors.required("post_attention_layernorm.weight")?,
            router: Router::load(&tensors.scope("mlp.gate"))?,
            post_expert_convolution: FixedConvolution::load(
                &tensors.scope("post_mlp_convolution"),
            )?,
            message_gates,
        })
    }

    pub(crate) fn expert_count(&self) -> i32 {
        self.router.expert_count()
    }

    /// Runs the layer over a chunk. `loop_messages` is
    /// `[1, tokens, 4, hidden]` on core passes after the first.
    pub(crate) fn run(
        &self,
        context: &mut ForwardContext<'_>,
        stream: &BlockStream,
        loop_messages: Option<&MlxArray>,
        slot: &mut SlotMemory,
    ) -> Result<BlockStream, MlxRuntimeError> {
        let runtime = context.runtime;
        let epsilon = context.description.rms_norm_epsilon;
        let compact_dtype = stream.partial_block.dtype();
        let normed_partial = unit_rms(runtime, &stream.partial_block, epsilon)?;
        let attention_inputs =
            self.attention_inputs(context, stream, &normed_partial, loop_messages)?;
        let attended = self.attention.apply(
            runtime,
            &attention_inputs,
            slot,
            context.description,
            context.performance_attribution,
        )?;
        let attended = self.post_attention_convolution.apply(
            runtime,
            &attended,
            slot.convolution_window(ConvolutionWindow::PostAttention),
        )?;
        let (residual, completed_blocks) =
            self.block_residual(runtime, stream, &attended, &normed_partial)?;
        let expert_input = self.expert_input(
            context,
            &residual,
            &completed_blocks,
            loop_messages,
            compact_dtype,
        )?;
        let mixture = routed_expert_mixture(
            runtime,
            &expert_input,
            &LayerExperts {
                layer: self.index,
                router: &self.router,
                store: context.experts,
                routing: &context.description.experts,
            },
        )?;
        let mixture = self.post_expert_convolution.apply(
            runtime,
            &mixture,
            slot.convolution_window(ConvolutionWindow::PostExpert),
        )?;
        let partial_block = runtime.add(&residual, &widened(runtime, &mixture)?)?;
        Ok(BlockStream {
            partial_block: narrowed(runtime, &partial_block, compact_dtype)?,
            completed_blocks: Some(completed_blocks),
        })
    }

    /// The residual the experts add to, and the completed blocks after this
    /// layer. A layer that opens a block files the incoming sum as complete
    /// and starts the new sum from the attention output alone.
    fn block_residual(
        &self,
        runtime: &MlxRuntime,
        stream: &BlockStream,
        attended: &MlxArray,
        normed_partial: &MlxArray,
    ) -> Result<(MlxArray, MlxArray), MlxRuntimeError> {
        let attended = widened(runtime, attended)?;
        if self.opens_residual_block {
            let filed_block = runtime.expand_dims(normed_partial, 0)?;
            let completed_blocks = match &stream.completed_blocks {
                Some(earlier_blocks) => {
                    runtime.concatenate_axis(&[earlier_blocks, &filed_block], 0)?
                }
                None => filed_block,
            };
            return Ok((attended, completed_blocks));
        }
        let residual = runtime.add(&widened(runtime, &stream.partial_block)?, &attended)?;
        Ok((residual, stream.completed()?.retain()?))
    }

    /// The experts' input: a depth mixture of the residual, a loop message
    /// on later core passes, then the learned norm.
    fn expert_input(
        &self,
        context: &ForwardContext<'_>,
        residual: &MlxArray,
        completed_blocks: &MlxArray,
        loop_messages: Option<&MlxArray>,
        compact_dtype: MlxDtype,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let runtime = context.runtime;
        let epsilon = context.description.rms_norm_epsilon;
        let normed_residual = unit_rms(runtime, residual, epsilon)?;
        let mut mixture = self.expert_input_mixer.mixture(
            runtime,
            &DepthSources {
                completed_blocks,
                normed_partial_block: &normed_residual,
            },
            0,
        )?;
        if let Some(loop_messages) = loop_messages {
            mixture = self.heard(
                runtime,
                &mixture,
                loop_messages,
                MessageTarget::ExpertInput,
                epsilon,
            )?;
        }
        let normed = runtime.rms_norm(&mixture, &self.expert_input_norm, epsilon)?;
        narrowed(runtime, &normed, compact_dtype)
    }

    /// `stream` after it has taken in the message addressed to `target`.
    fn heard(
        &self,
        runtime: &MlxRuntime,
        stream: &MlxArray,
        loop_messages: &MlxArray,
        target: MessageTarget,
        rms_norm_epsilon: f32,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let gates = self
            .message_gates
            .as_ref()
            .ok_or_else(|| forward_error("a layer outside the core received loop messages"))?;
        let message = select_along_axis(runtime, loop_messages, 2, target as i32)?;
        gates
            .gate_for(target)
            .apply(runtime, stream, &message, rms_norm_epsilon)
    }
}

impl WeightArrays for Layer {
    /// Everything the layer holds itself. Its experts are the store's.
    fn append_weight_arrays<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        if let Some(mixer) = &self.attention_input_mixer {
            mixer.append_weight_arrays(arrays);
        }
        self.attention_input_norms.append_weight_arrays(arrays);
        self.attention.append_weight_arrays(arrays);
        self.post_attention_convolution.append_weight_arrays(arrays);
        self.expert_input_mixer.append_weight_arrays(arrays);
        arrays.push(&self.expert_input_norm);
        self.router.append_weight_arrays(arrays);
        self.post_expert_convolution.append_weight_arrays(arrays);
        if let Some(gates) = &self.message_gates {
            gates.append_weight_arrays(arrays);
        }
    }
}
