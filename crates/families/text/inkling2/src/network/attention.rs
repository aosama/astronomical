//! One layer's self-attention: project, convolve keys and values over the
//! last few tokens, clip, attend with the distance bias, gate, project out.

mod head_l2_clip_kernel;
mod head_vectors;
mod relative_scoring;
pub(super) mod relative_sink_sdpa_kernels;

use mlx_bridge::MlxArray;
use model_primitives::PerformanceAttribution;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use self::head_vectors::{QueryHeads, clipped_key_heads, unit_value_heads};
use self::relative_scoring::{AttentionQueries, attend};
use super::affine_projection::AffineProjection;
use super::precision::{narrowed, widened};
use super::short_convolution::KeyValueConvolution;
use super::tensors::TensorScope;
use super::weight_arrays::WeightArrays;
use crate::pack::{AttentionShape, AttentionSpan, PackDescription};
use crate::request_memory::{ConvolutionWindow, SlotMemory};

/// The most one score array may take while a chunk is scored: 256 MB. A
/// chunk whose scores fit is scored at once, which is every chunk until the
/// context passes a few thousand tokens. Past that the chunk's queries are
/// scored in blocks, so the memory a prompt needs stops growing with the
/// chunk size times the context.
const SCORE_BLOCK_BYTES: u64 = 256 * 1_048_576;

/// The normed inputs of attention, each `[1, tokens, hidden]`.
pub(crate) struct AttentionInputs {
    pub(crate) query: MlxArray,
    pub(crate) key: MlxArray,
    pub(crate) value: MlxArray,
}

pub(crate) struct Attention {
    span: AttentionSpan,
    query_projection: AffineProjection,
    key_projection: AffineProjection,
    value_projection: AffineProjection,
    relative_projection: AffineProjection,
    output_projection: AffineProjection,
    gate_projection: AffineProjection,
    sink_projection: AffineProjection,
    /// `[relative_dimension, relative_extent]`: each distance's direction.
    relative_logits: MlxArray,
    query_clip_scale: MlxArray,
    relative_clip_scale: MlxArray,
    key_convolution: KeyValueConvolution,
    value_convolution: KeyValueConvolution,
}

impl Attention {
    pub(crate) fn load(
        tensors: &TensorScope<'_, '_>,
        span: AttentionSpan,
        description: &PackDescription,
    ) -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            span,
            query_projection: AffineProjection::load(&tensors.scope("q_proj"), description)?,
            key_projection: AffineProjection::load(&tensors.scope("k_proj"), description)?,
            value_projection: AffineProjection::load(&tensors.scope("v_proj"), description)?,
            relative_projection: AffineProjection::load(&tensors.scope("r_proj"), description)?,
            output_projection: AffineProjection::load(&tensors.scope("o_proj"), description)?,
            gate_projection: AffineProjection::load(&tensors.scope("gate_proj"), description)?,
            sink_projection: AffineProjection::load(&tensors.scope("sink_proj"), description)?,
            relative_logits: tensors.required("rel_logits_proj.proj")?,
            query_clip_scale: tensors.required("q_l2_clip.scale")?,
            relative_clip_scale: tensors.required("rel_l2_clip.scale")?,
            key_convolution: KeyValueConvolution::load(
                &tensors.scope("k_sconv"),
                span,
                description,
            )?,
            value_convolution: KeyValueConvolution::load(
                &tensors.scope("v_sconv"),
                span,
                description,
            )?,
        })
    }

    /// Returns the attention output, `[1, tokens, hidden]`, and appends the
    /// chunk's keys, values and convolution rows to the slot.
    pub(crate) fn apply(
        &self,
        runtime: &MlxRuntime,
        inputs: &AttentionInputs,
        slot: &mut SlotMemory,
        description: &PackDescription,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let shape = &description.attention;
        let first_position = slot.next_position();
        let keys = self.key_convolution.apply(
            runtime,
            &self.key_projection.project(runtime, &inputs.key)?,
            &inputs.key,
            shape.key_value_head_count,
            slot,
            ConvolutionWindow::Key,
        )?;
        let values = self.value_convolution.apply(
            runtime,
            &self.value_projection.project(runtime, &inputs.value)?,
            &inputs.value,
            shape.key_value_head_count,
            slot,
            ConvolutionWindow::Value,
        )?;
        let key_heads = clipped_key_heads(runtime, &keys, shape)?;
        let value_heads = unit_value_heads(runtime, &values, shape, description.rms_norm_epsilon)?;
        let query_heads = self.query_heads(runtime, &inputs.query, first_position, shape)?;
        let attention_view = slot.append_keys_and_values(
            runtime,
            &key_heads,
            &value_heads,
            performance_attribution,
        )?;
        let sink_logits = self.sink_projection.project(runtime, &inputs.query)?;
        let attended = attend(
            runtime,
            &AttentionQueries {
                queries: &query_heads.queries,
                distance_bias: &query_heads.distance_bias,
                sink_logits: &sink_logits,
                query_positions: &attention_view.query_positions,
                score_scale: (shape.head_dimension as f32).powf(-0.5),
                score_block_bytes: SCORE_BLOCK_BYTES,
                visible_window_tokens: self.visible_window_tokens(shape),
            },
            &attention_view,
        )?;
        self.gated_output(runtime, &inputs.query, &attended)
    }

    /// How many of the most recent keys a query may see; `None` for all.
    fn visible_window_tokens(&self, shape: &AttentionShape) -> Option<i32> {
        match self.span {
            AttentionSpan::SlidingWindow => Some(shape.sliding_window_tokens),
            AttentionSpan::WholeContext => None,
        }
    }

    fn query_heads(
        &self,
        runtime: &MlxRuntime,
        query_input: &MlxArray,
        first_position: i32,
        shape: &AttentionShape,
    ) -> Result<QueryHeads, MlxRuntimeError> {
        QueryHeads::build(
            runtime,
            &head_vectors::QueryProjections {
                queries: self.query_projection.project(runtime, query_input)?,
                relative_states: self.relative_projection.project(runtime, query_input)?,
                query_clip_scale: &self.query_clip_scale,
                relative_clip_scale: &self.relative_clip_scale,
                relative_logits: &self.relative_logits,
            },
            // The pack scales queries by position on whole-context layers
            // only; sliding layers read them unscaled.
            (self.span == AttentionSpan::WholeContext).then_some(first_position),
            shape,
        )
    }

    /// Gates each attended channel by the query input, then projects out.
    fn gated_output(
        &self,
        runtime: &MlxRuntime,
        query_input: &MlxArray,
        attended: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let token_count = attended.shape()[1];
        let gate_logits = self.gate_projection.project(runtime, query_input)?;
        let attended = runtime.reshape(attended, &[1, token_count, -1])?;
        let gated = runtime.multiply(
            &widened(runtime, &attended)?,
            &runtime.sigmoid(&widened(runtime, &gate_logits)?)?,
        )?;
        self.output_projection
            .project(runtime, &narrowed(runtime, &gated, gate_logits.dtype())?)
    }
}

impl WeightArrays for Attention {
    fn append_weight_arrays<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        let projections = [
            &self.query_projection,
            &self.key_projection,
            &self.value_projection,
            &self.relative_projection,
            &self.output_projection,
            &self.gate_projection,
            &self.sink_projection,
        ];
        for projection in projections {
            projection.append_weight_arrays(arrays);
        }
        arrays.extend([
            &self.relative_logits,
            &self.query_clip_scale,
            &self.relative_clip_scale,
        ]);
        self.key_convolution.append_weight_arrays(arrays);
        self.value_convolution.append_weight_arrays(arrays);
    }
}
