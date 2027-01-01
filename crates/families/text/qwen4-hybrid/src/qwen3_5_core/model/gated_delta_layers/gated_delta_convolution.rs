//! Composed depthwise conv1d + SiLU + q/k/v split + scaled RMS-norm fallback
//! for gated-delta linear attention layers.
//!
//! Kept bit-identical to `astro_primitive_gated_delta_decode_prework.metal`
//! and `astro_primitive_gated_delta_tree_prework.metal`, serving fallback
//! dtypes, non-128 head dimensions, and draft-tree fallback windows.

use mlx_bridge::MlxArray;
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_core::model::base::Qwen3_5ModelBase;
use crate::qwen3_5_core::model_math::gated_delta_step::evaluate_linear_attention_section;
use crate::qwen3_5_core::model_math::tensor_slicing;
use crate::qwen3_5_core::performance_attribution::{PerformanceAttribution, PerformanceOperation};

impl Qwen3_5ModelBase {
    /// Composed prefill-path arithmetic replaced by the fused prework kernel:
    /// depthwise conv1d, SiLU, q/k/v split, and scaled per-head RMS norms.
    pub(in crate::qwen3_5_core::model) fn convolution_to_normalized_heads(
        &self,
        convolution_input: &MlxArray,
        token_count: i32,
        convolution_weight: &MlxArray,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(MlxArray, MlxArray, MlxArray), TextExecutionError> {
        let linear_convolution_dimension = self.config.linear_convolution_dimension() as i32;
        let convolution_output = self.runtime.conv1d(
            convolution_input,
            convolution_weight,
            1,
            0,
            1,
            linear_convolution_dimension,
        )?;
        self.normalized_heads_from_convolution(
            &convolution_output,
            token_count,
            performance_attribution,
        )
    }

    /// Everything after depthwise convolution: SiLU, q/k/v split, and both
    /// scaled RMS norms. Shared with draft-tree fallback convolution windows.
    pub(in crate::qwen3_5_core::model) fn normalized_heads_from_convolution(
        &self,
        convolution_output: &MlxArray,
        token_count: i32,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(MlxArray, MlxArray, MlxArray), TextExecutionError> {
        let linear_key_head_count = self.config.linear_key_head_count() as i32;
        let linear_value_head_count = self.config.linear_value_head_count() as i32;
        let linear_head_dimension = self.config.linear_key_head_dimension() as i32;
        let linear_key_dimension = self.config.linear_key_dimension() as i32;
        let linear_convolution_dimension = self.config.linear_convolution_dimension() as i32;
        let rms_norm_epsilon = f32::from_bits(self.config.rms_norm_epsilon_bits());
        let convolution_output = self
            .runtime
            .apply_compiled_silu(&self.compiled_elementwise_graphs, convolution_output)?;
        evaluate_linear_attention_section(
            &self.runtime,
            performance_attribution,
            PerformanceOperation::PrefillLinearAttentionConvolutionGraphicsProcessorCompletionWait,
            &[&convolution_output],
            token_count,
        )?;
        let queries = self.slice_and_reshape_convolution_heads(
            &convolution_output,
            0,
            linear_key_dimension,
            token_count,
            linear_key_head_count,
            linear_head_dimension,
        )?;
        let keys = self.slice_and_reshape_convolution_heads(
            &convolution_output,
            linear_key_dimension,
            linear_key_dimension * 2,
            token_count,
            linear_key_head_count,
            linear_head_dimension,
        )?;
        let values = self.slice_and_reshape_convolution_heads(
            &convolution_output,
            linear_key_dimension * 2,
            linear_convolution_dimension,
            token_count,
            linear_value_head_count,
            linear_head_dimension,
        )?;
        let queries = self.runtime.rms_norm(
            &queries,
            &self.query_normalization_scale_weight,
            rms_norm_epsilon,
        )?;
        let keys = self.runtime.rms_norm(
            &keys,
            &self.key_normalization_scale_weight,
            rms_norm_epsilon,
        )?;
        Ok((queries, keys, values))
    }

    fn slice_and_reshape_convolution_heads(
        &self,
        convolution_output: &MlxArray,
        start_channel: i32,
        end_channel: i32,
        token_count: i32,
        head_count: i32,
        head_dimension: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        let sliced = tensor_slicing::slice_last_dimension(
            &self.runtime,
            convolution_output,
            start_channel,
            end_channel,
        )?;
        Ok(self
            .runtime
            .reshape(&sliced, &[-1, token_count, head_count, head_dimension])?)
    }
}
