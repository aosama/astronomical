//! Gated DeltaNet linear-attention forward passes (serving stateful and
//! empty-state batched) built over `model-primitives::gated_delta`.

use engine_core::astro_decoder_state_cache::{ConvolutionState, GatedDeltaRecurrentState};
use mlx_bridge::{MlxArray, MlxCompiledElementwiseGraphs, MlxDtype, MlxMetalKernel};
use model_primitives::gated_delta::gated_delta_inputs::GatedDeltaInputs;
use model_primitives::gated_delta::gated_delta_sequence::qwen3_5_gated_delta_sequence;
use qwen_format::configuration::Qwen3_5Config;
use runtime_integration::{MlxRuntime, MlxRuntimeError};
use text_generation::execution_error::TextExecutionError;

use super::layer_additions::{DenseLayerAdditions, project_with_optional_add_on, slice_last_axis};
use super::weights::DenseLinearAttentionWeights;

pub(super) struct LinearAttentionScales {
    pub(super) query_norm_scale_weight: MlxArray,
    pub(super) key_norm_scale_weight: MlxArray,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn forward_linear_attention_serving(
    runtime: &MlxRuntime,
    config: &Qwen3_5Config,
    compiled_elementwise_graphs: &MlxCompiledElementwiseGraphs,
    gated_delta_kernel: Option<&MlxMetalKernel>,
    scales: &LinearAttentionScales,
    layer_additions: Option<&DenseLayerAdditions>,
    normalized_input: &MlxArray,
    token_count: i32,
    weights: &DenseLinearAttentionWeights,
    convolution_state: &mut ConvolutionState,
    recurrent_state: &mut GatedDeltaRecurrentState,
) -> Result<MlxArray, TextExecutionError> {
    let (mixed_qkv, output_gate, update_logits, decay_inputs) = project_inputs(
        runtime,
        config,
        layer_additions,
        normalized_input,
        token_count,
        weights,
    )?;
    let convolution_input = convolution_state.update(runtime, &mixed_qkv, token_count)?;
    let (queries, keys, values) = convolution_to_normalized_heads(
        runtime,
        config,
        compiled_elementwise_graphs,
        scales,
        &convolution_input,
        token_count,
        &weights.conv1d_weight,
    )?;
    let update_rates = runtime.sigmoid(&update_logits)?;
    let decays = runtime.apply_compiled_gated_delta_decay(
        compiled_elementwise_graphs,
        &weights.decay_rate_logarithm,
        &decay_inputs,
        &weights.decay_interval_bias,
    )?;
    let current_state = recurrent_state.current_or_zero(runtime)?;
    let (recurrent_output, next_state) = qwen3_5_gated_delta_sequence(
        runtime,
        gated_delta_kernel,
        &GatedDeltaInputs {
            queries: &queries,
            keys: &keys,
            values: &values,
            decays: &decays,
            update_rates: &update_rates,
            recurrent_state: &current_state,
        },
    )?;
    recurrent_state.set_next(next_state);
    gated_output_projection(
        runtime,
        config,
        compiled_elementwise_graphs,
        layer_additions,
        &recurrent_output,
        &output_gate,
        token_count,
        weights,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn forward_linear_attention_empty_state(
    runtime: &MlxRuntime,
    config: &Qwen3_5Config,
    compiled_elementwise_graphs: &MlxCompiledElementwiseGraphs,
    gated_delta_kernel: Option<&MlxMetalKernel>,
    scales: &LinearAttentionScales,
    layer_additions: Option<&DenseLayerAdditions>,
    normalized_input: &MlxArray,
    token_count: i32,
    weights: &DenseLinearAttentionWeights,
) -> Result<MlxArray, TextExecutionError> {
    let (mixed_qkv, output_gate, update_logits, decay_inputs) = project_inputs(
        runtime,
        config,
        layer_additions,
        normalized_input,
        token_count,
        weights,
    )?;
    let row_count = mixed_qkv.shape()[0];
    let channel_count = mixed_qkv.shape()[2];
    let kernel_width = config.linear_convolution_kernel_dimension() as i32;
    let empty_window = runtime.zeros(
        &[row_count, kernel_width - 1, channel_count],
        mixed_qkv.dtype(),
    )?;
    let convolution_input = runtime.concatenate_axis(&[&empty_window, &mixed_qkv], 1)?;
    let (queries, keys, values) = convolution_to_normalized_heads(
        runtime,
        config,
        compiled_elementwise_graphs,
        scales,
        &convolution_input,
        token_count,
        &weights.conv1d_weight,
    )?;
    let update_rates = runtime.sigmoid(&update_logits)?;
    let decays = runtime.apply_compiled_gated_delta_decay(
        compiled_elementwise_graphs,
        &weights.decay_rate_logarithm,
        &decay_inputs,
        &weights.decay_interval_bias,
    )?;
    let empty_recurrent_state = runtime.zeros(
        &[
            row_count,
            config.linear_value_head_count() as i32,
            config.linear_value_head_dimension() as i32,
            config.linear_key_head_dimension() as i32,
        ],
        MlxDtype::Float32,
    )?;
    let gated_delta_inputs = GatedDeltaInputs {
        queries: &queries,
        keys: &keys,
        values: &values,
        decays: &decays,
        update_rates: &update_rates,
        recurrent_state: &empty_recurrent_state,
    };
    let recurrent_output = if let Some(additions) = layer_additions
        && let Some(differentiable_recurrence) = &additions.differentiable_recurrence
    {
        differentiable_recurrence.sequence(&gated_delta_inputs)?.0
    } else {
        qwen3_5_gated_delta_sequence(runtime, gated_delta_kernel, &gated_delta_inputs)?.0
    };
    gated_output_projection(
        runtime,
        config,
        compiled_elementwise_graphs,
        layer_additions,
        &recurrent_output,
        &output_gate,
        token_count,
        weights,
    )
}

fn project_inputs(
    runtime: &MlxRuntime,
    config: &Qwen3_5Config,
    layer_additions: Option<&DenseLayerAdditions>,
    normalized_input: &MlxArray,
    token_count: i32,
    weights: &DenseLinearAttentionWeights,
) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), TextExecutionError> {
    let value_heads = config.linear_value_head_count() as i32;
    let head_dim = config.linear_key_head_dimension() as i32;
    let mixed_qkv = project_with_optional_add_on(
        runtime,
        layer_additions,
        normalized_input,
        &weights.in_proj_qkv,
    )?;
    let raw_gate = project_with_optional_add_on(
        runtime,
        layer_additions,
        normalized_input,
        &weights.in_proj_z,
    )?;
    let output_gate = runtime.reshape(&raw_gate, &[-1, token_count, value_heads, head_dim])?;
    let update_logits = project_with_optional_add_on(
        runtime,
        layer_additions,
        normalized_input,
        &weights.in_proj_b,
    )?;
    let decay_inputs = project_with_optional_add_on(
        runtime,
        layer_additions,
        normalized_input,
        &weights.in_proj_a,
    )?;
    Ok((mixed_qkv, output_gate, update_logits, decay_inputs))
}

fn convolution_to_normalized_heads(
    runtime: &MlxRuntime,
    config: &Qwen3_5Config,
    compiled_elementwise_graphs: &MlxCompiledElementwiseGraphs,
    scales: &LinearAttentionScales,
    convolution_input: &MlxArray,
    token_count: i32,
    convolution_weight: &MlxArray,
) -> Result<(MlxArray, MlxArray, MlxArray), TextExecutionError> {
    let conv_dim = config.linear_convolution_dimension() as i32;
    let key_heads = config.linear_key_head_count() as i32;
    let value_heads = config.linear_value_head_count() as i32;
    let head_dim = config.linear_key_head_dimension() as i32;
    let key_dim = config.linear_key_dimension() as i32;
    let rms_norm_epsilon = f32::from_bits(config.rms_norm_epsilon_bits());

    let convolved = runtime.conv1d(convolution_input, convolution_weight, 1, 0, 1, conv_dim)?;
    let activated = runtime.apply_compiled_silu(compiled_elementwise_graphs, &convolved)?;
    let queries = slice_and_reshape_heads(
        runtime,
        &activated,
        0,
        key_dim,
        token_count,
        key_heads,
        head_dim,
    )?;
    let keys = slice_and_reshape_heads(
        runtime,
        &activated,
        key_dim,
        key_dim * 2,
        token_count,
        key_heads,
        head_dim,
    )?;
    let values = slice_and_reshape_heads(
        runtime,
        &activated,
        key_dim * 2,
        conv_dim,
        token_count,
        value_heads,
        head_dim,
    )?;
    let normalized_queries =
        runtime.rms_norm(&queries, &scales.query_norm_scale_weight, rms_norm_epsilon)?;
    let normalized_keys =
        runtime.rms_norm(&keys, &scales.key_norm_scale_weight, rms_norm_epsilon)?;
    Ok((normalized_queries, normalized_keys, values))
}

#[allow(clippy::too_many_arguments)]
fn gated_output_projection(
    runtime: &MlxRuntime,
    config: &Qwen3_5Config,
    compiled_elementwise_graphs: &MlxCompiledElementwiseGraphs,
    layer_additions: Option<&DenseLayerAdditions>,
    recurrent_output: &MlxArray,
    output_gate: &MlxArray,
    token_count: i32,
    weights: &DenseLinearAttentionWeights,
) -> Result<MlxArray, TextExecutionError> {
    let rms_norm_epsilon = f32::from_bits(config.rms_norm_epsilon_bits());
    let value_dim = config.linear_value_dimension() as i32;
    let normalized_output =
        runtime.rms_norm(recurrent_output, &weights.norm_weight, rms_norm_epsilon)?;
    let gated_output = runtime.apply_compiled_precise_swiglu(
        compiled_elementwise_graphs,
        &normalized_output,
        output_gate,
    )?;
    let reshaped = runtime.reshape(&gated_output, &[-1, token_count, value_dim])?;
    project_with_optional_add_on(runtime, layer_additions, &reshaped, &weights.out_proj)
}

fn slice_and_reshape_heads(
    runtime: &MlxRuntime,
    input: &MlxArray,
    start_channel: i32,
    end_channel: i32,
    token_count: i32,
    head_count: i32,
    head_dim: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let sliced = slice_last_axis(runtime, input, start_channel, end_channel)?;
    Ok(runtime.reshape(&sliced, &[-1, token_count, head_count, head_dim])?)
}
