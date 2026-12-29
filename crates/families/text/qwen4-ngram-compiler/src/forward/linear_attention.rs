//! Qwen4 Gated DeltaNet recurrent linear-attention execution (stateful and differentiable empty-state).

use mlx_bridge::{MlxArray, MlxBindingsContext, MlxCompiledElementwiseGraphs, MlxDtype};
use qwen4_ngram_store::config::Qwen4CheckpointConfig;

use crate::error::Qwen4NgramCompilerError;
use crate::forward::gated_delta_chunkwise::{ChunkwiseGatedDeltaInputs, run_gated_delta_chunkwise};
use crate::forward::norms_and_lanes::{precise_sigmoid_gate, slice_last_axis};
use crate::weights::LinearAttentionWeights;

/// Rolling convolution tail and Float32 `[1, V_heads, D, D]` recurrent state for one linear-attention layer.
pub struct LinearAttentionState {
    pub conv_window: Option<MlxArray>,
    pub recurrent_state: Option<MlxArray>,
}

impl Default for LinearAttentionState {
    fn default() -> Self {
        Self::new()
    }
}

impl LinearAttentionState {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            conv_window: None,
            recurrent_state: None,
        }
    }
}

/// Runs one Gated DeltaNet layer while updating `layer_state`.
pub fn forward_linear_attention_stateful(
    context: &MlxBindingsContext,
    compiled_graphs: &MlxCompiledElementwiseGraphs,
    config: &Qwen4CheckpointConfig,
    weights: &LinearAttentionWeights,
    norm_scales: (&MlxArray, &MlxArray),
    block_input: &MlxArray,
    layer_state: &mut LinearAttentionState,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let token_count = block_input.shape()[1];
    let mixed_qkv = weights.in_proj_qkv.apply(context, block_input)?;
    let output_gate = weights.in_proj_z.apply(context, block_input)?;
    let update_logits = weights.in_proj_b.apply(context, block_input)?;
    let decay_inputs = weights.in_proj_a.apply(context, block_input)?;
    let conv_input = roll_stateful_conv_window(context, config, &mixed_qkv, layer_state)?;
    let (queries, keys, values) = convolve_and_split_qkv(
        context,
        config,
        &conv_input,
        &weights.conv1d_weight,
        norm_scales,
        token_count,
    )?;
    let update_rates = context.sigmoid(&update_logits)?;
    let (recurrent_output, next_state) = execute_stateful_gated_delta(
        context,
        compiled_graphs,
        config,
        weights,
        (&queries, &keys, &values, &decay_inputs, &update_rates),
        layer_state,
    )?;
    layer_state.recurrent_state = Some(next_state);
    epilogue_gated_output(
        context,
        config,
        weights,
        &recurrent_output,
        &output_gate,
        token_count,
    )
}

fn execute_stateful_gated_delta(
    context: &MlxBindingsContext,
    compiled_graphs: &MlxCompiledElementwiseGraphs,
    config: &Qwen4CheckpointConfig,
    weights: &LinearAttentionWeights,
    (queries, keys, values, decay_inputs, update_rates): (
        &MlxArray,
        &MlxArray,
        &MlxArray,
        &MlxArray,
        &MlxArray,
    ),
    layer_state: &mut LinearAttentionState,
) -> Result<(MlxArray, MlxArray), Qwen4NgramCompilerError> {
    let token_count = queries.shape()[1];
    let batch_size = queries.shape()[0];
    if token_count == 1 {
        let decays = context.apply_compiled_gated_delta_decay(
            compiled_graphs,
            &weights.a_log,
            decay_inputs,
            &weights.dt_bias,
        )?;
        let initial_state = match layer_state.recurrent_state.take() {
            Some(existing) => existing,
            None => zero_recurrent_state(context, config, batch_size)?,
        };
        return run_gated_delta_sequence(
            context,
            queries,
            keys,
            values,
            &decays,
            update_rates,
            initial_state,
        );
    }
    let log_decays = compute_plain_gated_delta_log_decay(
        context,
        &weights.a_log,
        decay_inputs,
        &weights.dt_bias,
    )?;
    let initial_state = layer_state.recurrent_state.take();
    let (output, next_state_opt) = run_gated_delta_chunkwise(
        context,
        ChunkwiseGatedDeltaInputs {
            queries,
            keys,
            values,
            log_decays: &log_decays,
            update_rates,
            initial_state: initial_state.as_ref(),
            compute_final_state: true,
        },
    )?;
    let next_state = match next_state_opt {
        Some(state) => state,
        None => zero_recurrent_state(context, config, batch_size)?,
    };
    Ok((output, next_state))
}

/// Differentiable empty-state Gated DeltaNet forward pass used by `value_and_grad` during `INSERT`.
pub fn forward_linear_attention_empty_state(
    context: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    weights: &LinearAttentionWeights,
    norm_scales: (&MlxArray, &MlxArray),
    block_input: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let batch_size = block_input.shape()[0];
    let token_count = block_input.shape()[1];
    let mixed_qkv = weights.in_proj_qkv.apply(context, block_input)?;
    let output_gate = weights.in_proj_z.apply(context, block_input)?;
    let update_logits = weights.in_proj_b.apply(context, block_input)?;
    let decay_inputs = weights.in_proj_a.apply(context, block_input)?;
    let conv_dim = config.linear_convolution_dimension() as i32;
    let kernel_w = config.linear_conv_kernel_dimension as i32;
    let zero_conv = context.zeros(&[batch_size, kernel_w - 1, conv_dim], mixed_qkv.dtype())?;
    let conv_input = context.concatenate_axis(&[&zero_conv, &mixed_qkv], 1)?;
    let (queries, keys, values) = convolve_and_split_qkv(
        context,
        config,
        &conv_input,
        &weights.conv1d_weight,
        norm_scales,
        token_count,
    )?;
    let update_rates = context.sigmoid(&update_logits)?;
    let recurrent_output = execute_empty_state_gated_delta(
        context,
        config,
        weights,
        (&queries, &keys, &values, &decay_inputs, &update_rates),
    )?;
    epilogue_gated_output(
        context,
        config,
        weights,
        &recurrent_output,
        &output_gate,
        token_count,
    )
}

fn execute_empty_state_gated_delta(
    context: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    weights: &LinearAttentionWeights,
    (queries, keys, values, decay_inputs, update_rates): (
        &MlxArray,
        &MlxArray,
        &MlxArray,
        &MlxArray,
        &MlxArray,
    ),
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let token_count = queries.shape()[1];
    let log_decays = compute_plain_gated_delta_log_decay(
        context,
        &weights.a_log,
        decay_inputs,
        &weights.dt_bias,
    )?;
    if token_count == 1 {
        let decays = context.exp(&log_decays)?;
        let zero_state = zero_recurrent_state(context, config, queries.shape()[0])?;
        let (output, _) = run_gated_delta_sequence(
            context,
            queries,
            keys,
            values,
            &decays,
            update_rates,
            zero_state,
        )?;
        return Ok(output);
    }
    let (output, _) = run_gated_delta_chunkwise(
        context,
        ChunkwiseGatedDeltaInputs {
            queries,
            keys,
            values,
            log_decays: &log_decays,
            update_rates,
            initial_state: None,
            compute_final_state: false,
        },
    )?;
    Ok(output)
}

fn zero_recurrent_state(
    context: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    batch_size: i32,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    Ok(context.zeros(
        &[
            batch_size,
            config.linear_value_head_count as i32,
            config.linear_value_head_dimension as i32,
            config.linear_key_head_dimension as i32,
        ],
        MlxDtype::Float32,
    )?)
}

fn roll_stateful_conv_window(
    context: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    mixed_qkv: &MlxArray,
    layer_state: &mut LinearAttentionState,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let conv_dim = config.linear_convolution_dimension() as i32;
    let kernel_w = config.linear_conv_kernel_dimension as i32;
    let prev_conv = match layer_state.conv_window.take() {
        Some(existing) => existing,
        None => context.zeros(&[1, kernel_w - 1, conv_dim], mixed_qkv.dtype())?,
    };
    let conv_input = context.concatenate_axis(&[&prev_conv, mixed_qkv], 1)?;
    let total_len = conv_input.shape()[1];
    layer_state.conv_window = Some(context.slice(
        &conv_input,
        &[0, total_len - (kernel_w - 1), 0],
        &[1, total_len, conv_dim],
        &[1, 1, 1],
    )?);
    Ok(conv_input)
}

fn compute_plain_gated_delta_log_decay(
    context: &MlxBindingsContext,
    a_log: &MlxArray,
    decay_inputs: &MlxArray,
    dt_bias: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let a_f32 = context.exp(&context.astype(a_log, MlxDtype::Float32)?)?;
    let x_f32 = context.add(
        &context.astype(decay_inputs, MlxDtype::Float32)?,
        &context.astype(dt_bias, MlxDtype::Float32)?,
    )?;
    let zero = context.zeros_like(&x_f32)?;
    let softplus = context.logaddexp(&zero, &x_f32)?;
    Ok(context.negative(&context.multiply(&a_f32, &softplus)?)?)
}

fn convolve_and_split_qkv(
    context: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    conv_input: &MlxArray,
    conv_weight: &MlxArray,
    (query_norm_scale, key_norm_scale): (&MlxArray, &MlxArray),
    token_count: i32,
) -> Result<(MlxArray, MlxArray, MlxArray), Qwen4NgramCompilerError> {
    let batch_size = conv_input.shape()[0];
    let conv_dim = config.linear_convolution_dimension() as i32;
    let weight_cast = if conv_weight.dtype() == conv_input.dtype() {
        conv_weight.retain()?
    } else {
        context.astype(conv_weight, conv_input.dtype())?
    };
    let conv_out = context.silu(&context.conv1d(conv_input, &weight_cast, 1, 0, 1, conv_dim)?)?;
    let k_heads = config.linear_key_head_count as i32;
    let v_heads = config.linear_value_head_count as i32;
    let head_dim = config.linear_key_head_dimension as i32;
    let key_width = k_heads * head_dim;
    let eps = f32::from_bits(config.rms_norm_epsilon_bits);
    let raw_q = context.reshape(
        &slice_last_axis(context, &conv_out, 0, key_width)?,
        &[batch_size, token_count, k_heads, head_dim],
    )?;
    let raw_k = context.reshape(
        &slice_last_axis(context, &conv_out, key_width, key_width * 2)?,
        &[batch_size, token_count, k_heads, head_dim],
    )?;
    let values = context.reshape(
        &slice_last_axis(context, &conv_out, key_width * 2, conv_dim)?,
        &[batch_size, token_count, v_heads, head_dim],
    )?;
    let queries = normalize_gdn_qk_head(context, &raw_q, query_norm_scale, eps)?;
    let keys = normalize_gdn_qk_head(context, &raw_k, key_norm_scale, eps)?;
    Ok((queries, keys, values))
}

/// Mirrors `qwen-model-core`'s Gated DeltaNet Q/K RMSNorm rounding contract: compute inverse RMS
/// in Float32, round the unit-weight normalized activation to `head_tensor.dtype()`, and apply
/// the `1/D` or `1/sqrt(D)` scale in native dtype so logits match fused Metal serving kernels.
fn normalize_gdn_qk_head(
    context: &MlxBindingsContext,
    head_tensor: &MlxArray,
    head_scale: &MlxArray,
    epsilon: f32,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let widened = context.astype(head_tensor, MlxDtype::Float32)?;
    let mean_sq = context.mean_axis(&context.square(&widened)?, -1, true)?;
    let eps_scalar = context.full(&[], epsilon, MlxDtype::Float32)?;
    let inv_rms = context.rsqrt(&context.add(&mean_sq, &eps_scalar)?)?;
    let unit_normed =
        context.astype(&context.multiply(&widened, &inv_rms)?, head_tensor.dtype())?;
    let matched_scale = if head_scale.dtype() == head_tensor.dtype() {
        head_scale.retain()?
    } else {
        context.astype(head_scale, head_tensor.dtype())?
    };
    Ok(context.multiply(&unit_normed, &matched_scale)?)
}

struct PreparedGatedDeltaTensors {
    q_rep: MlxArray,
    k_rep: MlxArray,
    v_f32: MlxArray,
    d_f32: MlxArray,
    u_f32: MlxArray,
    v_heads: i32,
    head_dim: i32,
    out_dtype: MlxDtype,
}

pub(crate) fn run_gated_delta_sequence(
    context: &MlxBindingsContext,
    queries: &MlxArray,
    keys: &MlxArray,
    values: &MlxArray,
    decays: &MlxArray,
    update_rates: &MlxArray,
    mut state: MlxArray,
) -> Result<(MlxArray, MlxArray), Qwen4NgramCompilerError> {
    let token_count = queries.shape()[1];
    let k_heads = queries.shape()[2];
    let v_heads = values.shape()[2];
    let head_dim = queries.shape()[3];
    let repeat_factor = v_heads / k_heads;
    let prepared = PreparedGatedDeltaTensors {
        q_rep: context.repeat_axis(
            &context.astype(queries, MlxDtype::Float32)?,
            repeat_factor,
            2,
        )?,
        k_rep: context.repeat_axis(&context.astype(keys, MlxDtype::Float32)?, repeat_factor, 2)?,
        v_f32: context.astype(values, MlxDtype::Float32)?,
        d_f32: context.astype(decays, MlxDtype::Float32)?,
        u_f32: context.astype(update_rates, MlxDtype::Float32)?,
        v_heads,
        head_dim,
        out_dtype: queries.dtype(),
    };
    let mut step_outputs = Vec::with_capacity(token_count as usize);
    for token_index in 0..token_count {
        let step_out = gated_delta_single_token_step(context, &prepared, token_index, &mut state)?;
        step_outputs.push(step_out);
    }
    let refs: Vec<&MlxArray> = step_outputs.iter().collect();
    Ok((context.concatenate_axis(&refs, 1)?, state))
}

fn gated_delta_single_token_step(
    context: &MlxBindingsContext,
    prepared: &PreparedGatedDeltaTensors,
    token_index: i32,
    state: &mut MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let batch_size = prepared.q_rep.shape()[0];
    let v_heads = prepared.v_heads;
    let head_dim = prepared.head_dim;
    let q_t = slice_4d_token(
        context,
        &prepared.q_rep,
        token_index,
        batch_size,
        v_heads,
        head_dim,
    )?;
    let k_t = slice_4d_token(
        context,
        &prepared.k_rep,
        token_index,
        batch_size,
        v_heads,
        head_dim,
    )?;
    let v_t = slice_4d_token(
        context,
        &prepared.v_f32,
        token_index,
        batch_size,
        v_heads,
        head_dim,
    )?;
    let d_t = slice_3d_gate(
        context,
        &prepared.d_f32,
        token_index,
        &[batch_size, v_heads, 1, 1],
    )?;
    let u_t = slice_3d_gate(
        context,
        &prepared.u_f32,
        token_index,
        &[batch_size, v_heads, 1],
    )?;
    apply_delta_rule_state_update(
        context,
        state,
        (&q_t, &k_t, &v_t, &d_t, &u_t),
        prepared.out_dtype,
    )
}

fn slice_3d_gate(
    context: &MlxBindingsContext,
    tensor_3d: &MlxArray,
    token_index: i32,
    target_shape: &[i32],
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let batch_size = target_shape[0];
    let v_heads = target_shape[1];
    let sliced = context.slice(
        tensor_3d,
        &[0, token_index, 0],
        &[batch_size, token_index + 1, v_heads],
        &[1, 1, 1],
    )?;
    Ok(context.reshape(&sliced, target_shape)?)
}

fn apply_delta_rule_state_update(
    context: &MlxBindingsContext,
    state: &mut MlxArray,
    (q_t, k_t, v_t, d_t, u_t): (&MlxArray, &MlxArray, &MlxArray, &MlxArray, &MlxArray),
    out_dtype: MlxDtype,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let decayed = context.multiply(state, d_t)?;
    let k_exp = context.expand_dims(k_t, 2)?;
    let remembered = context.sum_axis(&context.multiply(&decayed, &k_exp)?, -1, false)?;
    let delta_v = context.multiply(&context.subtract(v_t, &remembered)?, u_t)?;
    *state = context.add(
        &decayed,
        &context.multiply(&k_exp, &context.expand_dims(&delta_v, -1)?)?,
    )?;
    let out_t = context.sum_axis(
        &context.multiply(state, &context.expand_dims(q_t, 2)?)?,
        -1,
        false,
    )?;
    Ok(context.expand_dims(&context.astype(&out_t, out_dtype)?, 1)?)
}

fn slice_4d_token(
    context: &MlxBindingsContext,
    tensor: &MlxArray,
    token_index: i32,
    batch_size: i32,
    v_heads: i32,
    head_dim: i32,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    Ok(context.reshape(
        &context.slice(
            tensor,
            &[0, token_index, 0, 0],
            &[batch_size, token_index + 1, v_heads, head_dim],
            &[1, 1, 1, 1],
        )?,
        &[batch_size, v_heads, head_dim],
    )?)
}

fn epilogue_gated_output(
    context: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    weights: &LinearAttentionWeights,
    recurrent_output: &MlxArray,
    output_gate: &MlxArray,
    token_count: i32,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let batch_size = output_gate.shape()[0];
    let v_heads = config.linear_value_head_count as i32;
    let v_dim = config.linear_value_head_dimension as i32;
    let eps = f32::from_bits(config.rms_norm_epsilon_bits);
    let gate_4d = context.reshape(output_gate, &[batch_size, token_count, v_heads, v_dim])?;
    let normed = context.rms_norm(recurrent_output, &weights.output_norm_weight, eps)?;
    let gated = precise_sigmoid_gate(context, &normed, &gate_4d)?;
    let flat = context.reshape(&gated, &[batch_size, token_count, v_heads * v_dim])?;
    weights.out_proj.apply(context, &flat)
}
