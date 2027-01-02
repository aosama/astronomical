//! Semi-AR block-causal chained drafting passes (Pass 1 and Pass 2) for
//! `SemiARBlockCausalDFlash2` checkpoints (e.g. `plotarmordev/Temet-Inkling-2-Mini`).
//!
//! Pass 0 runs the standard 8-row DFlash2 block (`[anchor, mask × 7]`) against
//! the verified target context ring. When Pass 0 finishes with high cumulative
//! reach, Pass 1 and Pass 2 extend the draft chain to 15 and 23 proposals in a
//! single target verify pass without mutating the verified context ring.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::drafter_attention::{HeadShaper, project_attended_heads};
use super::drafter_configuration::DFlashDrafterConfiguration;
use super::drafter_context_state::{DrafterContextStates, DrafterLayerContextState};
use super::drafter_forward::{DFlashDraftTarget, in_weights_dtype, swiglu};
use super::drafter_weights::{
    DFlashDrafterWeights, DrafterLayerWeights, GroupedConvolutionWeights,
    SemiArTokenInjectorWeights,
};

/// Cross-pass transient state carried from Pass 1 into Pass 2 within one round.
/// Discarded when the round ends so verified context states stay untouched.
pub struct SemiArPassState {
    pub block_start_position: i32,
    committed_kv_pass1: Vec<(MlxArray, MlxArray)>,
    conv_carry_pass1: Vec<[MlxArray; 4]>,
}

impl SemiArPassState {
    #[must_use]
    pub fn for_block_start(block_start_position: i32) -> Self {
        Self {
            block_start_position,
            committed_kv_pass1: Vec::new(),
            conv_carry_pass1: Vec::new(),
        }
    }
}

struct SemiArLayerOutput {
    hidden_rows: MlxArray,
    saved_kv: Option<(MlxArray, MlxArray)>,
    saved_conv: Option<[MlxArray; 4]>,
}

/// Runs Semi-AR chained pass `pass_index` (`1` or `2`), returning the final
/// normalized hidden rows `[1, block_size, H]` for the newly drafted block `D_m`.
#[allow(clippy::too_many_arguments)]
pub fn semi_ar_chained_hidden_rows(
    runtime: &MlxRuntime,
    weights: &DFlashDrafterWeights,
    configuration: &DFlashDrafterConfiguration,
    target: &dyn DFlashDraftTarget,
    context_states: &DrafterContextStates,
    pass_state: &mut SemiArPassState,
    pass_index: usize,
    committed_token_ids: &[u32],
    save_carry_for_next_pass: bool,
) -> Result<MlxArray, MlxRuntimeError> {
    let injector = validate_semi_ar_pass(weights, configuration, pass_index, committed_token_ids)?;
    let mut hidden_rows = build_injected_block_input(
        runtime,
        weights,
        configuration,
        target,
        injector,
        committed_token_ids,
        pass_index == 1,
    )?;
    let block_position = pass_state.block_start_position
        + i32::try_from((pass_index - 1) * configuration.block_size as usize).unwrap_or(0);
    let mut next_kv = Vec::new();
    let mut next_conv = Vec::new();
    for (layer_index, (layer, context_state)) in weights
        .layers
        .iter()
        .zip(context_states.layers.iter())
        .enumerate()
    {
        let prior_kv = (pass_index == 2)
            .then(|| pass_state.committed_kv_pass1.get(layer_index))
            .flatten();
        let prior_conv = (pass_index == 2)
            .then(|| pass_state.conv_carry_pass1.get(layer_index))
            .flatten();
        let step = run_semi_ar_layer(
            runtime,
            layer,
            weights,
            configuration,
            context_state,
            &hidden_rows,
            block_position,
            prior_kv,
            prior_conv,
            save_carry_for_next_pass,
        )?;
        hidden_rows = step.hidden_rows;
        if let Some(kv) = step.saved_kv {
            next_kv.push(kv);
        }
        if let Some(conv) = step.saved_conv {
            next_conv.push(conv);
        }
    }
    if save_carry_for_next_pass {
        pass_state.committed_kv_pass1 = next_kv;
        pass_state.conv_carry_pass1 = next_conv;
    }
    normalize_draft_half(runtime, weights, configuration, &hidden_rows)
}

fn validate_semi_ar_pass<'weights>(
    weights: &'weights DFlashDrafterWeights,
    configuration: &DFlashDrafterConfiguration,
    pass_index: usize,
    committed_token_ids: &[u32],
) -> Result<&'weights SemiArTokenInjectorWeights, MlxRuntimeError> {
    if !(1..=2).contains(&pass_index)
        || committed_token_ids.len() != configuration.block_size as usize
    {
        return Err(MlxRuntimeError::RuntimeOperation {
            operation: "run Semi-AR chained drafter pass",
            description: "pass_index must be 1 or 2 with block_size committed tokens".to_owned(),
        });
    }
    weights
        .token_injector
        .as_ref()
        .ok_or_else(|| MlxRuntimeError::RuntimeOperation {
            operation: "run Semi-AR chained drafter pass",
            description: "drafter weights do not include tok_injector tensors".to_owned(),
        })
}

fn normalize_draft_half(
    runtime: &MlxRuntime,
    weights: &DFlashDrafterWeights,
    configuration: &DFlashDrafterConfiguration,
    hidden_rows: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    let block_i32 = configuration.block_size;
    let draft_rows = runtime.slice(
        hidden_rows,
        &[0, block_i32, 0],
        &[1, 2 * block_i32, configuration.hidden_size],
        &[1, 1, 1],
    )?;
    Ok(runtime.rms_norm(
        &draft_rows,
        &weights.final_normalization,
        configuration.rms_norm_epsilon,
    )?)
}

fn build_injected_block_input(
    runtime: &MlxRuntime,
    weights: &DFlashDrafterWeights,
    configuration: &DFlashDrafterConfiguration,
    target: &dyn DFlashDraftTarget,
    injector: &SemiArTokenInjectorWeights,
    committed_token_ids: &[u32],
    skip_slot0: bool,
) -> Result<MlxArray, MlxRuntimeError> {
    let block_i32 = configuration.block_size;
    let hidden = configuration.hidden_size;
    let mut all_ids = Vec::with_capacity(committed_token_ids.len() + 1);
    all_ids.extend_from_slice(committed_token_ids);
    all_ids.push(configuration.mask_token_id);
    let embedded_all = in_weights_dtype(
        runtime,
        weights,
        target.embedded_host_token_ids(runtime, &all_ids)?,
    )?;
    let token_emb = runtime.slice(
        &embedded_all,
        &[0, 0, 0],
        &[1, block_i32, hidden],
        &[1, 1, 1],
    )?;
    let mask_row = runtime.slice(
        &embedded_all,
        &[0, block_i32, 0],
        &[1, block_i32 + 1, hidden],
        &[1, 1, 1],
    )?;
    let blended = blend_injected_tokens(runtime, injector, &token_emb, &mask_row)?;
    let committed_block = if skip_slot0 {
        replace_slot0_with_anchor(runtime, &token_emb, &blended, block_i32, hidden)?
    } else {
        blended
    };
    let mask_block = runtime.broadcast_to(&mask_row, &[1, block_i32, hidden])?;
    Ok(runtime.concatenate_axis(&[&committed_block, &mask_block], 1)?)
}

fn blend_injected_tokens(
    runtime: &MlxRuntime,
    injector: &SemiArTokenInjectorWeights,
    token_emb: &MlxArray,
    mask_row: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    let work_dtype = token_emb.dtype();
    let projected = injector.token_projection.forward(runtime, token_emb)?;
    let adapted_f32 = add_in_f32(runtime, token_emb, &projected)?;
    let tok_gate = tanh_gate_f32(runtime, &injector.token_gate)?;
    let mask_weight = complement_tanh_gate_f32(runtime, &injector.mask_gate)?;
    let mask_term =
        runtime.multiply(&mask_weight, &runtime.astype(mask_row, MlxDtype::Float32)?)?;
    let token_term = runtime.multiply(&tok_gate, &adapted_f32)?;
    Ok(runtime.astype(&runtime.add(&mask_term, &token_term)?, work_dtype)?)
}

fn add_in_f32(
    runtime: &MlxRuntime,
    lhs: &MlxArray,
    rhs: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    Ok(runtime.add(
        &runtime.astype(lhs, MlxDtype::Float32)?,
        &runtime.astype(rhs, MlxDtype::Float32)?,
    )?)
}

fn tanh_gate_f32(runtime: &MlxRuntime, gate: &MlxArray) -> Result<MlxArray, MlxRuntimeError> {
    Ok(runtime.tanh(&runtime.astype(gate, MlxDtype::Float32)?)?)
}

fn complement_tanh_gate_f32(
    runtime: &MlxRuntime,
    gate: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    let one = runtime.array_from_f32(&[1.0_f32], &[1])?;
    let squashed = tanh_gate_f32(runtime, gate)?;
    Ok(runtime.subtract(&one, &squashed)?)
}

fn replace_slot0_with_anchor(
    runtime: &MlxRuntime,
    token_emb: &MlxArray,
    blended: &MlxArray,
    block_i32: i32,
    hidden: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let slot0 = runtime.slice(token_emb, &[0, 0, 0], &[1, 1, hidden], &[1, 1, 1])?;
    let tail = runtime.slice(blended, &[0, 1, 0], &[1, block_i32, hidden], &[1, 1, 1])?;
    Ok(runtime.concatenate_axis(&[&slot0, &tail], 1)?)
}

#[allow(clippy::too_many_arguments)]
fn run_semi_ar_layer(
    runtime: &MlxRuntime,
    layer: &DrafterLayerWeights,
    weights: &DFlashDrafterWeights,
    configuration: &DFlashDrafterConfiguration,
    context_state: &DrafterLayerContextState,
    layer_input: &MlxArray,
    block_position: i32,
    prior_committed_kv: Option<&(MlxArray, MlxArray)>,
    prior_conv_carry: Option<&[MlxArray; 4]>,
    save_carry_for_next_pass: bool,
) -> Result<SemiArLayerOutput, MlxRuntimeError> {
    let epsilon = configuration.rms_norm_epsilon;
    let convolutions =
        layer
            .convolutions
            .as_ref()
            .ok_or_else(|| MlxRuntimeError::RuntimeOperation {
                operation: "run Semi-AR layer",
                description: "Semi-AR layer requires DFlash2 dynamic convolutions".to_owned(),
            })?;
    let norm_attn = runtime.rms_norm(layer_input, &layer.input_normalization, epsilon)?;
    let (attn_in, attn_dyn) = semi_ar_conv_with_carry(
        runtime,
        &convolutions.attention,
        &norm_attn,
        None,
        0,
        prior_conv_carry.map(|carry| &carry[0]),
    )?;
    let (attended, saved_kv) = semi_ar_block_causal_attention(
        runtime,
        layer,
        configuration,
        context_state,
        &attn_in,
        block_position,
        prior_committed_kv,
        save_carry_for_next_pass,
    )?;
    let (attn_out, _) = semi_ar_conv_with_carry(
        runtime,
        &convolutions.attention,
        &attended,
        Some(&attn_dyn),
        1,
        prior_conv_carry.map(|carry| &carry[1]),
    )?;
    let after_attn = runtime.add(layer_input, &attn_out)?;
    let (hidden_rows, norm_mlp, mlp_raw) = run_semi_ar_mlp(
        runtime,
        layer,
        weights,
        &convolutions.mlp,
        &after_attn,
        epsilon,
        prior_conv_carry,
    )?;
    let saved_conv = if save_carry_for_next_pass {
        Some(capture_layer_conv_carry(
            runtime,
            [&norm_attn, &attended, &norm_mlp, &mlp_raw],
            configuration.block_size - 1,
            configuration.hidden_size,
        )?)
    } else {
        None
    };
    Ok(SemiArLayerOutput {
        hidden_rows,
        saved_kv,
        saved_conv,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_semi_ar_mlp(
    runtime: &MlxRuntime,
    layer: &DrafterLayerWeights,
    weights: &DFlashDrafterWeights,
    mlp_conv: &GroupedConvolutionWeights,
    after_attn: &MlxArray,
    epsilon: f32,
    prior_conv_carry: Option<&[MlxArray; 4]>,
) -> Result<(MlxArray, MlxArray, MlxArray), MlxRuntimeError> {
    let norm_mlp = runtime.rms_norm(after_attn, &layer.post_attention_normalization, epsilon)?;
    let (mlp_in, mlp_dyn) = semi_ar_conv_with_carry(
        runtime,
        mlp_conv,
        &norm_mlp,
        None,
        0,
        prior_conv_carry.map(|carry| &carry[2]),
    )?;
    let mlp_raw = swiglu(runtime, layer, &weights.compiled_swiglu, &mlp_in)?;
    let (mlp_out, _) = semi_ar_conv_with_carry(
        runtime,
        mlp_conv,
        &mlp_raw,
        Some(&mlp_dyn),
        1,
        prior_conv_carry.map(|carry| &carry[3]),
    )?;
    let layer_out = runtime.add(after_attn, &mlp_out)?;
    Ok((layer_out, norm_mlp, mlp_raw))
}

fn capture_layer_conv_carry(
    runtime: &MlxRuntime,
    sites: [&MlxArray; 4],
    carry_row: i32,
    hidden: i32,
) -> Result<[MlxArray; 4], MlxRuntimeError> {
    Ok([
        slice_single_row(runtime, sites[0], carry_row, hidden)?,
        slice_single_row(runtime, sites[1], carry_row, hidden)?,
        slice_single_row(runtime, sites[2], carry_row, hidden)?,
        slice_single_row(runtime, sites[3], carry_row, hidden)?,
    ])
}

fn slice_single_row(
    runtime: &MlxRuntime,
    rows: &MlxArray,
    row_index: i32,
    hidden: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    Ok(runtime.slice(
        rows,
        &[0, row_index, 0],
        &[1, row_index + 1, hidden],
        &[1, 1, 1],
    )?)
}

fn semi_ar_conv_with_carry(
    runtime: &MlxRuntime,
    conv: &GroupedConvolutionWeights,
    rows: &MlxArray,
    precomputed_kernels: Option<&MlxArray>,
    stage: i32,
    carry_row: Option<&MlxArray>,
) -> Result<(MlxArray, MlxArray), MlxRuntimeError> {
    let token_count = rows.shape()[1];
    let predicted =
        predict_or_reuse_conv_kernels(runtime, conv, rows, precomputed_kernels, token_count)?;
    let (tap0, tap1) = expand_conv_stage_taps(runtime, conv, &predicted, stage, token_count)?;
    let prev_rows = shifted_prev_conv_rows(
        runtime,
        rows,
        carry_row,
        token_count,
        conv.shape.channel_count,
    )?;
    let output = runtime.add(
        &runtime.multiply(&tap0, rows)?,
        &runtime.multiply(&tap1, &prev_rows)?,
    )?;
    Ok((output, predicted))
}

fn predict_or_reuse_conv_kernels(
    runtime: &MlxRuntime,
    conv: &GroupedConvolutionWeights,
    rows: &MlxArray,
    precomputed_kernels: Option<&MlxArray>,
    token_count: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    if let Some(existing) = precomputed_kernels {
        return Ok(existing.retain()?);
    }
    let flat = conv.kernel_projection.forward(runtime, rows)?;
    Ok(runtime.reshape(
        &flat,
        &[
            1,
            token_count,
            2,
            conv.shape.kernel_size,
            conv.shape.group_count(),
        ],
    )?)
}

fn shifted_prev_conv_rows(
    runtime: &MlxRuntime,
    rows: &MlxArray,
    carry_row: Option<&MlxArray>,
    token_count: i32,
    hidden: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let prev_prefix = match carry_row {
        Some(carry) => carry.retain()?,
        None => runtime.zeros(&[1, 1, hidden], rows.dtype())?,
    };
    let prev_tail = runtime.slice(rows, &[0, 0, 0], &[1, token_count - 1, hidden], &[1, 1, 1])?;
    Ok(runtime.concatenate_axis(&[&prev_prefix, &prev_tail], 1)?)
}

fn expand_conv_stage_taps(
    runtime: &MlxRuntime,
    conv: &GroupedConvolutionWeights,
    predicted: &MlxArray,
    stage: i32,
    token_count: i32,
) -> Result<(MlxArray, MlxArray), MlxRuntimeError> {
    let hidden = conv.shape.channel_count;
    let group_count = conv.shape.group_count();
    let group_size = conv.shape.group_size;
    let kernel_size = conv.shape.kernel_size;
    let stage_dyn = runtime.slice(
        predicted,
        &[0, 0, stage, 0, 0],
        &[1, token_count, stage + 1, kernel_size, group_count],
        &[1, 1, 1, 1, 1],
    )?;
    let stage_dyn = runtime.broadcast_to(
        &runtime.reshape(&stage_dyn, &[1, token_count, kernel_size, group_count, 1])?,
        &[1, token_count, kernel_size, group_count, group_size],
    )?;
    let stage_dyn = runtime.reshape(&stage_dyn, &[1, token_count, kernel_size, hidden])?;
    let stage_base = runtime.reshape(
        &runtime.slice(
            &conv.base_kernel,
            &[stage, 0, 0],
            &[stage + 1, kernel_size, hidden],
            &[1, 1, 1],
        )?,
        &[1, 1, kernel_size, hidden],
    )?;
    let combined = runtime.add(&stage_base, &stage_dyn)?;
    let tap0 = runtime.reshape(
        &runtime.slice(
            &combined,
            &[0, 0, 0, 0],
            &[1, token_count, 1, hidden],
            &[1, 1, 1, 1],
        )?,
        &[1, token_count, hidden],
    )?;
    let tap1 = runtime.reshape(
        &runtime.slice(
            &combined,
            &[0, 0, 1, 0],
            &[1, token_count, 2, hidden],
            &[1, 1, 1, 1],
        )?,
        &[1, token_count, hidden],
    )?;
    Ok((tap0, tap1))
}

#[allow(clippy::too_many_arguments)]
fn semi_ar_block_causal_attention(
    runtime: &MlxRuntime,
    layer: &DrafterLayerWeights,
    configuration: &DFlashDrafterConfiguration,
    context_state: &DrafterLayerContextState,
    block_rows: &MlxArray,
    block_position: i32,
    prior_committed_kv: Option<&(MlxArray, MlxArray)>,
    save_committed_kv: bool,
) -> Result<(MlxArray, Option<(MlxArray, MlxArray)>), MlxRuntimeError> {
    let total_rows = block_rows.shape()[1];
    let head_shaper = HeadShaper {
        runtime,
        configuration,
    };
    let queries = head_shaper.project_queries(layer, block_rows, block_position)?;
    let (block_keys, block_values) =
        head_shaper.project_layer_kv(layer, block_rows, block_position)?;
    let saved_kv = slice_committed_kv_if_requested(
        runtime,
        configuration,
        &block_keys,
        &block_values,
        save_committed_kv,
    )?;
    let kept_kv = context_state.unrolled_kept_kv(runtime)?;
    let (all_keys, all_values, prefix_count) = concat_semi_ar_kv(
        runtime,
        kept_kv.as_ref(),
        prior_committed_kv,
        (&block_keys, &block_values),
    )?;
    let mask = build_block_causal_additive_mask(
        runtime,
        prefix_count,
        configuration.block_size,
        configuration.sliding_window,
        queries.dtype(),
    )?;
    let scale = (configuration.head_dimension as f32).powf(-0.5);
    let attended = runtime.masked_scaled_dot_product_attention(
        &queries,
        &all_keys,
        &all_values,
        scale,
        &mask,
    )?;
    let output = project_attended_heads(runtime, layer, configuration, &attended, total_rows)?;
    Ok((output, saved_kv))
}

fn slice_committed_kv_if_requested(
    runtime: &MlxRuntime,
    configuration: &DFlashDrafterConfiguration,
    block_keys: &MlxArray,
    block_values: &MlxArray,
    save_committed_kv: bool,
) -> Result<Option<(MlxArray, MlxArray)>, MlxRuntimeError> {
    if !save_committed_kv {
        return Ok(None);
    }
    let kv_heads = configuration.key_value_head_count;
    let block_i32 = configuration.block_size;
    let head_dim = configuration.head_dimension;
    let keys = runtime.slice(
        block_keys,
        &[0, 0, 0, 0],
        &[1, kv_heads, block_i32, head_dim],
        &[1, 1, 1, 1],
    )?;
    let values = runtime.slice(
        block_values,
        &[0, 0, 0, 0],
        &[1, kv_heads, block_i32, head_dim],
        &[1, 1, 1, 1],
    )?;
    Ok(Some((keys, values)))
}

fn concat_semi_ar_kv(
    runtime: &MlxRuntime,
    kept_kv: Option<&(MlxArray, MlxArray)>,
    prior_committed_kv: Option<&(MlxArray, MlxArray)>,
    (block_keys, block_values): (&MlxArray, &MlxArray),
) -> Result<(MlxArray, MlxArray, i32), MlxRuntimeError> {
    let mut key_parts: Vec<&MlxArray> = Vec::with_capacity(3);
    let mut val_parts: Vec<&MlxArray> = Vec::with_capacity(3);
    let mut prefix_count = 0_i32;
    for pair in [kept_kv, prior_committed_kv].into_iter().flatten() {
        prefix_count += pair.0.shape()[2];
        key_parts.push(&pair.0);
        val_parts.push(&pair.1);
    }
    key_parts.push(block_keys);
    val_parts.push(block_values);
    let all_keys = if key_parts.len() == 1 {
        block_keys.retain()?
    } else {
        runtime.concatenate_axis(&key_parts, 2)?
    };
    let all_values = if val_parts.len() == 1 {
        block_values.retain()?
    } else {
        runtime.concatenate_axis(&val_parts, 2)?
    };
    Ok((all_keys, all_values, prefix_count))
}

fn build_block_causal_additive_mask(
    runtime: &MlxRuntime,
    prefix_count: i32,
    block_size: i32,
    sliding_window: Option<i32>,
    dtype: MlxDtype,
) -> Result<MlxArray, MlxRuntimeError> {
    let query_count = 2 * block_size;
    let total_keys = prefix_count + query_count;
    let mask_values = block_causal_mask_values(prefix_count, block_size, sliding_window);
    let mask_f32 = runtime.array_from_f32(&mask_values, &[query_count, total_keys])?;
    if dtype == MlxDtype::Float32 {
        Ok(mask_f32)
    } else {
        Ok(runtime.astype(&mask_f32, dtype)?)
    }
}

/// Host-side mask value builder (`16 × <=2072` floats), testable without GPU.
pub(crate) fn block_causal_mask_values(
    prefix_count: i32,
    block_size: i32,
    sliding_window: Option<i32>,
) -> Vec<f32> {
    let query_count = 2 * block_size;
    let total_keys = prefix_count + query_count;
    let mut values = vec![0.0_f32; (query_count * total_keys) as usize];
    for q in 0..query_count {
        let q_pos = prefix_count + q;
        let in_committed_half = q < block_size;
        let row_offset = (q * total_keys) as usize;
        for k in 0..total_keys {
            let masked_future_block = in_committed_half && k >= prefix_count + block_size;
            let masked_window = sliding_window.is_some_and(|window| q_pos - k >= window);
            if masked_future_block || masked_window {
                values[row_offset + k as usize] = f32::NEG_INFINITY;
            }
        }
    }
    values
}

#[cfg(test)]
mod tests {
    use super::block_causal_mask_values;

    #[test]
    fn should_build_block_causal_mask_hiding_draft_half_from_committed_half_and_enforcing_window() {
        let mask = block_causal_mask_values(4, 2, Some(6));
        assert_eq!(mask.len(), 32);
        assert_eq!(mask[0], 0.0);
        assert_eq!(mask[5], 0.0);
        assert!(mask[6].is_infinite() && mask[6].is_sign_negative());
        assert!(mask[7].is_infinite() && mask[7].is_sign_negative());
        let row2 = &mask[16..24];
        assert!(row2[0].is_infinite() && row2[0].is_sign_negative());
        assert_eq!(row2[1], 0.0);
        assert_eq!(row2[7], 0.0);
        let no_prefix = block_causal_mask_values(0, 2, None);
        assert_eq!(
            no_prefix[0..4],
            [0.0, 0.0, f32::NEG_INFINITY, f32::NEG_INFINITY]
        );
        assert_eq!(no_prefix[8..12], [0.0, 0.0, 0.0, 0.0]);
    }
}
