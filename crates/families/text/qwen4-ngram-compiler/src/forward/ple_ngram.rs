//! Layer-1 PLE (`Qwen4ExpPLELayer`) N-gram lookup, 4-lane relevance gating, and dilated convolution.

use mlx_bridge::{MlxArray, MlxBindingsContext, MlxDtype};
use qwen4_ngram_store::config::Qwen4CheckpointConfig;
use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;

use crate::error::Qwen4NgramCompilerError;
use crate::forward::norms_and_lanes::{dilated_depthwise_conv1d_silu, grouped_rms_norm};
use crate::weights::PleLayerWeights;

/// Captured per-token 4-lane relevance gate scores (`[tokens][4]`) from Layer 1's PLE pass.
#[derive(Clone, Debug, Default)]
pub struct PleForwardDiagnostics {
    pub lane_gates_by_token: Vec<[f32; 4]>,
}

/// Stateful rolling context and convolution window for Layer 1's N-gram block.
pub struct PleSessionState {
    pub ngram_context: Vec<u32>,
    pub conv_window: Option<MlxArray>,
}

impl PleSessionState {
    #[must_use]
    pub fn new(initial_context: Vec<u32>) -> Self {
        Self {
            ngram_context: initial_context,
            conv_window: None,
        }
    }
}

/// Outputs from Layer-1 PLE key/query relevance scoring and value gating.
pub struct PleGatedProjection {
    pub flat_gated_values: MlxArray,
    pub lane_gates: MlxArray,
    pub scaled_alignment_scores: MlxArray,
}

/// Inputs for stateful Layer-1 PLE execution.
pub struct StatefulPleInputs<'a> {
    pub config: &'a Qwen4CheckpointConfig,
    pub ple_weights: &'a PleLayerWeights,
    pub ngram_store: &'a NgramShardFileStore,
    pub lanes: &'a MlxArray,
    pub forward_token_ids: &'a [u32],
    pub ablate_all_ngram_rows: bool,
    pub capture_diagnostics: bool,
}

/// Applies Layer 1's N-gram lookup and gated residual addition during stateful inference or probing.
pub fn forward_ple_stateful(
    context: &MlxBindingsContext,
    inputs: StatefulPleInputs<'_>,
    ple_state: &mut PleSessionState,
) -> Result<(MlxArray, Option<PleForwardDiagnostics>), Qwen4NgramCompilerError> {
    let token_count = inputs.forward_token_ids.len() as i32;
    let emb_width = inputs.config.ngram_embedding_width as i32;
    let hash_tables = inputs.ngram_store.hash_tables();
    let row_ids = hash_tables.row_ids(&ple_state.ngram_context, inputs.forward_token_ids);
    ple_state.ngram_context =
        hash_tables.next_context(&ple_state.ngram_context, inputs.forward_token_ids);
    let scaled_embeddings = if inputs.ablate_all_ngram_rows {
        context.zeros(&[1, token_count, emb_width], inputs.lanes.dtype())?
    } else {
        let host_floats = inputs
            .ngram_store
            .gather_scaled_token_embeddings(&row_ids)?;
        let f32_arr = MlxArray::from_f32(&host_floats, &[1, token_count, emb_width])?;
        context.astype(&f32_arr, inputs.lanes.dtype())?
    };
    let (updated_lanes, diagnostics, _) = apply_ple_from_embeddings(
        context,
        inputs.config,
        inputs.ple_weights,
        inputs.lanes,
        &scaled_embeddings,
        &mut ple_state.conv_window,
        inputs.capture_diagnostics,
    )?;
    Ok((updated_lanes, diagnostics))
}

/// Applies Layer 1's N-gram math from pre-assembled `[batch, tokens, emb_width]` embeddings.
pub fn forward_ple_from_empty_state(
    context: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    ple_weights: &PleLayerWeights,
    lanes: &MlxArray,
    scaled_embeddings: &MlxArray,
) -> Result<(MlxArray, MlxArray), Qwen4NgramCompilerError> {
    let mut empty_conv_window = None;
    let (updated_lanes, _, alignment_scores) = apply_ple_from_embeddings(
        context,
        config,
        ple_weights,
        lanes,
        scaled_embeddings,
        &mut empty_conv_window,
        false,
    )?;
    let batch_size = lanes.shape()[0];
    let token_count = lanes.shape()[1];
    let lane_count = config.residual_lane_count as i32;
    let scores_2d = context.reshape(&alignment_scores, &[batch_size * token_count, lane_count])?;
    Ok((
        updated_lanes,
        context.astype(&scores_2d, MlxDtype::Float32)?,
    ))
}

fn apply_ple_from_embeddings(
    context: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    ple_weights: &PleLayerWeights,
    lanes: &MlxArray,
    scaled_embeddings: &MlxArray,
    conv_window: &mut Option<MlxArray>,
    capture_diagnostics: bool,
) -> Result<(MlxArray, Option<PleForwardDiagnostics>, MlxArray), Qwen4NgramCompilerError> {
    let projection =
        compute_ple_gated_values(context, config, ple_weights, lanes, scaled_embeddings)?;
    let diagnostics = if capture_diagnostics {
        Some(read_lane_gate_diagnostics(context, &projection.lane_gates)?)
    } else {
        None
    };
    let contribution = convolve_and_sum_ple_gated_values(
        context,
        config,
        ple_weights,
        &projection.flat_gated_values,
        conv_window,
    )?;
    Ok((
        context.add(lanes, &contribution)?,
        diagnostics,
        projection.scaled_alignment_scores,
    ))
}

/// Computes Layer 1's full post-convolution residual output `Y = flat_gated_values + convolved`
/// (`arXiv:2601.07372` Eq. 5 & `arXiv:2610.10533` App. A.3.2 Eq. 26) and alignment scores from empty state.
pub fn compute_ple_residual_contribution(
    context: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    ple_weights: &PleLayerWeights,
    lanes: &MlxArray,
    scaled_embeddings: &MlxArray,
) -> Result<(MlxArray, MlxArray), Qwen4NgramCompilerError> {
    let projection =
        compute_ple_gated_values(context, config, ple_weights, lanes, scaled_embeddings)?;
    let mut empty_window = None;
    let contribution = convolve_and_sum_ple_gated_values(
        context,
        config,
        ple_weights,
        &projection.flat_gated_values,
        &mut empty_window,
    )?;
    Ok((contribution, projection.scaled_alignment_scores))
}

fn convolve_and_sum_ple_gated_values(
    context: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    ple_weights: &PleLayerWeights,
    flat_gated_values: &MlxArray,
    conv_window: &mut Option<MlxArray>,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let epsilon = f32::from_bits(config.rms_norm_epsilon_bits);
    let batch_size = flat_gated_values.shape()[0];
    let hidden_size = config.hidden_size as i32;
    let lane_width = flat_gated_values.shape()[2];
    let dilation = config.ngram_size as i32;
    let window_len = (config.ngram_convolution_kernel_size as i32 - 1) * dilation;
    let normalized_gated = grouped_rms_norm(
        context,
        flat_gated_values,
        &ple_weights.conv_norm_scale,
        hidden_size,
        epsilon,
    )?;
    let prev_win = match conv_window.take() {
        Some(existing) => existing,
        None => context.zeros(
            &[batch_size, window_len, lane_width],
            normalized_gated.dtype(),
        )?,
    };
    let conv_input = context.concatenate_axis(&[&prev_win, &normalized_gated], 1)?;
    let total_len = conv_input.shape()[1];
    let next_win = context.slice(
        &conv_input,
        &[0, total_len - window_len, 0],
        &[batch_size, total_len, lane_width],
        &[1, 1, 1],
    )?;
    *conv_window = Some(next_win);
    let convolved =
        dilated_depthwise_conv1d_silu(context, &conv_input, &ple_weights.conv_weight, dilation)?;
    Ok(context.add(flat_gated_values, &convolved)?)
}

/// Computes gated values, 4-lane relevance gates, and pre-nonlinearity alignment scores for Layer 1.
pub fn compute_ple_gated_values(
    context: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    ple_weights: &PleLayerWeights,
    lanes: &MlxArray,
    scaled_embeddings: &MlxArray,
) -> Result<PleGatedProjection, Qwen4NgramCompilerError> {
    let batch_size = lanes.shape()[0];
    let hidden_size = config.hidden_size as i32;
    let lane_count = config.residual_lane_count as i32;
    let token_count = lanes.shape()[1];
    let scaled_alignment_scores =
        compute_ple_alignment_scores(context, config, ple_weights, lanes, scaled_embeddings)?;
    let lane_gates = signed_sqrt_sigmoid_gates(context, &scaled_alignment_scores)?;
    let projected_values = ple_weights
        .value_projection
        .apply(context, scaled_embeddings)?;
    let expanded_vals = context.expand_dims(&projected_values, -2)?;
    let gated = context.multiply(&lane_gates, &expanded_vals)?;
    let flat_gated_values =
        context.reshape(&gated, &[batch_size, token_count, lane_count * hidden_size])?;
    Ok(PleGatedProjection {
        flat_gated_values,
        lane_gates,
        scaled_alignment_scores,
    })
}

fn compute_ple_alignment_scores(
    context: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    ple_weights: &PleLayerWeights,
    lanes: &MlxArray,
    scaled_embeddings: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let batch_size = lanes.shape()[0];
    let hidden_size = config.hidden_size as i32;
    let lane_shape = [
        batch_size,
        lanes.shape()[1],
        config.residual_lane_count as i32,
        hidden_size,
    ];
    let epsilon = f32::from_bits(config.rms_norm_epsilon_bits);
    let raw_keys = ple_weights
        .key_projection
        .apply(context, scaled_embeddings)?;
    let keys = grouped_rms_norm(
        context,
        &raw_keys,
        &ple_weights.key_norm_scale,
        hidden_size,
        epsilon,
    )?;
    let queries = grouped_rms_norm(
        context,
        lanes,
        &ple_weights.query_norm_scale,
        hidden_size,
        epsilon,
    )?;
    let dot_scores = context.sum_axis(
        &context.multiply(
            &context.reshape(&keys, &lane_shape)?,
            &context.reshape(&queries, &lane_shape)?,
        )?,
        -1,
        true,
    )?;
    Ok(context.multiply_scalar(&dot_scores, (hidden_size as f32).sqrt().recip())?)
}

fn signed_sqrt_sigmoid_gates(
    context: &MlxBindingsContext,
    scaled_alignment_scores: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let floor = context.full(&[], 1e-6_f32, scaled_alignment_scores.dtype())?;
    let root_mag =
        context.sqrt(&context.maximum(&context.abs(scaled_alignment_scores)?, &floor)?)?;
    Ok(context.sigmoid(&context.multiply(&context.sign(scaled_alignment_scores)?, &root_mag)?)?)
}

fn read_lane_gate_diagnostics(
    context: &MlxBindingsContext,
    gates_tensor: &MlxArray,
) -> Result<PleForwardDiagnostics, Qwen4NgramCompilerError> {
    let gates_f32 = context.astype(gates_tensor, MlxDtype::Float32)?;
    let flat = gates_f32.to_vec_f32()?;
    let mut per_token = Vec::with_capacity(flat.len() / 4);
    for &four_lanes in flat.as_chunks::<4>().0 {
        per_token.push(four_lanes);
    }
    Ok(PleForwardDiagnostics {
        lane_gates_by_token: per_token,
    })
}
