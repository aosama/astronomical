//! Shared 1-lane hybrid Gated DeltaNet + Full Attention forward, kernel-setup,
//! and prefill helpers used by isolated dense text families (`qwen35-dense`
//! and `prism-ternary`).
//!
//! Each family owns its projection weight layout, fusion order, optional
//! activation rotation, and artifact binding, and delegates the common
//! post-projection state machine, kernel initialization, and prefill/logit
//! orchestration here so family crates stay small and duplicate-free.

use engine_core::astro_decoder_state_cache::{
    AstroDecoderStateCacheState, ConvolutionState, FullAttentionKeyValueState,
    GatedDeltaRecurrentState,
};
use mlx_bridge::{MlxArray, MlxDtype};
use model_primitives::PerformanceAttribution;
use model_primitives::gated_delta::gated_delta_inputs::GatedDeltaInputs;
use model_primitives::row_batched_matmul::RowBatchedProjectionError;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::decoder_state::{
    AstroSsdPromptCacheBoundaryCheckpoint, AstroSsdPromptCacheBoundaryCheckpointCollector,
    RequestDecoderStateStack,
};
use crate::execution_error::TextExecutionError;
use crate::layers::full_attention_layer::{
    apply_sdpa_and_output_gate, apply_tree_sdpa_and_output_gate,
};
use crate::layers::gated_delta_layer::{
    apply_gdn_rms_norm_gated_output, run_gdn_convolution_phase,
    run_gdn_sequence_or_checkpoint_with_chunkwise,
};

/// Plain geometry parameters copied from a family's config so
/// `text-generation` stays independent of family config crates.
#[derive(Clone, Copy, Debug)]
pub struct HybridLayerConfig {
    pub layer_count: usize,
    pub hidden_size: usize,
    pub vocabulary_size: usize,
    pub linear_key_head_count: i32,
    pub linear_value_head_count: i32,
    pub linear_head_dim: i32,
    pub linear_value_dim: i32,
    pub linear_conv_kernel_dim: i32,
    pub query_head_count: i32,
    pub kv_head_count: i32,
    pub head_dim: i32,
    pub rotary_dim: i32,
    pub rms_norm_epsilon: f32,
    pub rope_base: f32,
    pub attention_logit_scale: f32,
    pub max_context_tokens: u32,
}

/// Shared projected tensors produced by a family's linear-attention projection
/// path before entering Gated DeltaNet convolution and recurrence.
pub struct HybridLinearProjections {
    pub mixed_qkv: MlxArray,
    pub fused_source: Option<(MlxArray, i32)>,
    pub output_gate: MlxArray,
    pub update_logits: MlxArray,
    pub decay_inputs: MlxArray,
}

impl HybridLinearProjections {
    /// Borrowed fused matrix holding `[in_proj_qkv; ...]` when sibling fusion ran.
    #[must_use]
    pub fn fused_matrix(&self) -> Option<&MlxArray> {
        self.fused_source.as_ref().map(|(combined, _)| combined)
    }
}

/// Borrowed Gated DeltaNet layer parameter tensors shared by both prefill and
/// draft-tree forward helpers.
pub struct GdnLayerParameters<'layer> {
    pub convolution_weight: &'layer MlxArray,
    pub decay_rate_logarithm: &'layer MlxArray,
    pub decay_interval_bias: &'layer MlxArray,
}

/// Output of one prefill chunk with optional `astro_ssd_prompt_cache`
/// boundary checkpoints.
pub struct HybridPrefillChunkOutcome {
    pub logits: MlxArray,
    pub boundary_checkpoints: Vec<AstroSsdPromptCacheBoundaryCheckpoint>,
}

pub use super::hybrid_kernels::{HybridKernelState, is_hybrid_kernel_supported};

/// Converts a row-batched matrix-unit projection error into the shared text
/// execution error surface.
pub fn map_row_batched_projection_error(error: RowBatchedProjectionError) -> TextExecutionError {
    TextExecutionError::from(MlxRuntimeError::RuntimeOperation {
        operation: "project rows through register-ordered matmul",
        description: error.to_string(),
    })
}

/// Slices the trailing axis of `array` over `[start, end)`.
pub fn slice_last_axis(
    runtime: &MlxRuntime,
    array: &MlxArray,
    start: i32,
    end: i32,
) -> Result<MlxArray, TextExecutionError> {
    let shape = array.shape();
    let mut starts = vec![0; shape.len()];
    let mut stops = shape.clone();
    let last = shape.len() - 1;
    starts[last] = start;
    stops[last] = end;
    let strides = vec![1; shape.len()];
    Ok(runtime.slice(array, &starts, &stops, &strides)?)
}

/// Runs the post-projection Gated DeltaNet convolution, recurrence, and
/// optional boundary checkpointing for a single 1-lane layer.
#[allow(clippy::too_many_arguments)]
pub fn run_hybrid_linear_attention_core(
    runtime: &MlxRuntime,
    kernels: &HybridKernelState,
    config: HybridLayerConfig,
    projected: &HybridLinearProjections,
    params: GdnLayerParameters<'_>,
    token_count: i32,
    layer_index: usize,
    convolution_state: &mut ConvolutionState,
    recurrent_state: &mut GatedDeltaRecurrentState,
    boundary_collector: Option<&mut AstroSsdPromptCacheBoundaryCheckpointCollector>,
    attribution: &mut PerformanceAttribution,
) -> Result<MlxArray, TextExecutionError> {
    let checkpoint_tokens = boundary_collector
        .as_ref()
        .map(|collector| collector.completed_prefill_chunk_tokens().to_vec());
    let checkpoint_interval = boundary_collector
        .as_ref()
        .map(|collector| collector.checkpoint_interval_token_count());
    let (queries, keys, values, conv_boundaries) = run_gdn_convolution_phase(
        runtime,
        &kernels.gdn_convolution_geometry(config),
        convolution_state,
        &projected.mixed_qkv,
        projected.fused_matrix(),
        params.convolution_weight,
        token_count,
        checkpoint_tokens.as_deref(),
        attribution,
    )?;
    let (update_rates, decays) = kernels.compute_gdn_rates(
        runtime,
        projected,
        params.decay_rate_logarithm,
        params.decay_interval_bias,
    )?;
    let current_state = recurrent_state.current_or_zero(runtime)?;
    let checkpoint_plan = checkpoint_tokens.as_deref().zip(checkpoint_interval);
    let (recurrent_output, next_state, rec_boundaries) =
        run_gdn_sequence_or_checkpoint_with_chunkwise(
            runtime,
            kernels.gdn_chunkwise_nax_kernels.as_ref(),
            kernels.gdn_sequence_kernel.as_ref(),
            kernels.gdn_checkpoint_kernel.as_ref(),
            &GatedDeltaInputs::new(
                &queries,
                &keys,
                &values,
                &decays,
                &update_rates,
                &current_state,
            ),
            checkpoint_plan,
        )?;
    recurrent_state.set_next(next_state);
    if let Some(collector) = boundary_collector {
        collector.record_linear_attention_layer(layer_index, conv_boundaries, rec_boundaries)?;
    }
    Ok(recurrent_output)
}

/// Applies the gated RMSNorm output stage prior to the linear-attention
/// output projection.
#[allow(clippy::too_many_arguments)]
pub fn compute_hybrid_gdn_gated_output(
    runtime: &MlxRuntime,
    kernels: &HybridKernelState,
    config: HybridLayerConfig,
    recurrent_output: &MlxArray,
    output_gate: &MlxArray,
    fused_source: Option<&(MlxArray, i32)>,
    norm_weight: &MlxArray,
    token_count: i32,
) -> Result<MlxArray, TextExecutionError> {
    apply_gdn_rms_norm_gated_output(
        runtime,
        &kernels.compiled_elementwise_graphs,
        kernels.fused_norm_rope_and_gate_kernels.as_ref(),
        recurrent_output,
        output_gate,
        fused_source.map(|(combined, offset)| (combined, *offset)),
        false,
        norm_weight,
        config.rms_norm_epsilon,
        token_count,
        config.linear_value_dim,
        false,
    )
}

/// Updates the KV cache and runs causal SDPA + output gating for a single
/// 1-lane full-attention layer.
#[allow(clippy::too_many_arguments)]
pub fn run_hybrid_full_attention_sdpa(
    runtime: &MlxRuntime,
    kernels: &HybridKernelState,
    config: HybridLayerConfig,
    rotated_queries: &MlxArray,
    rotated_keys: &MlxArray,
    transposed_values: &MlxArray,
    output_gate: &MlxArray,
    attention: &mut FullAttentionKeyValueState,
) -> Result<MlxArray, TextExecutionError> {
    let (active_keys, active_values) =
        HybridKernelState::fetch_active_kv(attention, runtime, rotated_keys, transposed_values)?;
    Ok(apply_sdpa_and_output_gate(
        runtime,
        &kernels.compiled_elementwise_graphs,
        kernels.row_exact_tree_attention_kernels.as_ref(),
        kernels.causal_prefill_sdpa_d256_kernel.as_ref(),
        rotated_queries,
        attention,
        &active_keys,
        &active_values,
        output_gate,
        config.attention_logit_scale,
    )?)
}

/// Updates the KV cache and runs tree SDPA + output gating for a single
/// 1-lane full-attention layer.
#[allow(clippy::too_many_arguments)]
pub fn run_hybrid_tree_full_attention_sdpa(
    runtime: &MlxRuntime,
    kernels: &HybridKernelState,
    config: HybridLayerConfig,
    tree_rows: &engine_core::speculative_decoding::tree_rows::TreeRows,
    row_chains: &model_primitives::gated_delta::gated_delta_tree::UploadedTreeRowChains,
    context_offset: i32,
    rotated_queries: &MlxArray,
    rotated_keys: &MlxArray,
    transposed_values: &MlxArray,
    output_gate: &MlxArray,
    attention: &mut FullAttentionKeyValueState,
) -> Result<MlxArray, TextExecutionError> {
    let (active_keys, active_values) =
        HybridKernelState::fetch_active_kv(attention, runtime, rotated_keys, transposed_values)?;
    apply_tree_sdpa_and_output_gate(
        runtime,
        &kernels.compiled_elementwise_graphs,
        kernels.row_exact_tree_attention_kernels.as_ref(),
        rotated_queries,
        attention,
        &active_keys,
        &active_values,
        output_gate,
        tree_rows,
        row_chains,
        context_offset,
        config.attention_logit_scale,
    )
}

/// Splits an interleaved `[..., query_heads * 2 * head_dim]` projection into
/// `(queries, output_gate)`.
pub fn split_interleaved_query_and_gate(
    runtime: &MlxRuntime,
    q_full: &MlxArray,
    token_count: i32,
    query_heads: i32,
    head_dim: i32,
) -> Result<(MlxArray, MlxArray), TextExecutionError> {
    let grouped = runtime.reshape(q_full, &[-1, token_count, query_heads, 2, head_dim])?;
    let batch = grouped.shape()[0];
    let q = runtime.reshape(
        &runtime.slice(
            &grouped,
            &[0, 0, 0, 0, 0],
            &[batch, token_count, query_heads, 1, head_dim],
            &[1, 1, 1, 1, 1],
        )?,
        &[batch, token_count, query_heads, head_dim],
    )?;
    let gate = runtime.reshape(
        &runtime.slice(
            &grouped,
            &[0, 0, 0, 1, 0],
            &[batch, token_count, query_heads, 2, head_dim],
            &[1, 1, 1, 1, 1],
        )?,
        &[batch, token_count, query_heads * head_dim],
    )?;
    Ok((q, gate))
}

/// Hook trait implemented by 1-lane hybrid text models so chunked prefill,
/// boundary checkpointing, and logits projection live once in
/// `text-generation`.
pub trait HybridLayerForwardModel {
    fn runtime(&self) -> &MlxRuntime;
    fn runtime_mut(&mut self) -> &mut MlxRuntime;
    fn hybrid_config(&self) -> HybridLayerConfig;
    fn hybrid_kernels(&self) -> &HybridKernelState;
    fn boundary_tensor_count(&self) -> usize;
    fn final_normalization_weight(&self) -> &MlxArray;
    fn embed_token_array(&self, indices: &MlxArray) -> Result<MlxArray, TextExecutionError>;
    fn project_output_head(
        &self,
        normalized_hidden: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError>;
    #[allow(clippy::too_many_arguments)]
    fn forward_hybrid_layer(
        &self,
        hidden_states: &MlxArray,
        token_count: i32,
        rope_offset_tokens: i32,
        layer_index: usize,
        layer_state: &mut AstroDecoderStateCacheState,
        boundary_collector: Option<&mut AstroSsdPromptCacheBoundaryCheckpointCollector>,
        attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError>;
}

pub fn embed_hybrid_tokens<M: HybridLayerForwardModel + ?Sized>(
    model: &M,
    token_ids: &[u32],
) -> Result<MlxArray, TextExecutionError> {
    let token_i32: Vec<i32> = token_ids.iter().map(|&id| id as i32).collect();
    let indices = model
        .runtime()
        .array_from_i32(&token_i32, &[1, token_ids.len() as i32])?;
    model.embed_token_array(&indices)
}

pub(super) fn checked_chunk_count_and_offset(
    token_len: usize,
    position_offset: u32,
) -> Result<(i32, i32), TextExecutionError> {
    let count = i32::try_from(token_len).map_err(|_| TextExecutionError::InvalidInput {
        description: "token chunk length exceeds int32",
    })?;
    let offset = i32::try_from(position_offset).map_err(|_| TextExecutionError::InvalidInput {
        description: "rope offset exceeds int32",
    })?;
    Ok((count, offset))
}

pub fn forward_hybrid_chunk_lazy<M: HybridLayerForwardModel + ?Sized>(
    model: &M,
    token_ids: &[u32],
    position_offset: u32,
    decoder_state: &mut RequestDecoderStateStack,
    mut boundary_collector: Option<&mut AstroSsdPromptCacheBoundaryCheckpointCollector>,
    attribution: &mut PerformanceAttribution,
) -> Result<MlxArray, TextExecutionError> {
    let (token_count, rope_offset) =
        checked_chunk_count_and_offset(token_ids.len(), position_offset)?;
    let mut hidden = embed_hybrid_tokens(model, token_ids)?;
    for idx in 0..model.hybrid_config().layer_count {
        let state = decoder_state
            .layer_mut(idx)
            .ok_or(TextExecutionError::MissingDecoderLayerWeights { layer_index: idx })?;
        hidden = model.forward_hybrid_layer(
            &hidden,
            token_count,
            rope_offset,
            idx,
            state,
            boundary_collector.as_deref_mut(),
            attribution,
        )?;
    }
    final_hybrid_vocabulary_logits(model, &hidden, token_count)
}

pub fn forward_hybrid_chunk<M: HybridLayerForwardModel + ?Sized>(
    model: &M,
    token_ids: &[u32],
    position_offset: u32,
    decoder_state: &mut RequestDecoderStateStack,
) -> Result<MlxArray, TextExecutionError> {
    let mut attribution = PerformanceAttribution::disabled();
    let logits = forward_hybrid_chunk_lazy(
        model,
        token_ids,
        position_offset,
        decoder_state,
        None,
        &mut attribution,
    )?;
    model.runtime().evaluate_arrays(&[&logits])?;
    Ok(logits)
}

pub use super::hybrid_serving_stretch::{
    HybridServingStretchOutcome, HybridTapCaptureSpec, collect_hybrid_generation_evaluation_arrays,
    forward_hybrid_serving_stretch, prefill_hybrid_chunk_state_only,
};

pub fn prefill_hybrid_chunk_with_boundary_checkpoints<M: HybridLayerForwardModel + ?Sized>(
    model: &M,
    token_ids: &[u32],
    position_offset: u32,
    decoder_state: &mut RequestDecoderStateStack,
    boundary_positions: Vec<usize>,
    checkpoint_interval_tokens: usize,
    attribution: &mut PerformanceAttribution,
) -> Result<HybridPrefillChunkOutcome, TextExecutionError> {
    let initial_hidden = embed_hybrid_tokens(model, token_ids)?;
    let stretch_outcome = forward_hybrid_serving_stretch(
        model,
        initial_hidden,
        token_ids.len(),
        position_offset,
        decoder_state,
        Some((boundary_positions, checkpoint_interval_tokens)),
        None,
        true,
        attribution,
    )?;
    let logits = stretch_outcome
        .final_logits
        .ok_or(TextExecutionError::InvalidInput {
            description: "checkpointed prefill requested final logits",
        })?;
    model.runtime().evaluate_arrays(&[&logits])?;
    Ok(HybridPrefillChunkOutcome {
        logits,
        boundary_checkpoints: stretch_outcome.boundary_checkpoints,
    })
}

pub fn final_hybrid_vocabulary_logits<M: HybridLayerForwardModel + ?Sized>(
    model: &M,
    hidden_states: &MlxArray,
    token_count: i32,
) -> Result<MlxArray, TextExecutionError> {
    let hidden_size = hidden_states.shape()[2];
    let last_hidden = model.runtime().slice(
        hidden_states,
        &[0, token_count - 1, 0],
        &[1, token_count, hidden_size],
        &[1, 1, 1],
    )?;
    normalized_hybrid_vocabulary_logits_for_every_row(model, &last_hidden)
}

pub fn normalized_hybrid_vocabulary_logits_for_every_row<M: HybridLayerForwardModel + ?Sized>(
    model: &M,
    hidden_states: &MlxArray,
) -> Result<MlxArray, TextExecutionError> {
    let config = model.hybrid_config();
    let normalized = model.runtime().rms_norm(
        hidden_states,
        model.final_normalization_weight(),
        config.rms_norm_epsilon,
    )?;
    let raw_logits = model.project_output_head(&normalized)?;
    if raw_logits.dtype() == MlxDtype::Float32 {
        Ok(raw_logits)
    } else {
        Ok(model.runtime().astype(&raw_logits, MlxDtype::Float32)?)
    }
}

/// Runs the shared SwiGLU MLP residual body given closures that obtain
/// `(gate, up)` and project the activated rows through `down_proj`.
pub fn forward_hybrid_mlp_with(
    runtime: &MlxRuntime,
    kernels: &HybridKernelState,
    project_gate_up: impl FnOnce() -> Result<(MlxArray, MlxArray), TextExecutionError>,
    project_down: impl FnOnce(&MlxArray) -> Result<MlxArray, TextExecutionError>,
) -> Result<MlxArray, TextExecutionError> {
    let (gate, up) = project_gate_up()?;
    let activated = runtime.apply_compiled_swiglu(&kernels.compiled_swiglu, &gate, &up)?;
    project_down(&activated)
}

/// Runs the shared RMSNorm + attention + residual + RMSNorm + MLP + residual
/// skeleton for one 1-lane hybrid decoder layer.
pub fn forward_hybrid_decoder_layer_with<A>(
    runtime: &MlxRuntime,
    hidden_states: &MlxArray,
    input_norm_weight: &MlxArray,
    post_attention_norm_weight: &MlxArray,
    rms_norm_epsilon: f32,
    run_attention: impl FnOnce(&MlxArray) -> Result<(MlxArray, A), TextExecutionError>,
    run_mlp: impl FnOnce(&MlxArray) -> Result<MlxArray, TextExecutionError>,
) -> Result<(MlxArray, A), TextExecutionError> {
    let norm_input = runtime.rms_norm(hidden_states, input_norm_weight, rms_norm_epsilon)?;
    let (attn_output, aux) = run_attention(&norm_input)?;
    let attn_residual = runtime.add(hidden_states, &attn_output)?;
    let norm_attn =
        runtime.rms_norm(&attn_residual, post_attention_norm_weight, rms_norm_epsilon)?;
    let mlp_output = run_mlp(&norm_attn)?;
    Ok((runtime.add(&attn_residual, &mlp_output)?, aux))
}
