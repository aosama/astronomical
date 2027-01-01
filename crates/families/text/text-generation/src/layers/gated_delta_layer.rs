//! Pure post-projection Gated DeltaNet helpers over `ConvolutionState` and
//! `GatedDeltaRecurrentState`.

use engine_core::astro_decoder_state_cache::{
    ConvolutionState, GatedDeltaRecurrentState, PendingGatedDeltaRankACommit,
};
use mlx_bridge::{MlxArray, MlxCompiledElementwiseGraphs, MlxMetalKernel};
use model_primitives::PerformanceAttribution;
use model_primitives::PerformanceOperation;
use model_primitives::gated_delta::gated_delta_chunkwise_nax::GatedDeltaChunkwiseNaxKernels;
use model_primitives::gated_delta::gated_delta_inputs::GatedDeltaInputs;
use model_primitives::gated_delta::gated_delta_step::evaluate_linear_attention_section;
use model_primitives::gated_delta::gated_delta_tree::{
    UploadedTreeRowChains, qwen3_5_gated_delta_fold_deltas, qwen3_5_gated_delta_tree_fused_commit,
    qwen3_5_gated_delta_tree_with_deltas,
};
use model_primitives::gated_delta::gdn_decode_prework_kernel::{
    KEPT_STATE_ROW_COUNT, is_gdn_decode_prework_eligible, qwen3_5_gdn_decode_prework,
    select_prework_qkv_source,
};
use model_primitives::gated_delta::gdn_tree_prework_kernel::{
    GdnTreePreworkInputs, is_gdn_tree_prework_eligible, qwen3_5_gdn_tree_prework,
};
use model_primitives::gated_delta::{gated_delta_boundary_checkpoints, gated_delta_sequence};
use runtime_integration::MlxRuntime;

use crate::execution_error::TextExecutionError;
use crate::speculative::draft_session::is_contiguous_row_prefix;

/// Geometry and kernel handles for post-projection Gated DeltaNet convolution.
pub struct GdnConvolutionGeometry<'a> {
    pub key_head_count: i32,
    pub value_head_count: i32,
    pub head_dimension: i32,
    pub convolution_kernel_dimension: i32,
    pub rms_norm_epsilon: f32,
    pub query_norm_scale: &'a MlxArray,
    pub key_norm_scale: &'a MlxArray,
    pub inverse_head_dim_scale: &'a MlxArray,
    pub inverse_sqrt_head_dim_scale: &'a MlxArray,
    pub compiled_elementwise_graphs: &'a MlxCompiledElementwiseGraphs,
    pub decode_prework_kernel: Option<&'a MlxMetalKernel>,
    pub tree_prework_kernel: Option<&'a MlxMetalKernel>,
}

/// Ensures the depthwise conv1d weight is in MLX `[output, kernel, input]` layout.
pub fn normalize_gdn_convolution_weight(
    runtime: &MlxRuntime,
    convolution_weight: &MlxArray,
    output_channel_count: i32,
    convolution_kernel_width: i32,
) -> Result<MlxArray, TextExecutionError> {
    let execution_shape = [output_channel_count, convolution_kernel_width, 1];
    let published_pytorch_shape = [output_channel_count, 1, convolution_kernel_width];
    let actual_weight_shape = convolution_weight.shape();
    if actual_weight_shape == execution_shape {
        return Ok(convolution_weight.retain()?);
    }
    if actual_weight_shape == published_pytorch_shape {
        return Ok(runtime.transpose_axes(convolution_weight, &[0, 2, 1])?);
    }
    Err(TextExecutionError::InvalidTensor {
        tensor_name: "linear_attention.conv1d.weight".to_owned(),
        description: "convolution weight shape is neither the MLX nor published PyTorch layout",
    })
}

/// Computes DeltaNet update rates and compiled per-step decay factors for any
/// token count (prefill, decode, or draft-tree verification).
pub fn compute_gdn_rates_and_decays(
    runtime: &MlxRuntime,
    compiled_elementwise_graphs: &MlxCompiledElementwiseGraphs,
    update_logits: &MlxArray,
    decay_inputs: &MlxArray,
    decay_rate_logarithm: &MlxArray,
    decay_interval_bias: &MlxArray,
) -> Result<(MlxArray, MlxArray), TextExecutionError> {
    let update_rates = runtime.sigmoid(update_logits)?;
    let decays = runtime.apply_compiled_gated_delta_decay(
        compiled_elementwise_graphs,
        decay_rate_logarithm,
        decay_inputs,
        decay_interval_bias,
    )?;
    Ok((update_rates, decays))
}

/// Runs depthwise conv1d, SiLU, q/k/v split, and scaled RMS norms over a
/// prepared convolution input window.
pub fn gdn_convolution_to_normalized_heads(
    runtime: &MlxRuntime,
    geometry: &GdnConvolutionGeometry<'_>,
    convolution_input: &MlxArray,
    convolution_weight: &MlxArray,
    token_count: i32,
    performance_attribution: &mut PerformanceAttribution,
) -> Result<(MlxArray, MlxArray, MlxArray), TextExecutionError> {
    let convolution_channels =
        (2 * geometry.key_head_count + geometry.value_head_count) * geometry.head_dimension;
    let convolution_output = runtime.conv1d(
        convolution_input,
        convolution_weight,
        1,
        0,
        1,
        convolution_channels,
    )?;
    gdn_normalized_heads_from_convolution(
        runtime,
        geometry,
        &convolution_output,
        token_count,
        performance_attribution,
    )
}

/// Everything after depthwise convolution: SiLU, q/k/v split, and both scaled
/// RMS norms.
pub fn gdn_normalized_heads_from_convolution(
    runtime: &MlxRuntime,
    geometry: &GdnConvolutionGeometry<'_>,
    convolution_output: &MlxArray,
    token_count: i32,
    performance_attribution: &mut PerformanceAttribution,
) -> Result<(MlxArray, MlxArray, MlxArray), TextExecutionError> {
    let key_dim = geometry.key_head_count * geometry.head_dimension;
    let conv_dim = key_dim * 2 + geometry.value_head_count * geometry.head_dimension;
    let activated =
        runtime.apply_compiled_silu(geometry.compiled_elementwise_graphs, convolution_output)?;
    evaluate_linear_attention_section(
        runtime,
        performance_attribution,
        PerformanceOperation::PrefillLinearAttentionConvolutionGraphicsProcessorCompletionWait,
        &[&activated],
        token_count,
    )?;
    let queries = slice_reshape_heads(
        runtime,
        &activated,
        (0, key_dim),
        (
            token_count,
            geometry.key_head_count,
            geometry.head_dimension,
        ),
    )?;
    let keys = slice_reshape_heads(
        runtime,
        &activated,
        (key_dim, key_dim * 2),
        (
            token_count,
            geometry.key_head_count,
            geometry.head_dimension,
        ),
    )?;
    let values = slice_reshape_heads(
        runtime,
        &activated,
        (key_dim * 2, conv_dim),
        (
            token_count,
            geometry.value_head_count,
            geometry.head_dimension,
        ),
    )?;
    let queries = runtime.rms_norm(
        &queries,
        geometry.query_norm_scale,
        geometry.rms_norm_epsilon,
    )?;
    let keys = runtime.rms_norm(&keys, geometry.key_norm_scale, geometry.rms_norm_epsilon)?;
    Ok((queries, keys, values))
}

/// Runs the DeltaNet convolution phase (uncheckpointed or boundary-checkpointed),
/// taking the fused `gdn_decode_prework` kernel on eligible decode steps and
/// the composed conv1d+SiLU+RMSNorm path otherwise.
#[allow(clippy::too_many_arguments)]
pub fn run_gdn_convolution_phase(
    runtime: &MlxRuntime,
    geometry: &GdnConvolutionGeometry<'_>,
    convolution_state: &mut ConvolutionState,
    mixed_qkv: &MlxArray,
    fused_combined_qkv_source: Option<&MlxArray>,
    convolution_weight_raw: &MlxArray,
    token_count: i32,
    completed_prefill_chunk_tokens: Option<&[i32]>,
    performance_attribution: &mut PerformanceAttribution,
) -> Result<(MlxArray, MlxArray, MlxArray, Vec<MlxArray>), TextExecutionError> {
    let convolution_weight = normalize_gdn_convolution_weight(
        runtime,
        convolution_weight_raw,
        mixed_qkv.shape()[2],
        geometry.convolution_kernel_dimension,
    )?;
    let prework_qkv_source = select_prework_qkv_source(mixed_qkv, fused_combined_qkv_source);
    let prework_kernel = (geometry.convolution_kernel_dimension == KEPT_STATE_ROW_COUNT + 1)
        .then_some(geometry.decode_prework_kernel)
        .flatten();
    let eligible = is_gdn_decode_prework_eligible(
        prework_kernel,
        token_count,
        mixed_qkv.dtype(),
        geometry.head_dimension,
    );
    match completed_prefill_chunk_tokens {
        Some(boundaries) => {
            let prework_state = if eligible {
                Some(convolution_state.current_or_zero(runtime, mixed_qkv.dtype())?)
            } else {
                None
            };
            let checkpoint_update = convolution_state.update_with_boundary_checkpoints(
                runtime,
                mixed_qkv,
                token_count,
                boundaries,
            )?;
            let (q, k, v) = if let Some(state_array) = prework_state {
                apply_fused_prework(
                    runtime,
                    geometry,
                    convolution_state,
                    prework_qkv_source,
                    &state_array,
                    &convolution_weight,
                )?
            } else {
                gdn_convolution_to_normalized_heads(
                    runtime,
                    geometry,
                    &checkpoint_update.convolution_input,
                    &convolution_weight,
                    token_count,
                    performance_attribution,
                )?
            };
            Ok((q, k, v, checkpoint_update.boundary_convolution_states))
        }
        None => {
            let (q, k, v) = if eligible {
                let state_array = convolution_state.current_or_zero(runtime, mixed_qkv.dtype())?;
                apply_fused_prework(
                    runtime,
                    geometry,
                    convolution_state,
                    prework_qkv_source,
                    &state_array,
                    &convolution_weight,
                )?
            } else {
                let convolution_input =
                    convolution_state.update(runtime, mixed_qkv, token_count)?;
                gdn_convolution_to_normalized_heads(
                    runtime,
                    geometry,
                    &convolution_input,
                    &convolution_weight,
                    token_count,
                    performance_attribution,
                )?
            };
            Ok((q, k, v, Vec::new()))
        }
    }
}

/// Runs the DeltaNet convolution prework over draft-tree rows using the fused
/// `gdn_tree_prework` kernel when eligible, or composed gather+conv1d otherwise.
#[allow(clippy::too_many_arguments)]
pub fn run_gdn_tree_convolution_phase(
    runtime: &MlxRuntime,
    geometry: &GdnConvolutionGeometry<'_>,
    convolution_state: &ConvolutionState,
    mixed_qkv: &MlxArray,
    fused_combined_qkv_source: Option<&MlxArray>,
    convolution_weight_raw: &MlxArray,
    convolution_windows: &MlxArray,
    row_count: i32,
    performance_attribution: &mut PerformanceAttribution,
) -> Result<(MlxArray, MlxArray, MlxArray), TextExecutionError> {
    let channel_count = mixed_qkv.shape()[2];
    let convolution_weight = normalize_gdn_convolution_weight(
        runtime,
        convolution_weight_raw,
        channel_count,
        geometry.convolution_kernel_dimension,
    )?;
    if is_gdn_tree_prework_eligible(
        geometry.tree_prework_kernel,
        row_count,
        mixed_qkv.dtype(),
        geometry.head_dimension,
        geometry.convolution_kernel_dimension,
    ) {
        let state_rows = convolution_state.current_or_zero(runtime, mixed_qkv.dtype())?;
        let prework_qkv_source = select_prework_qkv_source(mixed_qkv, fused_combined_qkv_source);
        let fused = qwen3_5_gdn_tree_prework(
            runtime,
            geometry
                .tree_prework_kernel
                .expect("tree prework eligibility proved the kernel is retained"),
            &GdnTreePreworkInputs {
                key_head_count: geometry.key_head_count,
                value_head_count: geometry.value_head_count,
                head_dimension: geometry.head_dimension,
                mixed_queries_keys_values: prework_qkv_source,
                convolution_state: &state_rows,
                convolution_weight: &convolution_weight,
                convolution_windows,
                query_scale: geometry.inverse_head_dim_scale,
                key_scale: geometry.inverse_sqrt_head_dim_scale,
            },
        )?;
        return Ok((fused.queries, fused.keys, fused.values));
    }
    let state_rows = convolution_state.current_or_zero(runtime, mixed_qkv.dtype())?;
    let sources = runtime.concatenate_axis(&[&state_rows, mixed_qkv], 1)?;
    let windows = runtime.reshape(
        &runtime.take_axis(&sources, convolution_windows, 1)?,
        &[
            row_count,
            geometry.convolution_kernel_dimension,
            channel_count,
        ],
    )?;
    let convolved = runtime.conv1d(&windows, &convolution_weight, 1, 0, 1, channel_count)?;
    let convolved = runtime.reshape(&convolved, &[1, row_count, channel_count])?;
    gdn_normalized_heads_from_convolution(
        runtime,
        geometry,
        &convolved,
        row_count,
        performance_attribution,
    )
}

/// Runs the sequential (or boundary-checkpointed) gated-delta recurrence.
pub fn run_gdn_sequence_or_checkpoint(
    runtime: &MlxRuntime,
    sequence_kernel: Option<&MlxMetalKernel>,
    checkpoint_kernel: Option<&MlxMetalKernel>,
    inputs: &GatedDeltaInputs<'_>,
    checkpoint_plan: Option<(&[i32], i32)>,
) -> Result<(MlxArray, MlxArray, Vec<MlxArray>), TextExecutionError> {
    run_gdn_sequence_or_checkpoint_with_chunkwise(
        runtime,
        None,
        sequence_kernel,
        checkpoint_kernel,
        inputs,
        checkpoint_plan,
    )
}

/// Runs gated-delta recurrence with optional 3-stage chunkwise WY NAX/simdgroup
/// prefill dispatch for both uncheckpointed and boundary-checkpointed spans.
pub fn run_gdn_sequence_or_checkpoint_with_chunkwise(
    runtime: &MlxRuntime,
    chunkwise_kernels: Option<&GatedDeltaChunkwiseNaxKernels>,
    sequence_kernel: Option<&MlxMetalKernel>,
    checkpoint_kernel: Option<&MlxMetalKernel>,
    inputs: &GatedDeltaInputs<'_>,
    checkpoint_plan: Option<(&[i32], i32)>,
) -> Result<(MlxArray, MlxArray, Vec<MlxArray>), TextExecutionError> {
    if let Some((completed_tokens, interval_tokens)) = checkpoint_plan {
        if let Some(chunkwise) = chunkwise_kernels
            && let Some(chunkwise_result) = chunkwise.run_with_boundary_checkpoints_if_supported(
                runtime,
                sequence_kernel,
                inputs,
                completed_tokens,
                interval_tokens,
            )?
        {
            return Ok((
                chunkwise_result.sequence_outputs,
                chunkwise_result.next_recurrent_state,
                chunkwise_result.recurrent_boundary_states,
            ));
        }
        let checkpoint_result =
            gated_delta_boundary_checkpoints::qwen3_5_gated_delta_sequence_with_boundary_checkpoints(
                runtime,
                checkpoint_kernel,
                inputs,
                completed_tokens,
                interval_tokens,
            )?;
        return Ok((
            checkpoint_result.sequence_outputs,
            checkpoint_result.next_recurrent_state,
            checkpoint_result.recurrent_boundary_states,
        ));
    }
    if let Some(chunkwise) = chunkwise_kernels
        && let Some((sequence_outputs, next_state)) =
            chunkwise.run_if_supported(runtime, sequence_kernel, inputs)?
    {
        return Ok((sequence_outputs, next_state, Vec::new()));
    }
    let (sequence_outputs, next_state) =
        gated_delta_sequence::qwen3_5_gated_delta_sequence(runtime, sequence_kernel, inputs)?;
    Ok((sequence_outputs, next_state, Vec::new()))
}

/// Runs the gated-delta recurrence over draft-tree rows, taking the
/// prologue-fused lazy-commit kernel when pending commit tensors match dtype.
pub fn run_gdn_tree_recurrence(
    runtime: &MlxRuntime,
    tree_kernel: &MlxMetalKernel,
    fused_commit_kernel: Option<&MlxMetalKernel>,
    (queries, keys, values): (&MlxArray, &MlxArray, &MlxArray),
    (decays, update_rates): (&MlxArray, &MlxArray),
    row_chains: &UploadedTreeRowChains,
    recurrent_state: &mut GatedDeltaRecurrentState,
) -> Result<(MlxArray, MlxArray), TextExecutionError> {
    if let Some(fused_kernel) = fused_commit_kernel
        && recurrent_state
            .pending_lazy_commit()
            .is_some_and(|pending| pending.keys.dtype() == queries.dtype())
        && let Some(pending) = recurrent_state.take_pending_lazy_commit()
    {
        let (outputs, deltas, committed_base) = qwen3_5_gated_delta_tree_fused_commit(
            runtime,
            fused_kernel,
            &GatedDeltaInputs {
                queries,
                keys,
                values,
                decays,
                update_rates,
                recurrent_state: &pending.base_state,
            },
            &pending,
            row_chains,
        )?;
        recurrent_state.set_next(committed_base);
        return Ok((outputs, deltas));
    }
    let starting_state = recurrent_state.current_or_zero(runtime)?;
    Ok(qwen3_5_gated_delta_tree_with_deltas(
        runtime,
        tree_kernel,
        &GatedDeltaInputs {
            queries,
            keys,
            values,
            decays,
            update_rates,
            recurrent_state: &starting_state,
        },
        row_chains,
    )?)
}

/// Commits the kept draft-tree rows into `convolution_state` and
/// `recurrent_state` using zero-copy prefix slicing when kept rows are `0..k`.
#[allow(clippy::too_many_arguments)]
pub fn commit_gdn_tree_state(
    runtime: &MlxRuntime,
    fold_deltas_kernel: &MlxMetalKernel,
    mixed_qkv: &MlxArray,
    (keys, decays, deltas): (MlxArray, MlxArray, MlxArray),
    kept_row_positions: &[usize],
    kept_rows: &MlxArray,
    stage_lazy_prologue_commit: bool,
    (convolution_state, recurrent_state): (&mut ConvolutionState, &mut GatedDeltaRecurrentState),
) -> Result<(), TextExecutionError> {
    let kept_count = kept_rows.shape()[0];
    let kept_convolution_inputs = if is_contiguous_row_prefix(kept_row_positions) {
        let channel_count = mixed_qkv.shape()[2];
        runtime.slice(
            mixed_qkv,
            &[0, 0, 0],
            &[1, kept_count, channel_count],
            &[1, 1, 1],
        )?
    } else {
        runtime.take_axis(mixed_qkv, kept_rows, 1)?
    };
    convolution_state.update(runtime, &kept_convolution_inputs, kept_count)?;
    let base_state = recurrent_state.current_or_zero(runtime)?;
    let pending = PendingGatedDeltaRankACommit {
        base_state,
        keys,
        decays,
        deltas,
        kept_rows: kept_rows.retain()?,
    };
    let folded_state = qwen3_5_gated_delta_fold_deltas(runtime, fold_deltas_kernel, &pending)?;
    if stage_lazy_prologue_commit {
        recurrent_state.set_next_with_lazy_commit(folded_state, pending);
    } else {
        recurrent_state.set_next(folded_state);
    }
    Ok(())
}

/// Applies RMSNorm and SiLU output gating to the gated-delta recurrence output
/// before the family's `out_proj`. Uses the fused Metal kernel when available.
#[allow(clippy::too_many_arguments)]
pub fn apply_gdn_rms_norm_gated_output(
    runtime: &MlxRuntime,
    compiled_elementwise_graphs: &MlxCompiledElementwiseGraphs,
    fused_kernels: Option<&model_primitives::fused_norm_rope_gate::FusedNormRopeAndGateKernels>,
    recurrent_output: &MlxArray,
    output_gate: &MlxArray,
    fused_gate_source: Option<(&MlxArray, i32)>,
    is_contiguous_output_gate: bool,
    normalization_weight: &MlxArray,
    rms_norm_epsilon: f32,
    token_count: i32,
    linear_value_dimension: i32,
    gates_with_sigmoid: bool,
) -> Result<MlxArray, TextExecutionError> {
    if let Some(kernels) = fused_kernels
        && let Some(fused_gated) = try_fused_gdn_rms_norm_gated_output(
            runtime,
            kernels,
            recurrent_output,
            output_gate,
            fused_gate_source,
            is_contiguous_output_gate,
            normalization_weight,
            gates_with_sigmoid,
        )?
    {
        return Ok(fused_gated);
    }
    let normalized = runtime.rms_norm(recurrent_output, normalization_weight, rms_norm_epsilon)?;
    let gated = apply_composed_gdn_gate(
        runtime,
        compiled_elementwise_graphs,
        &normalized,
        output_gate,
        gates_with_sigmoid,
    )?;
    Ok(runtime.reshape(&gated, &[-1, token_count, linear_value_dimension])?)
}

#[allow(clippy::too_many_arguments)]
fn try_fused_gdn_rms_norm_gated_output(
    runtime: &MlxRuntime,
    kernels: &model_primitives::fused_norm_rope_gate::FusedNormRopeAndGateKernels,
    recurrent_output: &MlxArray,
    output_gate: &MlxArray,
    fused_gate_source: Option<(&MlxArray, i32)>,
    is_contiguous_output_gate: bool,
    normalization_weight: &MlxArray,
    gates_with_sigmoid: bool,
) -> Result<Option<MlxArray>, TextExecutionError> {
    let fused_gated = match fused_gate_source {
        Some((combined, gate_column_offset)) => kernels.try_rms_norm_gated_output_from_fused(
            runtime,
            recurrent_output,
            combined,
            gate_column_offset,
            normalization_weight,
            gates_with_sigmoid,
        )?,
        None if is_contiguous_output_gate => kernels.try_rms_norm_gated_output_contiguous(
            runtime,
            recurrent_output,
            output_gate,
            normalization_weight,
            gates_with_sigmoid,
        )?,
        None => kernels.try_rms_norm_gated_output(
            runtime,
            recurrent_output,
            output_gate,
            normalization_weight,
            gates_with_sigmoid,
        )?,
    };
    Ok(fused_gated)
}

fn apply_composed_gdn_gate(
    runtime: &MlxRuntime,
    compiled_elementwise_graphs: &MlxCompiledElementwiseGraphs,
    normalized: &MlxArray,
    output_gate: &MlxArray,
    gates_with_sigmoid: bool,
) -> Result<MlxArray, TextExecutionError> {
    if gates_with_sigmoid {
        let float_norm = runtime.astype(normalized, mlx_bridge::MlxDtype::Float32)?;
        let float_gate = runtime.astype(output_gate, mlx_bridge::MlxDtype::Float32)?;
        let sig_gate = runtime.sigmoid(&float_gate)?;
        let product = runtime.multiply(&float_norm, &sig_gate)?;
        return Ok(runtime.astype(&product, normalized.dtype())?);
    }
    Ok(runtime.apply_compiled_precise_swiglu(
        compiled_elementwise_graphs,
        normalized,
        output_gate,
    )?)
}

fn apply_fused_prework(
    runtime: &MlxRuntime,
    geometry: &GdnConvolutionGeometry<'_>,
    convolution_state: &mut ConvolutionState,
    prework_qkv_source: &MlxArray,
    convolution_state_array: &MlxArray,
    convolution_weight: &MlxArray,
) -> Result<(MlxArray, MlxArray, MlxArray), TextExecutionError> {
    let fused = qwen3_5_gdn_decode_prework(
        runtime,
        geometry
            .decode_prework_kernel
            .expect("prework eligibility proved the kernel is retained"),
        geometry.key_head_count,
        geometry.value_head_count,
        geometry.head_dimension,
        prework_qkv_source,
        convolution_state_array,
        convolution_weight,
        geometry.inverse_head_dim_scale,
        geometry.inverse_sqrt_head_dim_scale,
    )?;
    convolution_state.replace_state(fused.next_convolution_state)?;
    Ok((fused.queries, fused.keys, fused.values))
}

fn slice_reshape_heads(
    runtime: &MlxRuntime,
    tensor: &MlxArray,
    (start_channel, end_channel): (i32, i32),
    (token_count, head_count, head_dimension): (i32, i32, i32),
) -> Result<MlxArray, TextExecutionError> {
    let shape = tensor.shape();
    let batch = shape[0];
    let seq = shape[1];
    let sliced = runtime.slice(
        tensor,
        &[0, 0, start_channel],
        &[batch, seq, end_channel],
        &[1, 1, 1],
    )?;
    Ok(runtime.reshape(&sliced, &[-1, token_count, head_count, head_dimension])?)
}
