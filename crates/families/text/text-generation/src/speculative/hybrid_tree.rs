//! Shared 1-lane hybrid draft-tree verification, commit, and `DraftRoundModel`
//! helpers used by isolated dense text families (`qwen35-dense` and
//! `prism-ternary`).

use engine_core::astro_decoder_state_cache::{
    AstroDecoderStateCacheState, ConvolutionState, GatedDeltaRecurrentState,
};
use engine_core::speculative_decoding::drafter_discovery::DrafterPairing;
use engine_core::speculative_decoding::tree_rows::TreeRows;
use mlx_bridge::MlxArray;
use model_primitives::PerformanceAttribution;
use model_primitives::gated_delta::gated_delta_tree::{TreeRowChains, UploadedTreeRowChains};
use runtime_integration::MlxRuntime;

use crate::decoder_state::RequestDecoderStateStack;
use crate::execution_error::{TextExecutionError, invalid_request_decoder_state};
use crate::layers::TreeLayerRows;
use crate::layers::full_attention_layer::commit_full_attention_tree_rows;
use crate::layers::gated_delta_layer::{
    commit_gdn_tree_state, run_gdn_tree_convolution_phase, run_gdn_tree_recurrence,
};
use crate::layers::hybrid_model::{
    GdnLayerParameters, HybridKernelState, HybridLayerConfig, HybridLayerForwardModel,
    HybridLinearProjections, embed_hybrid_tokens,
    normalized_hybrid_vocabulary_logits_for_every_row,
};
use crate::speculative::draft_round_target::{RoundTree, VerifiedRoundTree};
use crate::speculative::draft_tree_size::{DraftTreeTargetShape, query_heads_per_key_value_head};
use crate::speculative::gpu_keyed_verification::{
    append_target_token_choice_evaluation_arrays, build_target_token_choice_arrays_with_policy,
};

/// Output of one verified draft tree over a 1-lane hybrid model.
pub struct HybridDraftTreeVerification {
    pub per_row_logits: MlxArray,
    pub hidden_state_taps: Vec<MlxArray>,
    pub layer_rows: Vec<TreeLayerRows>,
    pub context_offset: i32,
}

/// Device-uploaded tree geometry shared across all decoder layers in one pass.
pub struct HybridTreeInputs {
    pub tree_rows: TreeRows,
    pub row_count: i32,
    pub positions: MlxArray,
    pub convolution_windows: MlxArray,
    pub row_chains: UploadedTreeRowChains,
}

/// Hook trait implemented by 1-lane hybrid text models so draft-tree upload,
/// layer looping, tap collection, evaluation, and state commit live once in
/// `text-generation`.
pub trait HybridTreeForwardModel: HybridLayerForwardModel {
    fn forward_hybrid_tree_layer(
        &self,
        hidden_states: &MlxArray,
        inputs: &HybridTreeInputs,
        context_offset: i32,
        layer_index: usize,
        layer_state: &mut AstroDecoderStateCacheState,
    ) -> Result<(MlxArray, TreeLayerRows), TextExecutionError>;
}

pub fn build_hybrid_target_pairing(config: HybridLayerConfig) -> DrafterPairing {
    DrafterPairing {
        target_layer_count: config.layer_count as i32,
        target_hidden_size: config.hidden_size as i32,
        target_vocabulary_size: config.vocabulary_size as i32,
        target_residual_lane_count: 1,
        supports_multi_lane_single_stream_taps: false,
        supports_final_norm_tap: false,
    }
}

pub fn build_hybrid_target_tree_shape(
    config: HybridLayerConfig,
    drafter_block_size: u32,
) -> DraftTreeTargetShape {
    DraftTreeTargetShape {
        expert_count: 0,
        hidden_size: config.hidden_size as u32,
        query_heads_per_key_value_head: query_heads_per_key_value_head(
            config.query_head_count as u32,
            config.kv_head_count as u32,
        ),
        drafter_block_size,
    }
}

pub fn upload_hybrid_tree_inputs(
    runtime: &MlxRuntime,
    tree_rows: &TreeRows,
    context_offset: i32,
    convolution_window: i32,
) -> Result<HybridTreeInputs, TextExecutionError> {
    let row_count = tree_rows.row_count() as i32;
    let state_len = convolution_window - 1;
    let mut positions_vec = Vec::with_capacity(tree_rows.row_count());
    let mut conv_windows = Vec::with_capacity(tree_rows.row_count() * convolution_window as usize);
    for row_index in 0..tree_rows.row_count() {
        let mut chain = Vec::new();
        let mut cursor = Some(row_index);
        while let Some(node) = cursor {
            chain.push(node);
            cursor = tree_rows.parent_rows[node];
        }
        chain.reverse();
        positions_vec.push(context_offset + (chain.len() as i32 - 1));
        for slot in 0..convolution_window {
            let chain_pos = chain.len() as i32 - convolution_window + slot;
            if chain_pos < 0 {
                conv_windows.push((state_len + chain_pos).max(0));
            } else {
                conv_windows.push(state_len + chain[chain_pos as usize] as i32);
            }
        }
    }
    Ok(HybridTreeInputs {
        tree_rows: tree_rows.clone(),
        row_count,
        positions: runtime.array_from_i32(&positions_vec, &[row_count])?,
        convolution_windows: runtime.array_from_i32(&conv_windows, &[conv_windows.len() as i32])?,
        row_chains: TreeRowChains::from_parent_rows(&tree_rows.parent_rows).upload(runtime)?,
    })
}

pub fn verify_hybrid_draft_tree<M: HybridTreeForwardModel + ?Sized>(
    model: &M,
    tree_rows: &TreeRows,
    anchor_position: u32,
    decoder_state: &mut RequestDecoderStateStack,
    tap_layer_ids: &[i32],
) -> Result<HybridDraftTreeVerification, TextExecutionError> {
    verify_hybrid_draft_tree_with_cadence(
        model,
        tree_rows,
        anchor_position,
        decoder_state,
        tap_layer_ids,
        model.hybrid_kernels().decode_layer_submission_interval,
    )
}

/// Lazy single-graph variant used by `four-family-isolation-profile` so MLX
/// graph-node profiling captures all layers in one unsplit graph.
pub fn verify_hybrid_draft_tree_lazy<M: HybridTreeForwardModel + ?Sized>(
    model: &M,
    tree_rows: &TreeRows,
    anchor_position: u32,
    decoder_state: &mut RequestDecoderStateStack,
    tap_layer_ids: &[i32],
) -> Result<HybridDraftTreeVerification, TextExecutionError> {
    verify_hybrid_draft_tree_with_cadence(
        model,
        tree_rows,
        anchor_position,
        decoder_state,
        tap_layer_ids,
        0,
    )
}

fn verify_hybrid_draft_tree_with_cadence<M: HybridTreeForwardModel + ?Sized>(
    model: &M,
    tree_rows: &TreeRows,
    anchor_position: u32,
    decoder_state: &mut RequestDecoderStateStack,
    tap_layer_ids: &[i32],
    layer_submission_interval: usize,
) -> Result<HybridDraftTreeVerification, TextExecutionError> {
    let context_offset =
        i32::try_from(anchor_position).map_err(|_| TextExecutionError::InvalidInput {
            description: "draft-tree anchor position exceeds int32",
        })?;
    let config = model.hybrid_config();
    let inputs = upload_hybrid_tree_inputs(
        model.runtime(),
        tree_rows,
        context_offset,
        config.linear_conv_kernel_dim,
    )?;
    let mut hidden = embed_hybrid_tokens(model, &tree_rows.token_ids)?;
    let mut tap_slots: Vec<Option<MlxArray>> = Vec::with_capacity(tap_layer_ids.len());
    tap_slots.resize_with(tap_layer_ids.len(), Option::default);
    let mut layer_rows = Vec::with_capacity(config.layer_count);
    for layer_index in 0..config.layer_count {
        let layer_state = decoder_state
            .layer_mut(layer_index)
            .ok_or(TextExecutionError::MissingDecoderLayerWeights { layer_index })?;
        let (next_hidden, rows) = model.forward_hybrid_tree_layer(
            &hidden,
            &inputs,
            context_offset,
            layer_index,
            layer_state,
        )?;
        hidden = next_hidden;
        layer_rows.push(rows);
        capture_tree_tap_and_submit_cadence(
            model.runtime(),
            &hidden,
            layer_index,
            config.layer_count,
            tap_layer_ids,
            &mut tap_slots,
            layer_submission_interval,
        )?;
    }
    let per_row_logits = normalized_hybrid_vocabulary_logits_for_every_row(model, &hidden)?;
    let hidden_state_taps = tap_slots.into_iter().collect::<Option<Vec<_>>>().ok_or(
        TextExecutionError::InvalidInput {
            description: "draft-tree tap layer index was out of range",
        },
    )?;
    Ok(HybridDraftTreeVerification {
        per_row_logits,
        hidden_state_taps,
        layer_rows,
        context_offset,
    })
}

fn capture_tree_tap_and_submit_cadence(
    runtime: &MlxRuntime,
    hidden: &MlxArray,
    layer_index: usize,
    layer_count: usize,
    tap_layer_ids: &[i32],
    tap_slots: &mut [Option<MlxArray>],
    layer_submission_interval: usize,
) -> Result<(), TextExecutionError> {
    for (slot_index, &tap_layer_id) in tap_layer_ids.iter().enumerate() {
        if tap_layer_id == layer_index as i32 {
            tap_slots[slot_index] = Some(hidden.retain()?);
        }
    }
    let completed_layers = layer_index + 1;
    if layer_submission_interval > 0
        && completed_layers.is_multiple_of(layer_submission_interval)
        && completed_layers < layer_count
    {
        runtime.async_eval_arrays(&[hidden])?;
    }
    Ok(())
}

pub fn verify_hybrid_tree_round<M: HybridTreeForwardModel + ?Sized>(
    model: &M,
    tree: RoundTree<'_>,
    decoder_state: &mut RequestDecoderStateStack,
) -> Result<VerifiedRoundTree<HybridDraftTreeVerification>, TextExecutionError> {
    let verification = verify_hybrid_draft_tree(
        model,
        tree.tree_rows,
        tree.anchor_position,
        decoder_state,
        tree.tap_layer_ids,
    )?;
    let target_token_choices = build_target_token_choice_arrays_with_policy(
        model.runtime(),
        &verification.per_row_logits,
        &tree,
        model
            .hybrid_kernels()
            .use_gpu_keyed_draft_verification_sampling,
    )?;
    let mut evaluation_arrays: Vec<&MlxArray> =
        Vec::with_capacity(2 + verification.hidden_state_taps.len() + decoder_state.layer_count());
    decoder_state.append_family_state_evaluation_arrays(&mut evaluation_arrays);
    if model
        .hybrid_kernels()
        .gdn_tree_fused_commit_kernel
        .is_some()
    {
        for layer_state in decoder_state.layers() {
            if let AstroDecoderStateCacheState::Composite { recurrent, .. } = layer_state
                && !recurrent.has_pending_lazy_commit()
                && let Some(state_array) = recurrent.state()
            {
                evaluation_arrays.push(state_array);
            }
        }
    }
    append_target_token_choice_evaluation_arrays(&target_token_choices, &mut evaluation_arrays);
    evaluation_arrays.extend(verification.hidden_state_taps.iter());
    model.runtime().evaluate_arrays(&evaluation_arrays)?;
    drop(evaluation_arrays);
    let hidden_state_taps = verification
        .hidden_state_taps
        .iter()
        .map(MlxArray::retain)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(VerifiedRoundTree {
        hidden_state_taps,
        target_token_choices,
        commit: verification,
    })
}

pub fn commit_hybrid_draft_tree<M: HybridTreeForwardModel + ?Sized>(
    model: &M,
    decoder_state: &mut RequestDecoderStateStack,
    verification: HybridDraftTreeVerification,
    kept_rows: &[usize],
) -> Result<(), TextExecutionError> {
    let runtime = model.runtime();
    let kernels = model.hybrid_kernels();
    let kept_i32: Vec<i32> = kept_rows.iter().map(|&row| row as i32).collect();
    let kept_array = runtime.array_from_i32(&kept_i32, &[kept_i32.len() as i32])?;
    let fold_kernel =
        kernels
            .gdn_fold_deltas_kernel
            .as_ref()
            .ok_or(TextExecutionError::InvalidInput {
                description: "tree commit requires enable_draft_tree_verification first",
            })?;
    let stage_lazy = kernels.gdn_tree_fused_commit_kernel.is_some();
    for (layer_index, rows) in verification.layer_rows.into_iter().enumerate() {
        let layer_state = decoder_state
            .layer_mut(layer_index)
            .ok_or(TextExecutionError::MissingDecoderLayerWeights { layer_index })?;
        match (rows, layer_state) {
            (
                TreeLayerRows::LinearAttention {
                    mixed_queries_keys_values: mixed_qkv,
                    keys,
                    decays,
                    deltas,
                },
                AstroDecoderStateCacheState::Composite {
                    convolution,
                    recurrent,
                },
            ) => commit_gdn_tree_state(
                runtime,
                fold_kernel,
                &mixed_qkv,
                (keys, decays, deltas),
                kept_rows,
                &kept_array,
                stage_lazy,
                (convolution, recurrent),
            )?,
            (
                TreeLayerRows::FullAttention {
                    rotated_keys,
                    transposed_values,
                },
                AstroDecoderStateCacheState::AppendOnlyAttention { attention },
            ) => {
                commit_full_attention_tree_rows(
                    runtime,
                    attention,
                    &rotated_keys,
                    &transposed_values,
                    kept_rows,
                    &kept_array,
                    verification.context_offset,
                )?;
            }
            _ => {
                return Err(invalid_request_decoder_state(
                    layer_index,
                    "tree commit rows do not match layer state kind",
                ));
            }
        }
    }
    Ok(())
}

/// Runs the post-projection Gated DeltaNet tree convolution and recurrence
/// phases, returning `(recurrent_output, keys, decays, deltas)`.
#[allow(clippy::too_many_arguments)]
pub fn run_hybrid_tree_linear_attention_core(
    runtime: &MlxRuntime,
    kernels: &HybridKernelState,
    config: HybridLayerConfig,
    inputs: &HybridTreeInputs,
    projected: &HybridLinearProjections,
    params: GdnLayerParameters<'_>,
    convolution: &mut ConvolutionState,
    recurrent: &mut GatedDeltaRecurrentState,
) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), TextExecutionError> {
    let mut attribution = PerformanceAttribution::disabled();
    let (_q_conv, keys, values) = run_gdn_tree_convolution_phase(
        runtime,
        &kernels.gdn_convolution_geometry(config),
        convolution,
        &projected.mixed_qkv,
        projected.fused_matrix(),
        params.convolution_weight,
        &inputs.convolution_windows,
        inputs.row_count,
        &mut attribution,
    )?;
    let (update_rates, decays) = kernels.compute_gdn_rates(
        runtime,
        projected,
        params.decay_rate_logarithm,
        params.decay_interval_bias,
    )?;
    let tree_kernel = kernels
        .gdn_tree_kernel
        .as_ref()
        .ok_or(TextExecutionError::InvalidInput {
            description: "tree verify requires enable_draft_tree_verification first",
        })?;
    let (recurrent_output, deltas) = run_gdn_tree_recurrence(
        runtime,
        tree_kernel,
        kernels.gdn_tree_fused_commit_kernel.as_ref(),
        (&_q_conv, &keys, &values),
        (&decays, &update_rates),
        &inputs.row_chains,
        recurrent,
    )?;
    Ok((recurrent_output, keys, decays, deltas))
}

/// Shared capability-gated draft-tree kernel preparation for 1-lane hybrid
/// models.
pub fn prepare_hybrid_draft_tree_kernels(
    runtime: &MlxRuntime,
    attribution: &mut PerformanceAttribution,
) -> Option<bool> {
    use crate::layers::hybrid_model::is_hybrid_kernel_supported;
    if !is_hybrid_kernel_supported(
        runtime,
        engine_core::kernel_capability_probes::GATED_DELTA_SEQUENCE,
        attribution,
    ) {
        return None;
    }
    Some(is_hybrid_kernel_supported(
        runtime,
        engine_core::kernel_capability_probes::ROW_BATCHED_MATMUL,
        attribution,
    ))
}
