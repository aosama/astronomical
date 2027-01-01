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
use crate::speculative::draft_round_target::{
    EvaluatedTargetTokenChoices, RoundTree, VerifiedRoundTree,
};
use crate::speculative::draft_tree_size::{DraftTreeTargetShape, query_heads_per_key_value_head};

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
    fn hybrid_kernels(&self) -> &HybridKernelState;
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
        for (slot_index, &tap_layer_id) in tap_layer_ids.iter().enumerate() {
            if tap_layer_id == layer_index as i32 {
                tap_slots[slot_index] = Some(hidden.retain()?);
            }
        }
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
    let per_row_logits = verification.per_row_logits.retain()?;
    let mut evaluation_arrays: Vec<&MlxArray> =
        Vec::with_capacity(1 + verification.hidden_state_taps.len());
    evaluation_arrays.push(&per_row_logits);
    evaluation_arrays.extend(verification.hidden_state_taps.iter());
    model.runtime().evaluate_arrays(&evaluation_arrays)?;
    let hidden_state_taps = verification
        .hidden_state_taps
        .iter()
        .map(MlxArray::retain)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(VerifiedRoundTree {
        hidden_state_taps,
        target_token_choices: EvaluatedTargetTokenChoices::RawLogits { per_row_logits },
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

/// Implements `DFlashDraftTarget` for a 1-lane hybrid model exposing
/// `runtime`, `embed_token_array`, `embed_tokens`, and `project(..., &self.weights.output_head)`.
#[macro_export]
macro_rules! impl_hybrid_dflash_target {
    ($model_ty:ty) => {
        $crate::impl_dflash_draft_target!(
            $model_ty,
            runtime: runtime,
            embed_array: embed_token_array,
            embed_host_ids: embed_tokens,
            head_logits: |self, hidden_rows| self.project(hidden_rows, &self.weights.output_head),
        );
    };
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

/// Generates `verify_draft_tree`, `verify_draft_tree_for_measurement`,
/// `commit_draft_tree`, and `impl DraftRoundModel` for a 1-lane hybrid model
/// that implements `HybridTreeForwardModel` and `DFlashDraftTarget`.
#[macro_export]
macro_rules! impl_hybrid_draft_tree_and_round {
    ($model_ty:ty, $verification_alias:ident, $rows_alias:ident, $tree_mismatch_msg:literal) => {
        $crate::impl_hybrid_draft_tree_and_round!(
            $model_ty,
            $verification_alias,
            $rows_alias,
            $tree_mismatch_msg,
            forward_layer = |this, hidden, inputs, context_offset, layer_index, layer_state| {
                let guard = this.layer_weights(layer_index)?;
                $crate::layers::hybrid_forward::forward_hybrid_tree_decoder_layer(
                    this,
                    hidden,
                    inputs,
                    context_offset,
                    layer_index,
                    guard.layer(),
                    layer_state,
                    $tree_mismatch_msg,
                )
            },
            expert_count = |_this| 0,
            convert_projections = |this| this.convert_projections_to_register_order()
        );
    };
    (
        $model_ty:ty,
        $verification_alias:ident,
        $rows_alias:ident,
        $tree_mismatch_msg:literal,
        forward_layer = |$fwd_self:ident, $fwd_hidden:ident, $fwd_inputs:ident, $fwd_ctx:ident, $fwd_layer:ident, $fwd_state:ident| $fwd_body:expr,
        expert_count = |$exp_self:ident| $exp_body:expr,
        convert_projections = |$conv_self:ident| $conv_body:expr
    ) => {
        pub type $verification_alias =
            $crate::speculative::hybrid_tree::HybridDraftTreeVerification;
        pub use $crate::layers::TreeLayerRows as $rows_alias;

        impl $crate::speculative::hybrid_tree::HybridTreeForwardModel for $model_ty {
            fn hybrid_kernels(&self) -> &$crate::layers::hybrid_model::HybridKernelState {
                &self.kernels
            }

            fn forward_hybrid_tree_layer(
                &self,
                $fwd_hidden: &mlx_bridge::MlxArray,
                $fwd_inputs: &$crate::speculative::hybrid_tree::HybridTreeInputs,
                $fwd_ctx: i32,
                $fwd_layer: usize,
                $fwd_state: &mut engine_core::astro_decoder_state_cache::AstroDecoderStateCacheState,
            ) -> Result<
                (mlx_bridge::MlxArray, $rows_alias),
                $crate::execution_error::TextExecutionError,
            > {
                let $fwd_self = self;
                $fwd_body
            }
        }

        impl $model_ty {
            pub fn verify_draft_tree(
                &self,
                tree_rows: &engine_core::speculative_decoding::tree_rows::TreeRows,
                anchor_position: u32,
                decoder_state: &mut $crate::RequestDecoderStateStack,
                tap_layer_ids: &[i32],
            ) -> Result<$verification_alias, $crate::execution_error::TextExecutionError> {
                $crate::speculative::hybrid_tree::verify_hybrid_draft_tree(
                    self,
                    tree_rows,
                    anchor_position,
                    decoder_state,
                    tap_layer_ids,
                )
            }

            pub fn verify_draft_tree_for_measurement(
                &self,
                tree_rows: &engine_core::speculative_decoding::tree_rows::TreeRows,
                anchor_position: u32,
                decoder_state: &mut $crate::RequestDecoderStateStack,
                tap_layer_ids: &[i32],
            ) -> Result<
                (mlx_bridge::MlxArray, Vec<mlx_bridge::MlxArray>),
                $crate::execution_error::TextExecutionError,
            > {
                let verification = self.verify_draft_tree(
                    tree_rows,
                    anchor_position,
                    decoder_state,
                    tap_layer_ids,
                )?;
                Ok((verification.per_row_logits, verification.hidden_state_taps))
            }

            pub fn commit_draft_tree(
                &self,
                decoder_state: &mut $crate::RequestDecoderStateStack,
                verification: $verification_alias,
                kept_rows: &[usize],
            ) -> Result<(), $crate::execution_error::TextExecutionError> {
                $crate::speculative::hybrid_tree::commit_hybrid_draft_tree(
                    self,
                    decoder_state,
                    verification,
                    kept_rows,
                )
            }
        }

        impl $crate::speculative::draft_round_target::DraftRoundModel for $model_ty {
            type RoundCommit = $verification_alias;

            fn runtime(&self) -> &runtime_integration::MlxRuntime {
                &self.runtime
            }

            fn as_dflash_draft_target(
                &self,
            ) -> &dyn engine_core::speculative_decoding::dflash_drafter::DFlashDraftTarget {
                self
            }

            fn target_pairing(
                &self,
            ) -> engine_core::speculative_decoding::drafter_discovery::DrafterPairing {
                $crate::speculative::hybrid_tree::build_hybrid_target_pairing(
                    self.hybrid_layer_config(),
                )
            }

            fn target_tree_shape(
                &self,
                drafter_block_size: u32,
            ) -> $crate::speculative::draft_tree_size::DraftTreeTargetShape {
                let $exp_self = self;
                let mut shape = $crate::speculative::hybrid_tree::build_hybrid_target_tree_shape(
                    self.hybrid_layer_config(),
                    drafter_block_size,
                );
                let experts = $exp_body;
                if experts > 0 {
                    shape.expert_count = experts;
                }
                shape
            }

            fn verify_tree_pass(
                &self,
                tree: $crate::speculative::draft_round_target::RoundTree<'_>,
                decoder_state: &mut $crate::RequestDecoderStateStack,
            ) -> Result<
                $crate::speculative::draft_round_target::VerifiedRoundTree<Self::RoundCommit>,
                $crate::execution_error::TextExecutionError,
            > {
                $crate::speculative::hybrid_tree::verify_hybrid_tree_round(
                    self,
                    tree,
                    decoder_state,
                )
            }

            fn commit_tree_rows(
                &self,
                decoder_state: &mut $crate::RequestDecoderStateStack,
                round_commit: Self::RoundCommit,
                kept_row_indices: &[usize],
            ) -> Result<(), $crate::execution_error::TextExecutionError> {
                self.commit_draft_tree(decoder_state, round_commit, kept_row_indices)
            }

            fn prepare_draft_tree_kernels(
                &mut self,
                attribution: &mut model_primitives::PerformanceAttribution,
            ) -> Result<
                Option<$crate::speculative::draft_round_target::DraftTreePreparation>,
                $crate::execution_error::TextExecutionError,
            > {
                let Some(has_matrix_units) =
                    $crate::speculative::hybrid_tree::prepare_hybrid_draft_tree_kernels(
                        &self.runtime,
                        attribution,
                    )
                else {
                    return Ok(None);
                };
                if has_matrix_units {
                    let $conv_self = &mut *self;
                    let converted_projection_count = $conv_body?;
                    self.enable_draft_tree_verification()?;
                    self.enable_row_exact_tree_attention()?;
                    Ok(Some(
                        $crate::speculative::draft_round_target::DraftTreePreparation {
                            converted_projection_count,
                            uses_register_ordered_kernels: true,
                        },
                    ))
                } else {
                    self.enable_draft_tree_verification()?;
                    Ok(Some(
                        $crate::speculative::draft_round_target::DraftTreePreparation {
                            converted_projection_count: 0,
                            uses_register_ordered_kernels: false,
                        },
                    ))
                }
            }
        }
    };
}
