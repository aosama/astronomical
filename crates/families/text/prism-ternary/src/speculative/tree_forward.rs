//! Draft-tree verification and commit over `PrismTernaryModel`, delegating
//! post-projection Gated DeltaNet and GQA tree operations to
//! `text_generation::layers`.

use engine_core::astro_decoder_state_cache::{
    AstroDecoderStateCacheState, ConvolutionState, FullAttentionKeyValueState,
    GatedDeltaRecurrentState,
};
use engine_core::speculative_decoding::tree_rows::TreeRows;
use mlx_bridge::MlxArray;
use model_primitives::PerformanceAttribution;
use model_primitives::gated_delta::gated_delta_tree::{TreeRowChains, UploadedTreeRowChains};
use text_generation::RequestDecoderStateStack;
use text_generation::execution_error::{TextExecutionError, invalid_request_decoder_state};
use text_generation::layers::full_attention_layer::{
    apply_tree_sdpa_and_output_gate, commit_full_attention_tree_rows,
};
use text_generation::layers::gated_delta_layer::{
    commit_gdn_tree_state, run_gdn_tree_convolution_phase, run_gdn_tree_recurrence,
};

use crate::forward::PrismTernaryModel;
use crate::forward::layer_forward::{PairedAttentionState, pair_attention_and_state};
use crate::weights::{
    PrismDecoderLayerWeights, PrismFullAttentionWeights, PrismLinearAttentionWeights,
};

pub use text_generation::layers::TreeLayerRows as PrismTreeLayerRows;

/// Output of one verified draft tree over `PrismTernaryModel`.
pub struct PrismDraftTreeVerification {
    pub per_row_logits: MlxArray,
    pub hidden_state_taps: Vec<MlxArray>,
    pub layer_rows: Vec<PrismTreeLayerRows>,
    pub context_offset: i32,
}

struct PrismTreeInputs {
    tree_rows: TreeRows,
    row_count: i32,
    positions: MlxArray,
    convolution_windows: MlxArray,
    row_chains: UploadedTreeRowChains,
}

impl PrismTernaryModel {
    pub fn verify_draft_tree(
        &self,
        tree_rows: &TreeRows,
        anchor_position: u32,
        decoder_state: &mut RequestDecoderStateStack,
        tap_layer_ids: &[i32],
    ) -> Result<PrismDraftTreeVerification, TextExecutionError> {
        let context_offset =
            i32::try_from(anchor_position).map_err(|_| TextExecutionError::InvalidInput {
                description: "Prism draft-tree anchor position exceeds int32",
            })?;
        let inputs = self.upload_tree_inputs(tree_rows, context_offset)?;
        let mut hidden = self.embed_tokens(&tree_rows.token_ids)?;
        let mut tap_slots: Vec<Option<MlxArray>> = vec![];
        tap_slots.resize_with(tap_layer_ids.len(), Option::default);
        let layer_count = self.config.layer_count() as usize;
        let mut layer_rows = Vec::with_capacity(layer_count);
        for layer_index in 0..layer_count {
            let guard = self.layer_weights(layer_index)?;
            let layer_state = decoder_state
                .layer_mut(layer_index)
                .ok_or(TextExecutionError::MissingDecoderLayerWeights { layer_index })?;
            let (next_hidden, rows) = self.forward_tree_layer(
                &hidden,
                &inputs,
                context_offset,
                layer_index,
                guard.layer(),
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
        let per_row_logits = self.normalized_vocabulary_logits_for_every_row(&hidden)?;
        let hidden_state_taps = tap_slots.into_iter().collect::<Option<Vec<_>>>().ok_or(
            TextExecutionError::InvalidInput {
                description: "Prism draft-tree tap layer index was out of range",
            },
        )?;
        Ok(PrismDraftTreeVerification {
            per_row_logits,
            hidden_state_taps,
            layer_rows,
            context_offset,
        })
    }

    pub fn verify_draft_tree_for_measurement(
        &self,
        tree_rows: &TreeRows,
        anchor_position: u32,
        decoder_state: &mut RequestDecoderStateStack,
        tap_layer_ids: &[i32],
    ) -> Result<(MlxArray, Vec<MlxArray>), TextExecutionError> {
        let verification =
            self.verify_draft_tree(tree_rows, anchor_position, decoder_state, tap_layer_ids)?;
        Ok((verification.per_row_logits, verification.hidden_state_taps))
    }

    pub fn commit_draft_tree(
        &self,
        decoder_state: &mut RequestDecoderStateStack,
        verification: PrismDraftTreeVerification,
        kept_rows: &[usize],
    ) -> Result<(), TextExecutionError> {
        let kept_i32: Vec<i32> = kept_rows.iter().map(|&row| row as i32).collect();
        let kept_array = self
            .runtime
            .array_from_i32(&kept_i32, &[kept_i32.len() as i32])?;
        let fold_kernel =
            self.gdn_fold_deltas_kernel
                .as_ref()
                .ok_or(TextExecutionError::InvalidInput {
                    description: "Prism tree commit requires enable_draft_tree_verification first",
                })?;
        let stage_lazy = self.gdn_tree_fused_commit_kernel.is_some();
        for (layer_index, rows) in verification.layer_rows.into_iter().enumerate() {
            let layer_state = decoder_state
                .layer_mut(layer_index)
                .ok_or(TextExecutionError::MissingDecoderLayerWeights { layer_index })?;
            match (rows, layer_state) {
                (
                    PrismTreeLayerRows::LinearAttention {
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
                    &self.runtime,
                    fold_kernel,
                    &mixed_qkv,
                    (keys, decays, deltas),
                    kept_rows,
                    &kept_array,
                    stage_lazy,
                    (convolution, recurrent),
                )?,
                (
                    PrismTreeLayerRows::FullAttention {
                        rotated_keys,
                        transposed_values,
                    },
                    AstroDecoderStateCacheState::AppendOnlyAttention { attention },
                ) => {
                    commit_full_attention_tree_rows(
                        &self.runtime,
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
                        "Prism tree commit rows do not match layer state kind",
                    ));
                }
            }
        }
        Ok(())
    }

    fn upload_tree_inputs(
        &self,
        tree_rows: &TreeRows,
        context_offset: i32,
    ) -> Result<PrismTreeInputs, TextExecutionError> {
        let row_count = tree_rows.row_count() as i32;
        let window = self.config.linear_convolution_kernel_dimension() as i32;
        let mut positions_vec = Vec::with_capacity(tree_rows.row_count());
        let mut conv_windows = Vec::with_capacity(tree_rows.row_count() * window as usize);
        let state_len = window - 1;
        for row_index in 0..tree_rows.row_count() {
            let mut chain = Vec::new();
            let mut cursor = Some(row_index);
            while let Some(node) = cursor {
                chain.push(node);
                cursor = tree_rows.parent_rows[node];
            }
            chain.reverse();
            positions_vec.push(context_offset + (chain.len() as i32 - 1));
            for slot in 0..window {
                let chain_pos = chain.len() as i32 - window + slot;
                if chain_pos < 0 {
                    conv_windows.push((state_len + chain_pos).max(0));
                } else {
                    conv_windows.push(state_len + chain[chain_pos as usize] as i32);
                }
            }
        }
        let positions = self.runtime.array_from_i32(&positions_vec, &[row_count])?;
        let convolution_windows = self
            .runtime
            .array_from_i32(&conv_windows, &[conv_windows.len() as i32])?;
        let row_chains =
            TreeRowChains::from_parent_rows(&tree_rows.parent_rows).upload(&self.runtime)?;
        Ok(PrismTreeInputs {
            tree_rows: tree_rows.clone(),
            row_count,
            positions,
            convolution_windows,
            row_chains,
        })
    }

    fn forward_tree_layer(
        &self,
        hidden: &MlxArray,
        inputs: &PrismTreeInputs,
        context_offset: i32,
        layer_index: usize,
        layer: &PrismDecoderLayerWeights,
        layer_state: &mut AstroDecoderStateCacheState,
    ) -> Result<(MlxArray, PrismTreeLayerRows), TextExecutionError> {
        let eps = self.rms_norm_epsilon();
        let norm_input = self
            .runtime
            .rms_norm(hidden, &layer.input_normalization_weight, eps)?;
        let (attn_out, rows) = match pair_attention_and_state(
            &layer.attention_weights,
            layer_state,
            layer_index,
            "Prism tree decoder state kind does not match layer weights",
        )? {
            PairedAttentionState::Linear {
                weights: linear,
                convolution,
                recurrent,
            } => self.forward_tree_linear_attention(
                &norm_input,
                inputs,
                linear,
                (convolution, recurrent),
            )?,
            PairedAttentionState::Full {
                weights: full,
                attention,
            } => self.forward_tree_full_attention(
                &norm_input,
                inputs,
                context_offset,
                full,
                attention,
            )?,
        };
        let attn_residual = self.runtime.add(hidden, &attn_out)?;
        let norm_attn = self.runtime.rms_norm(
            &attn_residual,
            &layer.post_attention_normalization_weight,
            eps,
        )?;
        let mlp_out = self.forward_dense_mlp(&norm_attn, &layer.mlp_weights)?;
        Ok((self.runtime.add(&attn_residual, &mlp_out)?, rows))
    }

    fn forward_tree_linear_attention(
        &self,
        norm_input: &MlxArray,
        inputs: &PrismTreeInputs,
        linear: &PrismLinearAttentionWeights,
        (convolution, recurrent): (&mut ConvolutionState, &mut GatedDeltaRecurrentState),
    ) -> Result<(MlxArray, PrismTreeLayerRows), TextExecutionError> {
        let mut attribution = PerformanceAttribution::disabled();
        let projected = self.project_linear_inputs(norm_input, linear, inputs.row_count)?;
        let (q, k, v) = run_gdn_tree_convolution_phase(
            &self.runtime,
            &self.gdn_convolution_geometry(),
            convolution,
            &projected.mixed_qkv,
            projected.fused_source.as_ref().map(|(c, _)| c),
            &linear.convolution_weight,
            &inputs.convolution_windows,
            inputs.row_count,
            &mut attribution,
        )?;
        let (update_rates, decays) = self.compute_rates_and_decays_for_layer(&projected, linear)?;
        let tree_kernel =
            self.gdn_tree_kernel
                .as_ref()
                .ok_or(TextExecutionError::InvalidInput {
                    description: "Prism tree verify requires enable_draft_tree_verification first",
                })?;
        let (rec_out, deltas) = run_gdn_tree_recurrence(
            &self.runtime,
            tree_kernel,
            self.gdn_tree_fused_commit_kernel.as_ref(),
            (&q, &k, &v),
            (&decays, &update_rates),
            &inputs.row_chains,
            recurrent,
        )?;
        let out = self.finish_gdn_output(
            &rec_out,
            &projected.output_gate,
            projected.fused_source.as_ref(),
            linear,
            inputs.row_count,
        )?;
        Ok((
            out,
            PrismTreeLayerRows::LinearAttention {
                mixed_queries_keys_values: projected.mixed_qkv,
                keys: k,
                decays,
                deltas,
            },
        ))
    }

    fn forward_tree_full_attention(
        &self,
        norm_input: &MlxArray,
        inputs: &PrismTreeInputs,
        context_offset: i32,
        full: &PrismFullAttentionWeights,
        attention: &mut FullAttentionKeyValueState,
    ) -> Result<(MlxArray, PrismTreeLayerRows), TextExecutionError> {
        let (rq, rk, tv, gate) = self.project_and_rotate_full_qkv(
            norm_input,
            full,
            inputs.row_count,
            0,
            Some(&inputs.positions),
        )?;
        let offset = attention.offset_tokens();
        let (active_keys, active_values) =
            attention.update_and_fetch(&self.runtime, &rk, &tv, offset)?;
        let gated = apply_tree_sdpa_and_output_gate(
            &self.runtime,
            &self.compiled_elementwise_graphs,
            self.row_exact_tree_attention_kernels.as_ref(),
            &rq,
            attention,
            &active_keys,
            &active_values,
            &gate,
            &inputs.tree_rows,
            &inputs.row_chains,
            context_offset,
            self.attention_logit_scale(),
        )?;
        let projected = self.project(&gated, &full.output_projection)?;
        Ok((
            projected,
            PrismTreeLayerRows::FullAttention {
                rotated_keys: rk,
                transposed_values: tv,
            },
        ))
    }
}
