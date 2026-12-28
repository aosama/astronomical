//! One decoder layer's attention over the rows of a draft tree, and the
//! commit of the chain a round keeps.
//!
//! A tree pass must give each row what its own chain alone would give. Full
//! attention appends every row's key and value, then masks each row to the
//! context and its ancestors, with each row rotated to its own position
//! (siblings share one). A DeltaNet layer convolves each row's own window
//! and runs the recurrence from each row's ancestor chain (`gated_delta_tree`);
//! it never advances the layer's state, because the kept chain is not known
//! until every row has been verified. The commit then advances each layer
//! over exactly the kept rows: the convolution window and a replay of the
//! recurrence over those rows for DeltaNet, and the kept keys and values written
//! back in order for attention.

use mlx_bridge::{MlxArray, MlxMetalKernel};

use crate::astro_decoder_state_cache::{
    ConvolutionState, FullAttentionKeyValueState, GatedDeltaRecurrentState,
};
use crate::model::Qwen3_5DecoderLayerAttentionOutput;
use crate::model::base::Qwen3_5ModelBase;
use crate::model::full_attention::RotatedAttentionInputs;
use crate::model::gated_delta::normalize_linear_attention_convolution_weight;
use crate::model_math::decoder_layer_weights::{
    Qwen3_5AttentionWeights, Qwen3_5DecoderLayerWeights, Qwen3_5FullAttentionWeights,
    Qwen3_5LinearAttentionWeights,
};
use crate::model_math::gated_delta_inputs::GatedDeltaInputs;
use crate::model_math::gated_delta_tree::{
    UploadedTreeRowChains, qwen3_5_gated_delta_tree_fused_commit,
    qwen3_5_gated_delta_tree_with_deltas,
};
use crate::model_math::gdn_tree_prework_kernel::{
    GdnTreePreworkInputs, is_gdn_tree_prework_eligible, qwen3_5_gdn_tree_prework,
};
use crate::model_math::row_exact_tree_attention;
use text_generation::execution_error::{TextExecutionError, invalid_request_decoder_state};

use crate::{AstroDecoderStateCacheState, PerformanceAttribution};

/// Context tokens from which a tree's attention goes through the row-exact
/// kernel. Measured on the 35B-A3B target's 4-row rounds, every stage
/// synced (`cargo measure dflash2-tree-rounds`): the kernel's round cost
/// 0.4 ms more than MLX's after 14 tokens, the same after 1,241, and 0.9,
/// 1.3 and 2.1 ms less after 3,400, 6,117 and 11,292; its attention alone
/// saves about 13 ms a round at 65,536 keys.
pub const ROW_EXACT_TREE_ATTENTION_MINIMUM_CONTEXT_TOKENS: i32 = 2_048;

/// The rows of one draft tree on the GPU, shared by every layer of a pass.
pub struct TreeRowInputs {
    pub row_count: i32,
    /// int32 [rows]: each row's absolute position.
    pub positions: MlxArray,
    /// [rows, context + rows] additive mask in the activations' dtype.
    pub attention_mask: MlxArray,
    /// int32 [rows x window]: each row's convolution inputs, as indices into
    /// the convolution state's rows followed by the tree's rows.
    pub convolution_windows: MlxArray,
    pub row_chains: UploadedTreeRowChains,
}

/// What one layer's tree pass leaves for the round's commit.
pub enum TreeLayerRows {
    LinearAttention {
        /// [1, rows, conv channels]: each row's convolution input.
        mixed_queries_keys_values: MlxArray,
        keys: MlxArray,
        decays: MlxArray,
        deltas: MlxArray,
    },
    FullAttention {
        /// [1, key-value heads, rows, features], already in the KV state
        /// after the context; the commit rewrites the kept rows in order.
        rotated_keys: MlxArray,
        transposed_values: MlxArray,
    },
}

impl Qwen3_5ModelBase {
    /// Declares and configures Gated DeltaNet draft-tree verification for a
    /// fully resident target model (`streams_weights_between_layers = false`).
    pub fn enable_draft_tree_verification(&mut self) -> Result<(), TextExecutionError> {
        self.enable_draft_tree_verification_with_streaming(false)
    }

    /// Declares `gated_delta_tree` and `gated_delta_fold_deltas`, then applies
    /// the deterministic SLC-residency commit policy (`#3591`): enables and
    /// GPU-probes `gated_delta_tree_fused_commit` whenever inter-layer weight
    /// streaming or large per-slice state footprints exceed the SLC budget.
    pub fn enable_draft_tree_verification_with_streaming(
        &mut self,
        streams_weights_between_layers: bool,
    ) -> Result<(), TextExecutionError> {
        self.optional_accelerators.gated_delta_tree_kernel =
            Some(crate::model_math::gated_delta_tree::qwen3_5_gated_delta_tree_kernel()?);
        self.optional_accelerators.gated_delta_fold_deltas_kernel =
            Some(crate::model_math::gated_delta_tree::qwen3_5_gated_delta_fold_deltas_kernel()?);
        let desired_mode =
            crate::model_math::gated_delta_tree_commit_policy::default_tree_commit_mode_for_config(
                &self.config,
                streams_weights_between_layers,
            );
        self.set_gated_delta_tree_commit_mode(desired_mode)
    }

    /// Explicitly switches between `OverlappedFoldDeltas` and GPU-probed
    /// `PrologueFusedLazyCommit` (`#3591`), falling back cleanly to
    /// `OverlappedFoldDeltas` if the startup parity probe declines.
    pub fn set_gated_delta_tree_commit_mode(
        &mut self,
        desired_mode: crate::model_math::gated_delta_tree_commit_policy::GatedDeltaTreeCommitMode,
    ) -> Result<(), TextExecutionError> {
        use crate::model_math::gated_delta_tree_commit_policy::{
            GatedDeltaTreeCommitMode, prove_gated_delta_tree_commit_kernels,
        };
        if desired_mode == GatedDeltaTreeCommitMode::PrologueFusedLazyCommit
            && let (Some(tree_kernel), Some(fold_kernel)) = (
                self.optional_accelerators.gated_delta_tree_kernel.as_ref(),
                self.optional_accelerators
                    .gated_delta_fold_deltas_kernel
                    .as_ref(),
            )
            && let Ok(fused_kernel) =
                crate::model_math::gated_delta_tree::qwen3_5_gated_delta_tree_fused_commit_kernel()
            && prove_gated_delta_tree_commit_kernels(
                &self.runtime,
                tree_kernel,
                fold_kernel,
                &fused_kernel,
            )
            .unwrap_or(false)
        {
            self.optional_accelerators
                .gated_delta_tree_fused_commit_kernel = Some(fused_kernel);
            self.optional_accelerators.gated_delta_tree_commit_mode =
                GatedDeltaTreeCommitMode::PrologueFusedLazyCommit;
            return Ok(());
        }
        self.optional_accelerators
            .gated_delta_tree_fused_commit_kernel = None;
        self.optional_accelerators.gated_delta_tree_commit_mode =
            GatedDeltaTreeCommitMode::OverlappedFoldDeltas;
        Ok(())
    }

    /// Verifies trees' full attention with the row-exact matrix-unit kernel
    /// where the target's attention shape fits it: once the context reaches
    /// `ROW_EXACT_TREE_ATTENTION_MINIMUM_CONTEXT_TOKENS` on a
    /// mixture-of-experts target, and at every context length on a dense
    /// one, which then attends its one-token steps through the same kernel
    /// (`one_row_exact_attention`). Call it after
    /// `enable_draft_tree_verification`, on a GPU that runs the row-batched
    /// matrix-unit kernels.
    ///
    /// On the 35B-A3B target it keeps as many drafted tokens a round as
    /// MLX's attention (2.40 against 2.43 over 24 seeds of a short chat,
    /// 1.90 against 1.99 over 12 seeds after a 10,000-token prompt, both
    /// inside the spread between seeds, which reached a whole token on one
    /// seed; `cargo measure dflash2-tree-rounds`). A first comparison over
    /// six seeds read the same spread as a loss.
    pub fn enable_row_exact_tree_attention(&mut self) -> Result<(), TextExecutionError> {
        if row_exact_tree_attention::fits_attention_shape(
            self.config.head_dimension(),
            self.config.query_head_count(),
            self.config.key_value_head_count(),
        ) {
            self.optional_accelerators.row_exact_tree_attention_kernels =
                Some(row_exact_tree_attention::RowExactTreeAttentionKernels::declare()?);
        }
        Ok(())
    }

    /// Sets the row-exact tree attention kernel aside, so the tree verify
    /// uses MLX's masked attention again.
    pub fn set_row_exact_tree_attention_aside(&mut self) {
        self.optional_accelerators.row_exact_tree_attention_kernels = None;
    }

    /// The layer's attention half over the tree rows: input norm, attention,
    /// residual, post-attention norm, as `forward_decoder_layer_attention`.
    pub fn forward_tree_layer_attention(
        &self,
        hidden_states: &MlxArray,
        tree: &TreeRowInputs,
        layer_index: usize,
        decoder_layer_weights: &Qwen3_5DecoderLayerWeights,
        layer_model_state: &mut AstroDecoderStateCacheState,
    ) -> Result<(Qwen3_5DecoderLayerAttentionOutput, TreeLayerRows), TextExecutionError> {
        let epsilon = f32::from_bits(self.config.rms_norm_epsilon_bits());
        let normalized_input = self.runtime.rms_norm(
            hidden_states,
            &decoder_layer_weights.input_normalization_weight,
            epsilon,
        )?;
        let (attention_output, layer_rows) =
            match (&decoder_layer_weights.attention_weights, layer_model_state) {
                (
                    Qwen3_5AttentionWeights::Linear(linear_weights),
                    AstroDecoderStateCacheState::Composite {
                        convolution,
                        recurrent,
                    },
                ) => self.tree_linear_attention(
                    &normalized_input,
                    tree,
                    layer_index,
                    linear_weights,
                    (convolution, recurrent),
                )?,
                (
                    Qwen3_5AttentionWeights::Full(full_weights),
                    AstroDecoderStateCacheState::AppendOnlyAttention { attention },
                ) => self.tree_full_attention(&normalized_input, tree, full_weights, attention)?,
                _ => {
                    return Err(invalid_request_decoder_state(
                        layer_index,
                        "decoder state attention family does not match the bound layer weights",
                    ));
                }
            };
        let attention_residual = self.runtime.add(hidden_states, &attention_output)?;
        let normalized_attention = self.runtime.rms_norm(
            &attention_residual,
            &decoder_layer_weights.post_attention_normalization_weight,
            epsilon,
        )?;
        Ok((
            Qwen3_5DecoderLayerAttentionOutput {
                attention_residual,
                normalized_attention,
            },
            layer_rows,
        ))
    }

    pub fn tree_linear_attention(
        &self,
        normalized_input: &MlxArray,
        tree: &TreeRowInputs,
        layer_index: usize,
        weights: &Qwen3_5LinearAttentionWeights,
        (convolution_state, recurrent_state): (
            &mut ConvolutionState,
            &mut GatedDeltaRecurrentState,
        ),
    ) -> Result<(MlxArray, TreeLayerRows), TextExecutionError> {
        let mut attribution = PerformanceAttribution::disabled();
        let projected = self.project_linear_attention_inputs_with_fused_source(
            normalized_input,
            weights,
            tree.row_count,
            layer_index,
            &mut attribution,
        )?;
        let (queries, keys, values) = self.tree_linear_attention_prework(
            &projected.mixed_queries_keys_values,
            projected.fused_combined_array(),
            tree,
            weights,
            convolution_state,
            &mut attribution,
        )?;
        let (update_rates, decays) = self.compute_linear_attention_rates_and_decays(
            &projected.update_logits,
            &projected.decay_inputs,
            weights,
        )?;
        let (recurrent_output, round_deltas) = self.run_tree_gated_delta_recurrence(
            (&queries, &keys, &values),
            (&decays, &update_rates),
            &tree.row_chains,
            recurrent_state,
        )?;
        let projected_output = self.gated_linear_attention_output_with_fused_source(
            &recurrent_output,
            &projected.output_gate,
            projected.fused_gate_source(),
            tree.row_count,
            weights,
        )?;
        Ok((
            projected_output,
            TreeLayerRows::LinearAttention {
                mixed_queries_keys_values: projected.mixed_queries_keys_values,
                keys,
                decays,
                deltas: round_deltas,
            },
        ))
    }

    fn run_tree_gated_delta_recurrence(
        &self,
        (queries, keys, values): (&MlxArray, &MlxArray, &MlxArray),
        (decays, update_rates): (&MlxArray, &MlxArray),
        row_chains: &UploadedTreeRowChains,
        recurrent_state: &mut GatedDeltaRecurrentState,
    ) -> Result<(MlxArray, MlxArray), TextExecutionError> {
        if let Some(fused_kernel) = self
            .optional_accelerators
            .gated_delta_tree_fused_commit_kernel
            .as_ref()
            && recurrent_state
                .pending_lazy_commit()
                .is_some_and(|pending| pending.keys.dtype() == queries.dtype())
            && let Some(pending) = recurrent_state.take_pending_lazy_commit()
        {
            let (outputs, deltas, committed_base) = qwen3_5_gated_delta_tree_fused_commit(
                &self.runtime,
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
        let starting_state = recurrent_state.current_or_zero(&self.runtime)?;
        Ok(qwen3_5_gated_delta_tree_with_deltas(
            &self.runtime,
            self.tree_kernel()?,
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

    /// Runs the depthwise convolution, SiLU, q/k/v split, and scaled RMS
    /// normalizations over the tree rows: one fused Metal launch when the
    /// capability probe kept `gdn_tree_prework` and the shape matches, or the
    /// composed gather + conv1d + SiLU + RMS-norm fallback otherwise.
    #[allow(clippy::too_many_arguments)]
    fn tree_linear_attention_prework(
        &self,
        mixed_queries_keys_values: &MlxArray,
        fused_combined_qkv_source: Option<&MlxArray>,
        tree: &TreeRowInputs,
        weights: &Qwen3_5LinearAttentionWeights,
        convolution_state: &ConvolutionState,
        attribution: &mut PerformanceAttribution,
    ) -> Result<(MlxArray, MlxArray, MlxArray), TextExecutionError> {
        let head_dimension = self.config.linear_key_head_dimension() as i32;
        let convolution_window_width = self.config.linear_convolution_kernel_dimension() as i32;
        if is_gdn_tree_prework_eligible(
            self.gdn_tree_prework_kernel.as_ref(),
            tree.row_count,
            mixed_queries_keys_values.dtype(),
            head_dimension,
            convolution_window_width,
        ) {
            let channel_count = mixed_queries_keys_values.shape()[2];
            let convolution_weight = normalize_linear_attention_convolution_weight(
                &self.runtime,
                &weights.convolution_weight,
                channel_count,
                convolution_window_width,
            )?;
            let state_rows = convolution_state
                .current_or_zero(&self.runtime, mixed_queries_keys_values.dtype())?;
            let prework_qkv_source =
                crate::model_math::gdn_decode_prework_kernel::select_prework_qkv_source(
                    mixed_queries_keys_values,
                    fused_combined_qkv_source,
                );
            let fused = qwen3_5_gdn_tree_prework(
                &self.runtime,
                self.gdn_tree_prework_kernel
                    .as_ref()
                    .expect("tree prework eligibility proved the kernel is retained"),
                &GdnTreePreworkInputs {
                    key_head_count: self.config.linear_key_head_count() as i32,
                    value_head_count: self.config.linear_value_head_count() as i32,
                    head_dimension,
                    mixed_queries_keys_values: prework_qkv_source,
                    convolution_state: &state_rows,
                    convolution_weight: &convolution_weight,
                    convolution_windows: &tree.convolution_windows,
                    query_scale: &self.inverse_linear_head_dimension_scale,
                    key_scale: &self.inverse_square_root_linear_head_dimension_scale,
                },
            )?;
            return Ok((fused.queries, fused.keys, fused.values));
        }
        let convolved =
            self.tree_convolution(mixed_queries_keys_values, tree, weights, convolution_state)?;
        self.normalized_heads_from_convolution(&convolved, tree.row_count, attribution)
    }

    /// Each row's depthwise convolution over its own window: the windows are
    /// gathered into a batch of `window`-long sequences, so the convolution is
    /// the same `conv1d` the chain path runs.
    fn tree_convolution(
        &self,
        mixed_queries_keys_values: &MlxArray,
        tree: &TreeRowInputs,
        weights: &Qwen3_5LinearAttentionWeights,
        convolution_state: &ConvolutionState,
    ) -> Result<MlxArray, TextExecutionError> {
        let channel_count = mixed_queries_keys_values.shape()[2];
        let window = self.config.linear_convolution_kernel_dimension() as i32;
        let convolution_weight = normalize_linear_attention_convolution_weight(
            &self.runtime,
            &weights.convolution_weight,
            channel_count,
            window,
        )?;
        let state_rows =
            convolution_state.current_or_zero(&self.runtime, mixed_queries_keys_values.dtype())?;
        let sources = self
            .runtime
            .concatenate_axis(&[&state_rows, mixed_queries_keys_values], 1)?;
        let windows = self.runtime.reshape(
            &self
                .runtime
                .take_axis(&sources, &tree.convolution_windows, 1)?,
            &[tree.row_count, window, channel_count],
        )?;
        let convolved =
            self.runtime
                .conv1d(&windows, &convolution_weight, 1, 0, 1, channel_count)?;
        Ok(self
            .runtime
            .reshape(&convolved, &[1, tree.row_count, channel_count])?)
    }

    fn tree_full_attention(
        &self,
        normalized_input: &MlxArray,
        tree: &TreeRowInputs,
        weights: &Qwen3_5FullAttentionWeights,
        kv_state: &mut FullAttentionKeyValueState,
    ) -> Result<(MlxArray, TreeLayerRows), TextExecutionError> {
        let RotatedAttentionInputs {
            rotated_queries,
            rotated_keys,
            transposed_values,
            output_gate,
        } = self.rotated_attention_inputs(
            normalized_input,
            tree.row_count,
            0,
            weights,
            Some(&tree.positions),
        )?;
        let appended =
            self.append_rotated_tensors_with_stored(kv_state, &rotated_keys, &transposed_values)?;
        let scale = self.attention_logit_scale();
        let attended = self.tree_attention(
            &rotated_queries,
            (&appended.active_keys, &appended.active_values),
            kv_state,
            appended.context_offset,
            tree,
            scale,
        )?;
        let projected = self.gate_and_project_attended_output(
            &attended,
            tree.row_count,
            &output_gate,
            weights,
        )?;
        Ok((
            projected,
            TreeLayerRows::FullAttention {
                rotated_keys: appended.stored_keys,
                transposed_values: appended.stored_values,
            },
        ))
    }

    fn try_quantized_tree_attention(
        &self,
        rotated_queries: &MlxArray,
        kv_state: &FullAttentionKeyValueState,
        context_offset: i32,
        tree: &TreeRowInputs,
        scale: f32,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        match self.active_quantized_kv_slabs(kv_state)? {
            Some((kv_format, quant_kernels, key_slab, value_slab)) => {
                Ok(Some(quant_kernels.attend_tree(
                    &self.runtime,
                    &crate::model_math::quantized_kv_attention::QuantizedKvAttentionInputs::new(
                        rotated_queries,
                        (key_slab, value_slab),
                        context_offset,
                        scale,
                        kv_format,
                    ),
                    &tree.row_chains,
                )?))
            }
            None => Ok(None),
        }
    }

    /// A tree's attention over the context and each row's ancestors: the
    /// row-exact matrix-unit kernel where it fits, which reads the history
    /// once for all rows (4 rows at 65,536 keys cost 15 ms over 10 layers
    /// against MLX's 28, `cargo measure row-exact-tree-attention`), and MLX's
    /// masked attention otherwise.
    pub fn tree_attention(
        &self,
        rotated_queries: &MlxArray,
        (active_keys, active_values): (&MlxArray, &MlxArray),
        kv_state: &FullAttentionKeyValueState,
        context_offset: i32,
        tree: &TreeRowInputs,
        scale: f32,
    ) -> Result<MlxArray, TextExecutionError> {
        if let Some(quantized) = self.try_quantized_tree_attention(
            rotated_queries,
            kv_state,
            context_offset,
            tree,
            scale,
        )? {
            return Ok(quantized);
        }
        if let Some(row_exact) = self.try_row_exact_tree_attention(
            rotated_queries,
            (active_keys, active_values),
            kv_state,
            context_offset,
            tree,
            scale,
        )? {
            return Ok(row_exact);
        }
        if self
            .optional_accelerators
            .tree_attention_in_float32_for_measurement
        {
            return self.tree_attention_in_float32(
                rotated_queries,
                (active_keys, active_values),
                tree,
                scale,
            );
        }
        self.masked_tree_attention(tree, rotated_queries, active_keys, active_values, scale)
    }

    fn try_row_exact_tree_attention(
        &self,
        rotated_queries: &MlxArray,
        (active_keys, active_values): (&MlxArray, &MlxArray),
        kv_state: &FullAttentionKeyValueState,
        context_offset: i32,
        tree: &TreeRowInputs,
        scale: f32,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        let Some((kernels, key_slab, value_slab)) = self.active_row_exact_kv_slabs(kv_state) else {
            return Ok(None);
        };
        if !crate::model::exact_tree_attention_groups::should_use_row_exact_tree_attention_at_context(
            context_offset,
            tree.row_count,
            self.config.query_head_count(),
            self.config.key_value_head_count(),
            self.attends_row_exactly_at_every_position(),
            ROW_EXACT_TREE_ATTENTION_MINIMUM_CONTEXT_TOKENS,
        ) {
            return Ok(None);
        }
        let kernel_inputs = row_exact_tree_attention::RowExactTreeAttentionInputs {
            queries: rotated_queries,
            key_slab,
            value_slab,
            context_length: context_offset,
            row_chains: &tree.row_chains,
            scale,
        };
        if !row_exact_tree_attention::row_exact_tree_attention_accepts(&kernel_inputs) {
            return Ok(None);
        }
        let attended = row_exact_tree_attention::row_exact_tree_attention(
            &self.runtime,
            kernels,
            &kernel_inputs,
        )?;
        if self
            .optional_accelerators
            .tree_attention_error_record
            .is_some()
        {
            self.record_tree_attention_errors(
                &attended,
                rotated_queries,
                (active_keys, active_values),
                tree,
                scale,
            )?;
        }
        Ok(Some(attended))
    }

    fn tree_kernel(&self) -> Result<&MlxMetalKernel, TextExecutionError> {
        self.optional_accelerators
            .gated_delta_tree_kernel
            .as_ref()
            .ok_or(TextExecutionError::InvalidInput {
                description: "draft-tree verification needs `enable_draft_tree_verification` first",
            })
    }

    /// Advances one layer over the kept rows (`kept_rows` int32 indices into
    /// the tree's rows, anchor first) from where the tree pass left it.
    pub fn commit_tree_layer(
        &self,
        layer_index: usize,
        layer_model_state: &mut AstroDecoderStateCacheState,
        layer_rows: TreeLayerRows,
        kept_row_positions: &[usize],
        kept_rows: &MlxArray,
        context_offset: i32,
    ) -> Result<(), TextExecutionError> {
        match (layer_rows, layer_model_state) {
            (
                linear_rows @ TreeLayerRows::LinearAttention { .. },
                AstroDecoderStateCacheState::Composite {
                    convolution,
                    recurrent,
                },
            ) => commit_linear_attention(
                &self.runtime,
                self.optional_accelerators
                    .gated_delta_fold_deltas_kernel
                    .as_ref()
                    .ok_or(TextExecutionError::InvalidInput {
                        description: "a tree commit needs `enable_draft_tree_verification` first",
                    })?,
                linear_rows,
                kept_row_positions,
                kept_rows,
                self.optional_accelerators
                    .gated_delta_tree_fused_commit_kernel
                    .is_some(),
                (convolution, recurrent),
            ),
            (
                TreeLayerRows::FullAttention {
                    rotated_keys,
                    transposed_values,
                },
                AstroDecoderStateCacheState::AppendOnlyAttention { attention },
            ) => {
                commit_tree_key_value_rows(
                    &self.runtime,
                    attention,
                    &rotated_keys,
                    &transposed_values,
                    kept_row_positions,
                    kept_rows,
                    context_offset,
                )?;
                Ok(())
            }
            _ => Err(invalid_request_decoder_state(
                layer_index,
                "a tree commit's rows do not match the layer's state",
            )),
        }
    }
}

#[path = "tree_layer_commit.rs"]
mod tree_layer_commit;

use tree_layer_commit::commit_linear_attention;
pub use tree_layer_commit::{commit_tree_key_value_rows, is_contiguous_row_prefix};

#[cfg(test)]
#[path = "tree_layer_attention_tests.rs"]
mod tree_layer_attention_tests;
