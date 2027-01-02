//! Declarative macros implementing `DFlashDraftTarget`, `HybridTreeForwardModel`,
//! and `DraftRoundModel` for 1-lane hybrid text models (`qwen35-dense`,
//! `prism-ternary`, and `qwen35-moe`).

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
            convert_projections = |this| this.convert_projections_to_register_order(),
            score_shortlist = |this, dynamic_shortlist, memo_slot, hidden_rows, candidate_count| {
                this.score_draft_shortlist(
                    dynamic_shortlist,
                    memo_slot,
                    hidden_rows,
                    candidate_count,
                )
            },
            reclaim_drafter_room = |_this, _required_bytes| {
                $crate::speculative::draft_round_target::DrafterRoomDecision::Unsupported
            }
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
        $crate::impl_hybrid_draft_tree_and_round!(
            $model_ty,
            $verification_alias,
            $rows_alias,
            $tree_mismatch_msg,
            forward_layer = |$fwd_self, $fwd_hidden, $fwd_inputs, $fwd_ctx, $fwd_layer, $fwd_state| $fwd_body,
            expert_count = |$exp_self| $exp_body,
            convert_projections = |$conv_self| $conv_body,
            score_shortlist = |this, dynamic_shortlist, memo_slot, hidden_rows, candidate_count| {
                this.score_draft_shortlist(
                    dynamic_shortlist,
                    memo_slot,
                    hidden_rows,
                    candidate_count,
                )
            },
            reclaim_drafter_room = |this, required_bytes| {
                this.reclaim_expert_room_for_drafter(required_bytes)
            }
        );
    };
    (
        $model_ty:ty,
        $verification_alias:ident,
        $rows_alias:ident,
        $tree_mismatch_msg:literal,
        forward_layer = |$fwd_self:ident, $fwd_hidden:ident, $fwd_inputs:ident, $fwd_ctx:ident, $fwd_layer:ident, $fwd_state:ident| $fwd_body:expr,
        expert_count = |$exp_self:ident| $exp_body:expr,
        convert_projections = |$conv_self:ident| $conv_body:expr,
        score_shortlist = |$sl_self:ident, $sl_dyn:ident, $sl_memo:ident, $sl_rows:ident, $sl_count:ident| $sl_body:expr,
        reclaim_drafter_room = |$rec_self:ident, $rec_bytes:ident| $rec_body:expr
    ) => {
        pub type $verification_alias =
            $crate::speculative::hybrid_tree::HybridDraftTreeVerification;
        pub use $crate::layers::TreeLayerRows as $rows_alias;

        impl $crate::speculative::hybrid_tree::HybridTreeForwardModel for $model_ty {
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
                let verification = $crate::speculative::hybrid_tree::verify_hybrid_draft_tree_lazy(
                    self,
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

            fn score_shortlist_candidates(
                &self,
                request: $crate::speculative::draft_round_target::ShortlistScoreRequest<'_>,
            ) -> Result<
                Option<engine_core::speculative_decoding::dflash_drafter::SlotCandidates>,
                $crate::execution_error::TextExecutionError,
            > {
                let $sl_self = self;
                let $sl_dyn = request.dynamic_shortlist;
                let $sl_memo = request.device_memo_slot;
                let $sl_rows = request.hidden_rows;
                let $sl_count = request.candidate_count;
                $sl_body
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
                let should_convert_register_order =
                    has_matrix_units && self.kernels.use_register_ordered_projections_for_draft_tree;
                let converted_projection_count = if should_convert_register_order {
                    let $conv_self = &mut *self;
                    $conv_body?
                } else {
                    0
                };
                self.enable_draft_tree_verification()?;
                if has_matrix_units && self.kernels.use_row_exact_tree_attention {
                    self.enable_row_exact_tree_attention()?;
                }
                Ok(Some(
                    $crate::speculative::draft_round_target::DraftTreePreparation {
                        converted_projection_count,
                        uses_register_ordered_kernels: has_matrix_units,
                    },
                ))
            }

            fn reclaim_memory_for_drafter(
                &mut self,
                $rec_bytes: u64,
            ) -> $crate::speculative::draft_round_target::DrafterRoomDecision {
                let $rec_self = self;
                $rec_body
            }
        }
    };
}
