//! `DraftRoundModel` and `DraftShortlistTarget` implementations for
//! `PrismTernaryModel`, enabling 2-bit register-ordered DFlash2 verification.

use std::rc::Rc;

use engine_core::speculative_decoding::dflash_drafter::DFlashDraftTarget;
use engine_core::speculative_decoding::drafter_discovery::DrafterPairing;
use mlx_bridge::{MlxArray, MlxDtype};
use model_primitives::PerformanceAttribution;
use runtime_integration::MlxRuntime;
use text_generation::RequestDecoderStateStack;
use text_generation::execution_error::TextExecutionError;
use text_generation::speculative::draft_round_target::{
    DraftRoundModel, DraftTreePreparation, EvaluatedTargetTokenChoices, RoundTree,
    VerifiedRoundTree,
};
use text_generation::speculative::draft_tree_size::DraftTreeTargetShape;
use text_generation::speculative::shortlist_candidates::{
    DraftShortlistTarget, TransposedDynamicRows,
};

use super::tree_forward::PrismDraftTreeVerification;
use crate::forward::PrismTernaryModel;
use crate::rotation::HadamardRotation;
use crate::rotation::prism_hadamard_probes::worker_process_kernel_capabilities;

impl DraftRoundModel for PrismTernaryModel {
    type RoundCommit = PrismDraftTreeVerification;

    fn runtime(&self) -> &MlxRuntime {
        &self.runtime
    }

    fn as_dflash_draft_target(&self) -> &dyn DFlashDraftTarget {
        self
    }

    fn target_pairing(&self) -> DrafterPairing {
        DrafterPairing {
            target_layer_count: self.config.layer_count() as i32,
            target_hidden_size: self.config.hidden_size() as i32,
            target_vocabulary_size: self.config.vocabulary_size() as i32,
            target_residual_lane_count: 1,
            supports_multi_lane_single_stream_taps: false,
        }
    }

    fn target_tree_shape(&self, drafter_block_size: u32) -> DraftTreeTargetShape {
        DraftTreeTargetShape {
            expert_count: 0,
            hidden_size: self.config.hidden_size(),
            query_heads_per_key_value_head:
                text_generation::speculative::draft_tree_size::query_heads_per_key_value_head(
                    self.config.query_head_count(),
                    self.config.key_value_head_count(),
                ),
            drafter_block_size,
        }
    }

    fn verify_tree_pass(
        &self,
        tree: RoundTree<'_>,
        decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<VerifiedRoundTree<Self::RoundCommit>, TextExecutionError> {
        let verification = self.verify_draft_tree(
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
        self.runtime.evaluate_arrays(&evaluation_arrays)?;
        let hidden_state_taps = verification
            .hidden_state_taps
            .iter()
            .map(|t| t.retain())
            .collect::<Result<Vec<_>, _>>()?;
        Ok(VerifiedRoundTree {
            hidden_state_taps,
            target_token_choices: EvaluatedTargetTokenChoices::RawLogits { per_row_logits },
            commit: verification,
        })
    }

    fn commit_tree_rows(
        &self,
        decoder_state: &mut RequestDecoderStateStack,
        round_commit: Self::RoundCommit,
        kept_row_indices: &[usize],
    ) -> Result<(), TextExecutionError> {
        self.commit_draft_tree(decoder_state, round_commit, kept_row_indices)
    }

    fn prepare_draft_tree_kernels(
        &mut self,
        attribution: &mut PerformanceAttribution,
    ) -> Result<Option<DraftTreePreparation>, TextExecutionError> {
        let caps = worker_process_kernel_capabilities(&self.runtime, attribution);
        let has_gdn_tree = caps.is_custom_kernel_supported(
            engine_core::kernel_capability_probes::GATED_DELTA_SEQUENCE,
        );
        if !has_gdn_tree {
            return Ok(None);
        }
        let has_matrix_units = caps
            .is_custom_kernel_supported(engine_core::kernel_capability_probes::ROW_BATCHED_MATMUL);
        if has_matrix_units {
            let converted_projection_count = self.convert_projections_to_register_order()?;
            self.enable_draft_tree_verification()?;
            self.enable_row_exact_tree_attention()?;
            Ok(Some(DraftTreePreparation {
                converted_projection_count,
                uses_register_ordered_kernels: true,
            }))
        } else {
            self.enable_draft_tree_verification()?;
            Ok(Some(DraftTreePreparation {
                converted_projection_count: 0,
                uses_register_ordered_kernels: false,
            }))
        }
    }
}

/// Shortlist target adapter pairing `PrismTernaryModel`'s rotated output head
/// with a static device-resident shortlist token-ID vector.
pub struct PrismShortlistTarget<'model> {
    pub model: &'model PrismTernaryModel,
    pub static_token_ids: &'model MlxArray,
    pub static_head_logits: &'model dyn Fn(&MlxArray) -> Result<MlxArray, TextExecutionError>,
}

impl DraftShortlistTarget for PrismShortlistTarget<'_> {
    type Rotation = Rc<HadamardRotation>;

    fn runtime(&self) -> &MlxRuntime {
        &self.model.runtime
    }

    fn static_token_ids(&self) -> &MlxArray {
        self.static_token_ids
    }

    fn static_shortlist_logits(
        &self,
        hidden_rows: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        (self.static_head_logits)(hidden_rows)
    }

    fn apply_dynamic_rotation(
        &self,
        rotation: &Self::Rotation,
        hidden_rows: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        Ok(self
            .model
            .rotate_activations(rotation, hidden_rows)?
            .into_activations())
    }

    fn dequantized_transposed_head_rows(
        &self,
        signed_ids: &[i32],
        activation_dtype: MlxDtype,
    ) -> Result<Option<TransposedDynamicRows<Self::Rotation>>, TextExecutionError> {
        let Some(rows_result) = self
            .model
            .weights
            .output_head
            .dequantized_rows_with_rotation(&self.model.runtime, signed_ids)
        else {
            return Ok(None);
        };
        let dequantized = rows_result?;
        let matched = if dequantized.rows.dtype() == activation_dtype {
            dequantized.rows
        } else {
            self.model
                .runtime
                .astype(&dequantized.rows, activation_dtype)?
        };
        let rows_transposed = self.model.runtime.transpose_axes(&matched, &[1, 0])?;
        Ok(Some(TransposedDynamicRows {
            rows_transposed,
            rotation: dequantized.rotation,
        }))
    }
}
