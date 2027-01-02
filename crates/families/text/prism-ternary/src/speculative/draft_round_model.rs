//! Hadamard-aware two-tier `PrismDraftVocabulary` shortlist installation and
//! scoring for `PrismTernaryModel`.

use std::rc::Rc;
use std::sync::Arc;

use engine_core::speculative_decoding::dflash_drafter::{
    DynamicContextShortlist, SlotCandidates, StaticShortlistLookup,
};
use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};
use text_generation::execution_error::TextExecutionError;
use text_generation::speculative::draft_round_target::DraftShortlistDeviceState;
use text_generation::speculative::draft_vocabulary::{
    GenericDraftVocabulary, build_evaluated_generic_draft_vocabulary, gather_owned_affine_rows,
    gather_register_ordered_rows_as_affine, resolve_model_shortlist_token_ids,
    score_shortlist_with_dynamic_ring, validate_shortlist_token_ids,
};
use text_generation::speculative::shortlist_candidates::match_dtype_and_transpose_dynamic_rows;

use crate::forward::PrismTernaryModel;
use crate::rotation::HadamardRotation;
use crate::weights::{
    HadamardRotatedWeights, PrismProjection, PrismProjectionStorage,
    convert_prism_projection_to_register_order,
};

const PRISM_SHORTLIST_HEAD_NAME: &str = "prism_draft_vocabulary.output_head";

/// Narrowed static shortlist output head for `PrismTernaryModel`, preserving
/// any shared `HadamardRotation` on rotated output heads.
pub type PrismDraftVocabulary = GenericDraftVocabulary<PrismProjection>;

text_generation::define_hybrid_shortlist_target!(
    struct = PrismShortlistTarget,
    model = PrismTernaryModel,
    rotation = Rc<HadamardRotation>,
    apply_rotation = |this, rotation, hidden_rows| {
        Ok(this
            .model
            .rotate_activations(rotation, hidden_rows)?
            .into_activations())
    },
    dequantize = |this, signed_ids, activation_dtype| {
        let Some(rows_result) = this
            .model
            .weights
            .output_head
            .dequantized_rows_with_rotation(&this.model.runtime, signed_ids)
        else {
            return Ok(None);
        };
        let unpacked = rows_result?;
        Ok(Some(match_dtype_and_transpose_dynamic_rows(
            &this.model.runtime,
            unpacked.rows,
            activation_dtype,
            unpacked.rotation,
        )?))
    }
);

impl PrismTernaryModel {
    pub fn install_draft_vocabulary(
        &mut self,
        tokenizer_json_bytes: Option<&[u8]>,
        active_memory_limit_bytes: usize,
        uses_register_ordered_kernels: bool,
    ) -> Result<(), TextExecutionError> {
        let vocab_size = self.config.vocabulary_size() as usize;
        let Some(token_ids) = resolve_model_shortlist_token_ids(
            &self.runtime,
            tokenizer_json_bytes,
            vocab_size,
            active_memory_limit_bytes,
            0,
        ) else {
            return Ok(());
        };
        let reg_kernels = uses_register_ordered_kernels
            .then_some(self.kernels.register_ordered_kernels.as_ref())
            .flatten();
        self.draft_vocabulary = gather_prism_draft_vocabulary(
            &self.runtime,
            &self.weights.output_head,
            token_ids,
            vocab_size,
            reg_kernels,
        )?;
        Ok(())
    }

    #[must_use]
    pub fn static_shortlist_lookup(&self) -> Option<Arc<StaticShortlistLookup>> {
        self.draft_vocabulary
            .as_ref()
            .and_then(GenericDraftVocabulary::active_lookup)
    }

    pub fn score_draft_shortlist(
        &self,
        dynamic_shortlist: Option<&DynamicContextShortlist>,
        memo_slot: &mut Option<Box<dyn DraftShortlistDeviceState>>,
        hidden_rows: &MlxArray,
        candidate_count: i32,
    ) -> Result<Option<SlotCandidates>, TextExecutionError> {
        let Some(vocab) = self
            .draft_vocabulary
            .as_ref()
            .filter(|v| v.enabled_for_serving)
        else {
            return Ok(None);
        };
        let project_fn = |rows: &MlxArray| self.project(rows, &vocab.shortlist_head);
        let target = PrismShortlistTarget {
            model: self,
            static_token_ids: &vocab.gpu_token_ids,
            static_head_logits: &project_fn,
        };
        score_shortlist_with_dynamic_ring(
            &target,
            text_generation::speculative::draft_round_target::ShortlistScoreRequest {
                dynamic_shortlist,
                device_memo_slot: memo_slot,
                hidden_rows,
                candidate_count,
            },
        )
    }
}

fn gather_prism_draft_vocabulary(
    runtime: &MlxRuntime,
    output_head: &PrismProjection,
    token_ids: Vec<u32>,
    vocabulary_size: usize,
    register_kernels: Option<&model_primitives::row_batched_matmul::RowBatchedMatmulKernels>,
) -> Result<Option<PrismDraftVocabulary>, TextExecutionError> {
    validate_shortlist_token_ids(&token_ids, vocabulary_size)?;
    let signed_rows: Vec<i32> = token_ids.iter().map(|&id| id as i32).collect();
    let Some(mut shortlist_head) = slice_prism_projection_rows(runtime, output_head, &signed_rows)?
    else {
        return Ok(None);
    };
    if let Some(kernels) = register_kernels {
        convert_prism_projection_to_register_order(runtime, kernels, &mut shortlist_head)?;
    }
    Ok(Some(build_evaluated_generic_draft_vocabulary(
        runtime,
        shortlist_head,
        token_ids,
        vocabulary_size,
    )?))
}

fn slice_prism_projection_rows(
    runtime: &MlxRuntime,
    output_head: &PrismProjection,
    signed_rows: &[i32],
) -> Result<Option<PrismProjection>, MlxRuntimeError> {
    let storage = match &output_head.storage {
        PrismProjectionStorage::Bound(bound) => {
            PrismProjectionStorage::Bound(gather_owned_affine_rows(runtime, bound, signed_rows)?)
        }
        PrismProjectionStorage::RegisterOrdered(reg) => PrismProjectionStorage::Bound(
            gather_register_ordered_rows_as_affine(runtime, reg, signed_rows)?,
        ),
        PrismProjectionStorage::HadamardRotated(rot) => {
            PrismProjectionStorage::HadamardRotated(HadamardRotatedWeights {
                weights: gather_owned_affine_rows(runtime, &rot.weights, signed_rows)?,
                rotation: Rc::clone(&rot.rotation),
            })
        }
        PrismProjectionStorage::HadamardRotatedRegisterOrdered(rot) => {
            PrismProjectionStorage::HadamardRotated(HadamardRotatedWeights {
                weights: gather_register_ordered_rows_as_affine(runtime, &rot.weight, signed_rows)?,
                rotation: Rc::clone(&rot.rotation),
            })
        }
        PrismProjectionStorage::FusedIntoParent => return Ok(None),
    };
    Ok(Some(PrismProjection {
        module_name: PRISM_SHORTLIST_HEAD_NAME.to_owned(),
        storage,
    }))
}
