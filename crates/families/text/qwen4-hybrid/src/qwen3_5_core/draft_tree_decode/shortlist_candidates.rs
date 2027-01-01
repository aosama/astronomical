//! Qwen adapter implementing `text_generation::speculative::shortlist_candidates::DraftShortlistTarget`
//! against `Qwen3_5ModelBase` and `DraftVocabulary`.

use engine_core::speculative_decoding::dflash_drafter::{DynamicContextShortlist, SlotCandidates};
use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;
use text_generation::speculative::draft_round_target::DraftShortlistDeviceState;
use text_generation::speculative::shortlist_candidates::{
    DraftShortlistTarget, DynamicShortlistDeviceMemo, TransposedDynamicRows,
    score_shortlist_candidates,
};

use crate::qwen3_5_core::model::Qwen3_5ModelBase;
use crate::qwen3_5_core::model_math::draft_vocabulary::DraftVocabulary;

struct QwenDraftShortlistTarget<'target> {
    model_base: &'target Qwen3_5ModelBase,
    draft_vocabulary: &'target DraftVocabulary,
}

impl DraftShortlistTarget for QwenDraftShortlistTarget<'_> {
    type Rotation = ();

    fn runtime(&self) -> &MlxRuntime {
        self.model_base.runtime()
    }

    fn static_token_ids(&self) -> &MlxArray {
        &self.draft_vocabulary.device_token_ids
    }

    fn static_shortlist_logits(
        &self,
        hidden_rows: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        self.model_base
            .quantized_linear(hidden_rows, &self.draft_vocabulary.output_head)
    }

    fn apply_dynamic_rotation(
        &self,
        _rotation: &Self::Rotation,
        hidden_rows: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        hidden_rows.retain().map_err(Into::into)
    }

    fn dequantized_transposed_head_rows(
        &self,
        signed_ids: &[i32],
        activation_dtype: MlxDtype,
    ) -> Result<Option<TransposedDynamicRows<Self::Rotation>>, TextExecutionError> {
        let runtime = self.model_base.runtime();
        let Some(dequantized_outcome) = self
            .model_base
            .weights
            .language_model_head_weights
            .dequantized_rows(runtime, signed_ids)
        else {
            return Ok(None);
        };
        let dequantized = dequantized_outcome?;
        let matched_rows = if dequantized.dtype() == activation_dtype {
            dequantized
        } else {
            runtime.astype(&dequantized, activation_dtype)?
        };
        Ok(Some(TransposedDynamicRows {
            rows_transposed: runtime.transpose_axes(&matched_rows, &[1, 0])?,
            rotation: None,
        }))
    }
}

pub(super) fn score_qwen_shortlist_candidates_if_serving(
    model_base: &Qwen3_5ModelBase,
    dynamic_shortlist: Option<&DynamicContextShortlist>,
    device_memo_slot: &mut Option<Box<dyn DraftShortlistDeviceState>>,
    hidden_rows: &MlxArray,
    candidate_count: i32,
) -> Result<Option<SlotCandidates>, TextExecutionError> {
    let Some(draft_vocabulary) = model_base
        .optional_accelerators
        .draft_vocabulary
        .as_deref()
        .filter(|draft_vocabulary| draft_vocabulary.is_serving)
    else {
        return Ok(None);
    };
    let memo =
        device_memo_slot.get_or_insert_with(|| Box::new(DynamicShortlistDeviceMemo::<()>::new()));
    let Some(typed_memo) = memo
        .as_any_mut()
        .downcast_mut::<DynamicShortlistDeviceMemo<()>>()
    else {
        return Ok(None);
    };
    let adapter = QwenDraftShortlistTarget {
        model_base,
        draft_vocabulary,
    };
    score_shortlist_candidates(
        &adapter,
        dynamic_shortlist,
        typed_memo,
        hidden_rows,
        candidate_count,
    )
    .map(Some)
}
