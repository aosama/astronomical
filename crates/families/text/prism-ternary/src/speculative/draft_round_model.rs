//! `DraftShortlistTarget` adapter for `PrismTernaryModel` (rotated output head).
//! `DraftRoundModel` is generated in `tree_forward.rs`.

use std::rc::Rc;

use text_generation::speculative::shortlist_candidates::match_dtype_and_transpose_dynamic_rows;

use crate::forward::PrismTernaryModel;
use crate::rotation::HadamardRotation;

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
        let dequantized = rows_result?;
        Ok(Some(match_dtype_and_transpose_dynamic_rows(
            &this.model.runtime,
            dequantized.rows,
            activation_dtype,
            dequantized.rotation,
        )?))
    }
);
