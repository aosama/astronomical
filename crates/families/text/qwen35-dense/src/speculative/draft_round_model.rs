//! `DraftShortlistTarget` adapter for `Qwen35DenseModel` (native output head,
//! zero rotation overhead). `DraftRoundModel` is generated in `tree_forward.rs`.

use text_generation::speculative::shortlist_candidates::match_dtype_and_transpose_dynamic_rows;

use crate::forward::Qwen35DenseModel;

text_generation::define_hybrid_shortlist_target!(
    struct = DenseShortlistTarget,
    model = Qwen35DenseModel,
    rotation = (),
    apply_rotation = |_this, _rotation, hidden_rows| { Ok(hidden_rows.retain()?) },
    dequantize = |this, signed_ids, activation_dtype| {
        let Some(rows_result) = this
            .model
            .weights
            .output_head
            .dequantized_rows(
                &this.model.runtime,
                signed_ids,
                "restore MLX affine layout from a register-ordered dense projection",
            )
        else {
            return Ok(None);
        };
        Ok(Some(match_dtype_and_transpose_dynamic_rows(
            &this.model.runtime,
            rows_result?,
            activation_dtype,
            Some(()),
        )?))
    }
);
