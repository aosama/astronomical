//! DFlash2 draft-tree verification and commit/rewind over `Qwen35MoeModel`.

use crate::forward::Qwen35MoeModel;

text_generation::impl_hybrid_dflash_target!(Qwen35MoeModel);

text_generation::impl_hybrid_draft_tree_and_round!(
    Qwen35MoeModel,
    MoeDraftTreeVerification,
    MoeTreeLayerRows,
    "qwen35-moe tree decoder state kind does not match layer weights",
    forward_layer = |this, hidden, inputs, context_offset, layer_index, layer_state| {
        let guard = this.layer_weights(layer_index)?;
        this.forward_tree_decoder_layer(
            hidden,
            inputs,
            context_offset,
            layer_index,
            guard.layer(),
            layer_state,
        )
    },
    expert_count = |this| this.config.expert_count(),
    convert_projections = |this| this.convert_output_head_to_register_order()
);
