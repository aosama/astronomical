//! Pure Apple Neural Engine DFlash2 speculative drafter MIL builders.

pub mod drafter_attention;
pub mod drafter_layer;
pub mod drafter_program;
pub mod drafter_shape;
pub mod drafter_weights;
pub mod dynamic_convolution;

pub use drafter_program::{
    DRAFTER_BLOCK_EMBEDDINGS_NAME, DRAFTER_BLOCK_ROTARY_COSINES_NAME,
    DRAFTER_BLOCK_ROTARY_SINES_NAME, DRAFTER_CONTEXT_ROTARY_COSINES_NAME,
    DRAFTER_CONTEXT_ROTARY_SINES_NAME, DRAFTER_CONTEXT_SLOT_START_NAME,
    DRAFTER_FULL_CONTEXT_MASK_NAME, DRAFTER_INGEST_KV_OUTPUT_PREFIX,
    DRAFTER_PROPOSAL_HIDDEN_OUTPUT_NAME, DRAFTER_SELECTOR_PROJECTED_OUTPUT_NAME,
    DRAFTER_SLIDING_CONTEXT_MASK_NAME, build_dflash_drafter_package, draft_round_function_name,
    draft_round_interface, drafter_ingest_kv_output_name, drafter_kv_state_name,
    drafter_tap_input_name, ingest_context_function_name, ingest_context_interface,
};
pub use drafter_shape::{
    DFlashDrafterError, DFlashDrafterShape, DRAFTER_INGEST_CONTEXT_WIDTH,
    DRAFTER_KV_COMPACTION_HEADROOM, DrafterLayerAttentionKind, DrafterWeightEncoding,
};
pub use drafter_weights::{
    DFlashDrafterPackageWeights, DrafterConvWeights, DrafterLayerWeights, DrafterLinearWeight,
};

#[cfg(test)]
mod drafter_rewind_tests;
#[cfg(test)]
#[path = "drafter_tests.rs"]
mod tests;
