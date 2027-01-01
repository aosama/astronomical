//! Thin Qwen 3.5 adapter around
//! `model_primitives::gated_delta::gated_delta_tree_commit_policy`.

pub use model_primitives::gated_delta::gated_delta_tree_commit_policy::{
    CONSERVATIVE_APPLE_SILICON_SLC_BUDGET_BYTES, DEFAULT_TREE_VERIFY_LAYERS_PER_SLICE,
    GatedDeltaShape, GatedDeltaTreeCommitMode, GatedDeltaTreeCommitPolicyInputs,
    default_tree_commit_mode_for_shape, prove_gated_delta_tree_commit_kernels,
    select_gated_delta_tree_commit_mode,
};

/// Deterministically selects `OverlappedFoldDeltas` vs `PrologueFusedLazyCommit`
/// for `config` using the default 4-layer `async_eval` slice geometry.
#[must_use]
pub fn default_tree_commit_mode_for_config(
    config: &crate::qwen3_5_core::decoder::Qwen3_5Config,
    streams_weights_between_layers: bool,
) -> GatedDeltaTreeCommitMode {
    let gdn_layers_in_slice = (0..config.layer_count() as usize)
        .take(DEFAULT_TREE_VERIFY_LAYERS_PER_SLICE as usize)
        .filter(|&layer_index| !config.decoder_layer_is_full_attention(layer_index))
        .count() as u32;
    default_tree_commit_mode_for_shape(
        GatedDeltaShape {
            linear_value_head_count: config.linear_value_head_count(),
            linear_value_head_dimension: config.linear_value_head_dimension(),
            linear_key_head_dimension: config.linear_key_head_dimension(),
        },
        gdn_layers_in_slice,
        streams_weights_between_layers,
    )
}
