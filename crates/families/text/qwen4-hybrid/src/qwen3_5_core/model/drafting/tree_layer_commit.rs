//! Draft-tree post-verification state commit helpers (`#3573`), delegating to
//! `text_generation::layers` so every text family shares one commit path.

use mlx_bridge::{MlxArray, MlxMetalKernel};
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;
use text_generation::layers::gated_delta_layer::commit_gdn_tree_state;

use crate::qwen3_5_core::astro_decoder_state_cache::{ConvolutionState, GatedDeltaRecurrentState};

use super::TreeLayerRows;

pub use text_generation::layers::full_attention_layer::commit_full_attention_tree_rows as commit_tree_key_value_rows;
pub use text_generation::speculative::draft_session::is_contiguous_row_prefix;

/// Advances the DeltaNet convolution window and stages a zero-dispatch
/// `PendingGatedDeltaRankACommit` consumed by the next draft-tree round's
/// prologue-fused verification kernel (`#3573`), alongside a lazy zero-shuffle
/// `fold_deltas` fallback array for turn end or persistence.
pub(super) fn commit_linear_attention(
    runtime: &MlxRuntime,
    fold_deltas_kernel: &MlxMetalKernel,
    linear_rows: TreeLayerRows,
    kept_row_positions: &[usize],
    kept_rows: &MlxArray,
    stage_lazy_prologue_commit: bool,
    (convolution_state, recurrent_state): (&mut ConvolutionState, &mut GatedDeltaRecurrentState),
) -> Result<(), TextExecutionError> {
    let TreeLayerRows::LinearAttention {
        mixed_queries_keys_values,
        keys,
        decays,
        deltas,
    } = linear_rows
    else {
        return Err(TextExecutionError::InvalidInput {
            description: "a DeltaNet commit needs DeltaNet rows",
        });
    };
    commit_gdn_tree_state(
        runtime,
        fold_deltas_kernel,
        &mixed_queries_keys_values,
        (keys, decays, deltas),
        kept_row_positions,
        kept_rows,
        stage_lazy_prologue_commit,
        (convolution_state, recurrent_state),
    )
}
