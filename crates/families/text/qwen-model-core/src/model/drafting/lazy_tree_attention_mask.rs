//! On-demand materialization of a draft tree's `[rows, context + rows]`
//! additive full-attention mask (`#3610`).
//!
//! Row-exact matrix-unit tree attention, quantized KV tree attention, and
//! Qwen 4 Sparse Attention never read an explicit additive float mask, yet
//! building one eagerly on every round allocates `O(rows * context)` host
//! memory, uploads it across the MLX bridge, and dispatches a dtype-cast
//! kernel (`> 4 MiB` per round at 128K context). Keeping the mask lazy
//! eliminates all host allocation and device transfers on accelerated passes
//! while preserving identical fallback semantics when MLX masked SDPA runs.

use std::cell::OnceCell;

use engine_core::speculative_decoding::tree_rows::TreeRows;
use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;

use crate::model_math::gated_delta_tree::UploadedTreeRowChains;

/// The rows of one draft tree on the GPU, shared by every layer of a pass.
pub struct TreeRowInputs {
    pub row_count: i32,
    /// int32 [rows]: each row's absolute position.
    pub positions: MlxArray,
    /// Lazily materialized [rows, context + rows] additive mask in the
    /// activations' dtype; untouched when row-exact, quantized, or sparse
    /// tree attention serves every full-attention layer.
    pub attention_mask: LazyTreeAttentionMask,
    /// int32 [rows x window]: each row's convolution inputs, as indices into
    /// the convolution state's rows followed by the tree's rows.
    pub convolution_windows: MlxArray,
    pub row_chains: UploadedTreeRowChains,
}

impl TreeRowInputs {
    /// Materializes or returns the cached fallback additive attention mask.
    pub fn fallback_attention_mask<'tree>(
        &'tree self,
        runtime: &MlxRuntime,
    ) -> Result<&'tree MlxArray, TextExecutionError> {
        self.attention_mask.get_or_build(runtime)
    }
}

/// Lazily constructed `[rows, context + rows]` additive mask (`0.0` where a
/// tree row may attend to prior context and its own ancestors, `-inf` elsewhere).
pub struct LazyTreeAttentionMask {
    tree_rows: TreeRows,
    context_offset: i32,
    activation_dtype: MlxDtype,
    materialized_mask: OnceCell<MlxArray>,
}

impl LazyTreeAttentionMask {
    /// Records the tree topology, prior context length, and target dtype
    /// without allocating or uploading the mask tensor until requested.
    pub fn new(
        tree_rows: TreeRows,
        context_offset: i32,
        activation_dtype: MlxDtype,
    ) -> Result<Self, TextExecutionError> {
        if context_offset < 0 {
            return Err(TextExecutionError::InvalidInput {
                description: "draft-tree context offset must not be negative",
            });
        }
        let row_count = tree_rows.row_count();
        if row_count == 0 || tree_rows.parent_rows.len() != row_count {
            return Err(TextExecutionError::InvalidInput {
                description: "draft-tree mask requires at least one row with matching parent links",
            });
        }
        Ok(Self {
            tree_rows,
            context_offset,
            activation_dtype,
            materialized_mask: OnceCell::new(),
        })
    }

    /// Returns whether the device mask tensor has already been materialized.
    #[must_use]
    pub fn is_materialized(&self) -> bool {
        self.materialized_mask.get().is_some()
    }

    /// Materializes and caches the `[rows, context + rows]` additive mask on
    /// first fallback access, returning the cached device array thereafter.
    pub fn get_or_build<'mask>(
        &'mask self,
        runtime: &MlxRuntime,
    ) -> Result<&'mask MlxArray, TextExecutionError> {
        if let Some(existing_mask) = self.materialized_mask.get() {
            return Ok(existing_mask);
        }
        let built_mask = build_additive_tree_mask_array(
            runtime,
            &self.tree_rows,
            self.context_offset,
            self.activation_dtype,
        )?;
        let _ = self.materialized_mask.set(built_mask);
        self.materialized_mask
            .get()
            .ok_or(TextExecutionError::InvalidInput {
                description: "lazy draft-tree attention mask cell was empty after initialization",
            })
    }
}

/// Builds the host `[rows, context + rows]` additive visibility buffer so host
/// unit tests can verify mask geometry alongside GPU materialization tests.
#[must_use]
pub(crate) fn build_additive_tree_mask_values(
    tree_rows: &TreeRows,
    context_offset: usize,
) -> Vec<f32> {
    let row_count = tree_rows.row_count();
    let total_column_count = context_offset + row_count;
    let ancestor_visibility = tree_rows.ancestor_visibility();
    let mut additive_mask_values = vec![0.0_f32; row_count * total_column_count];
    for query_row_index in 0..row_count {
        for tree_column_index in 0..row_count {
            if !ancestor_visibility[query_row_index * row_count + tree_column_index] {
                let flat_index =
                    query_row_index * total_column_count + context_offset + tree_column_index;
                additive_mask_values[flat_index] = f32::NEG_INFINITY;
            }
        }
    }
    additive_mask_values
}

fn build_additive_tree_mask_array(
    runtime: &MlxRuntime,
    tree_rows: &TreeRows,
    context_offset: i32,
    activation_dtype: MlxDtype,
) -> Result<MlxArray, TextExecutionError> {
    let row_count = tree_rows.row_count();
    let context_column_count = context_offset as usize;
    let additive_mask_values = build_additive_tree_mask_values(tree_rows, context_column_count);
    let mask_shape = [row_count as i32, (context_column_count + row_count) as i32];
    let float32_mask = runtime.array_from_f32(&additive_mask_values, &mask_shape)?;
    if activation_dtype == MlxDtype::Float32 {
        return Ok(float32_mask);
    }
    Ok(runtime.astype(&float32_mask, activation_dtype)?)
}

#[cfg(test)]
#[path = "lazy_tree_attention_mask_tests.rs"]
mod lazy_tree_attention_mask_tests;
