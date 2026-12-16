//! A target's one-token step attended through the row-exact kernel, so that a
//! draft tree's rows, which the same kernel verifies in one pass, get the bits
//! their one-token steps give (issues #2599 and #3174).
//!
//! MLX's attention changes kernels with the number of query rows, so a tree
//! verified in one MLX call does not match the one-token step. Scoring the
//! tree a few rows a call does match, and reads the whole context once a
//! call: over the dense 27B's 16 attention layers a 16-row tree cost 34.6 ms
//! that way at 2,048 keys and 61.7 ms at 10,240, against 19.2 and 33.9 ms
//! for one inexact call. The row-exact kernel costs 11.0 and 18.1 ms for the
//! tree and is the same arithmetic for one row, so it serves both. Combined
//! with position-keyed chunk widths (issue #2917), the dedicated zero-SRAM
//! single-row path (`row_exact_one_row_attention`, issue #2651) beats MLX
//! across measured context lengths (2,048 to 61,440 keys: 1.06x-1.28x faster)
//! while remaining bit-equal to verified tree rows on both dense and
//! mixture-of-experts targets.

use mlx_bridge::MlxArray;
use text_generation::execution_error::TextExecutionError;

use super::Qwen3_5ModelBase;
use crate::astro_decoder_state_cache::FullAttentionKeyValueState;
use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5FullAttentionWeights;
use crate::qwen3_5_core::model_math::row_exact_one_row_attention::{
    RowExactOneRowAttentionInputs, row_exact_one_row_attention, row_exact_one_row_attention_accepts,
};

impl Qwen3_5ModelBase {
    /// Whether this target attends row-exactly at every context length, for
    /// its one-token steps and its trees alike: any non-Flash-Next target
    /// (dense or sparse MoE) whose row-exact tree attention kernels were
    /// enabled when its drafter bound (issue #3174). Flash-Next / Qwen 4
    /// models route past-budget full-attention layers through sparse block
    /// attention and compare short-context linear chains against MLX SDPA,
    /// so they keep the `>= 2,048` threshold.
    pub(super) fn attends_row_exactly_at_every_position(&self) -> bool {
        should_attend_row_exactly_at_every_position(
            self.optional_accelerators
                .row_exact_tree_attention_kernels
                .is_some(),
            self.config.qwen4_exp_architecture().is_some(),
        )
    }

    /// A forward's attention half once its keys and values are stored: a
    /// one-token step of a target that attends row-exactly through the
    /// kernel, and everything else through MLX's attention.
    pub(super) fn attended_gated_and_projected(
        &self,
        (rotated_queries, output_gate): (&MlxArray, &MlxArray),
        (active_keys, active_values): (&MlxArray, &MlxArray),
        kv_state: &FullAttentionKeyValueState,
        full_attention_weights: &Qwen3_5FullAttentionWeights,
    ) -> Result<MlxArray, TextExecutionError> {
        if let Some(row_exact_output) = self.one_token_step_attended_row_exactly(
            rotated_queries,
            kv_state,
            output_gate,
            full_attention_weights,
        )? {
            return Ok(row_exact_output);
        }
        self.run_full_attention_computation(
            rotated_queries,
            active_keys,
            active_values,
            output_gate,
            (self.config.head_dimension() as f32).sqrt().recip(),
            &full_attention_weights.output_projection,
        )
    }

    /// A one-token step's whole attention half after its key and value are
    /// stored: the row-exact kernel's attention, Qwen's output gate and the
    /// output projection. `None` when this target's one-token step takes
    /// MLX's attention.
    fn one_token_step_attended_row_exactly(
        &self,
        rotated_queries: &MlxArray,
        kv_state: &FullAttentionKeyValueState,
        output_gate: &MlxArray,
        full_attention_weights: &Qwen3_5FullAttentionWeights,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        let scale = (self.config.head_dimension() as f32).sqrt().recip();
        let Some(attended) =
            self.one_row_attention_through_the_row_exact_kernel(rotated_queries, kv_state, scale)?
        else {
            return Ok(None);
        };
        // Tokens before heads, then every head's features side by side, and
        // the decode step's own gate: sigmoid, then multiply.
        let merged_heads = self.runtime.reshape(
            &self.runtime.transpose_axes(&attended, &[0, 2, 1, 3])?,
            &[1, 1, output_gate.shape()[2]],
        )?;
        let gated = self
            .runtime
            .multiply(&merged_heads, &self.runtime.sigmoid(output_gate)?)?;
        Ok(Some(self.quantized_linear(
            &gated,
            &full_attention_weights.output_projection,
        )?))
    }

    /// One token's attention over the stored keys, the token's own included,
    /// through the row-exact kernel, with heads still apart:
    /// `[1, query heads, 1, head size]`. `None` when this target's one-token
    /// step takes MLX's attention, or the kernel does not take these inputs.
    fn one_row_attention_through_the_row_exact_kernel(
        &self,
        rotated_queries: &MlxArray,
        kv_state: &FullAttentionKeyValueState,
        scale: f32,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        if rotated_queries.shape().get(2) != Some(&1)
            || !self.attends_row_exactly_at_every_position()
        {
            return Ok(None);
        }
        let (Some(kernels), Some(key_slab), Some(value_slab)) = (
            self.optional_accelerators
                .row_exact_tree_attention_kernels
                .as_ref(),
            kv_state.keys_state(),
            kv_state.values_state(),
        ) else {
            return Ok(None);
        };
        // The token's own key and value are already stored at `offset_tokens - 1`:
        // run the dedicated single-row fast path without uploading chain tables.
        let kernel_inputs = RowExactOneRowAttentionInputs {
            queries: rotated_queries,
            key_slab,
            value_slab,
            context_length: kv_state.offset_tokens() - 1,
            scale,
        };
        if !row_exact_one_row_attention_accepts(&kernel_inputs) {
            return Ok(None);
        }
        Ok(Some(row_exact_one_row_attention(
            &self.runtime,
            kernels,
            &kernel_inputs,
        )?))
    }
}

/// Pure policy predicate for [`Qwen3_5ModelBase::attends_row_exactly_at_every_position`].
const fn should_attend_row_exactly_at_every_position(
    has_row_exact_kernels: bool,
    is_qwen4_exp: bool,
) -> bool {
    has_row_exact_kernels && !is_qwen4_exp
}

#[cfg(test)]
mod one_row_exact_attention_tests {
    use super::should_attend_row_exactly_at_every_position;

    #[test]
    fn should_enable_row_exact_attention_for_dense_and_standard_moe_targets_only() {
        assert!(should_attend_row_exactly_at_every_position(true, false));
        assert!(!should_attend_row_exactly_at_every_position(true, true));
        assert!(!should_attend_row_exactly_at_every_position(false, false));
        assert!(!should_attend_row_exactly_at_every_position(false, true));
    }
}
