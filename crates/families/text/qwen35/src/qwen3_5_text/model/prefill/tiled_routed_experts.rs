//! A prompt chunk's routed experts through the tiled sorted-expert kernels:
//! gate, up and their SwiGLU in one kernel straight from the token rows
//! (gate and up are never written), then the tiled down projection over the
//! sorted activations, all with MLX's bits.
//!
//! On a 35B-A3B layer over a 2,048-token chunk this took 17.2% less GPU time
//! than the route before it (the sorted-expert matmul for gate and for up,
//! MLX's compiled SwiGLU, MLX's sorted `gather_qmm` for down), faster in 12
//! of 12 rounds, with the same down outputs to the bit
//! (`cargo measure sorted-expert-tiled-layer-verdict`, M5 Pro, 2026-11-27);
//! 13.7% less over an 8,192-token chunk. At 6 bits, against MLX's own sorted
//! route, 26.3% less at 2,048 tokens and 23.3% at 8,192, same bits; a served
//! 2,048-token chunk of Tiel-Coder 35B-A3B oQ6e ran 7.1% faster with its
//! final logits unchanged (`cargo measure sorted-expert-matmul-served-chunk`).
//! Gate/up tiles widen from 96 to 128 rows once the average rows an expert
//! reach 96 (Automatic's 4,096-token MoE chunk on M5): −2.5% wall on 6-bit
//! 35B shapes with the 64-row down tile kept
//! (`cargo measure tiel-6bit-tile-rows`). 2-bit group-64 stacks take the same
//! kernels. On Ornith 1.5 122B shapes at 4,096 tokens, four layers took 10.2%
//! less GPU time than MLX's sorted route, faster in 12 of 12 rounds, with the
//! same down outputs (`cargo measure ornith-122b-tiled-expert-verdict`).
//! A draft verify stays on MLX's gather: a served 4-row round has 32
//! assignments, under the 64-assignment sort floor, and these kernels take
//! chunks averaging at least 4 rows an expert (`TILED_MINIMUM_AVERAGE_ROWS_PER_EXPERT`).

use mlx_bridge::MlxArray;
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_text::model::streamed_expert_assignment_steps::SortedAssignments;
use crate::qwen3_5_text::model::token_row_gate_up::{experts_per_token, is_refusal};

/// The fewest sorted rows per expert, on average, at which a chunk takes the
/// fused tiled gate/up/SwiGLU + down kernels. Lowering from 16 to 4 paired with
/// 64-row narrow gate/up tiles (`NARROW_GATE_UP_SCHEDULE`, #3174) keeps
/// 128–511-token prompts and prefill tail chunks on the fused kernels
/// (-13.7% at 128 tokens and -21.9% combined at 256 tokens vs the untiled
/// route, 12 of 12 rounds, 0 mismatched bits) while leaving 64-token chunks
/// (2 rows/expert) on the existing route.
const TILED_MINIMUM_AVERAGE_ROWS_PER_EXPERT: usize = 4;
use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights;
use crate::qwen3_5_text::expert_streaming::expert_pager::Qwen3_5PagedExpertWeights;
use crate::qwen3_5_text::model::Qwen3_5Model;
use crate::sorted_expert_matmul::{
    ExpertStack, SortedExpertProjectionError, TILED_WEIGHT_BITS,
    sorted_expert_swiglu_from_token_rows, tiled_sorted_expert_matmul,
};
use jangtq2_qwen35::configuration::Jangtq2CodebookRotation;

impl Qwen3_5Model {
    /// The chunk's routed down outputs `[assignments, 1, hidden]` in sorted
    /// order, or `None` when it keeps the routes before the tiled kernels: no
    /// proven kernels for the stacks' width, an unsorted or short chunk,
    /// rotated activations, or weights the kernels do not read (they refuse
    /// them rather than misread them).
    pub(in crate::qwen3_5_text::model) fn tiled_routed_expert_outputs(
        &self,
        hidden_states: &MlxArray,
        paged_expert_weights: &Qwen3_5PagedExpertWeights,
        sorted_assignments: Option<&SortedAssignments>,
        selected_expert_indices: &MlxArray,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        let accelerators = &self.optional_accelerators;
        let (Some(kernels), Some((_, sorted_indices, _, sorted_order))) = (
            accelerators.sorted_expert_tiled_kernels.as_ref(),
            sorted_assignments,
        ) else {
            return Ok(None);
        };
        if accelerators
            .sorted_expert_matmul_paused_for_measurement
            .get()
            || !self.takes_tiled_routed_experts(paged_expert_weights, selected_expert_indices)
        {
            return Ok(None);
        }
        let (Some(gate), Some(up), Some(down)) = (
            tiled_expert_stack_of(&paged_expert_weights.gate_projection),
            tiled_expert_stack_of(&paged_expert_weights.up_projection),
            tiled_expert_stack_of(&paged_expert_weights.down_projection),
        ) else {
            return Ok(None);
        };
        let experts_per_token = experts_per_token(selected_expert_indices)?;
        let routed_outputs = match sorted_expert_swiglu_from_token_rows(
            &self.runtime,
            kernels,
            (hidden_states, sorted_order, sorted_indices),
            experts_per_token,
            (&gate, &up),
        ) {
            Ok(activated) => tiled_sorted_expert_matmul(
                &self.runtime,
                kernels,
                &activated,
                &down,
                sorted_indices,
            ),
            Err(projection_error) => Err(projection_error),
        };
        match routed_outputs {
            Ok(routed_outputs) => Ok(Some(routed_outputs)),
            Err(refusal) if is_refusal(&refusal) => Ok(None),
            Err(projection_error) => Err(tiled_kernel_error(projection_error)),
        }
    }

    /// Whether the chunk is one the kernels were measured on: no activation
    /// rotation on any of the three projections, and at least
    /// `TILED_MINIMUM_AVERAGE_ROWS_PER_EXPERT` rows an expert on average.
    fn takes_tiled_routed_experts(
        &self,
        paged_expert_weights: &Qwen3_5PagedExpertWeights,
        selected_expert_indices: &MlxArray,
    ) -> bool {
        let rotations_absent = [
            paged_expert_weights.gate_activation_rotation,
            paged_expert_weights.up_activation_rotation,
            paged_expert_weights.down_activation_rotation,
        ]
        .iter()
        .all(|rotation| *rotation == Jangtq2CodebookRotation::NoRotation);
        should_take_tiled_routed_experts(
            rotations_absent,
            selected_expert_indices.element_count(),
            self.config.expert_count() as usize,
        )
    }
}

/// Pure eligibility predicate for [`Qwen3_5Model::takes_tiled_routed_experts`].
#[must_use]
const fn should_take_tiled_routed_experts(
    rotations_absent: bool,
    assignment_count: usize,
    expert_count: usize,
) -> bool {
    rotations_absent
        && expert_count > 0
        && assignment_count >= TILED_MINIMUM_AVERAGE_ROWS_PER_EXPERT * expert_count
}

/// The kernels' view of an affine group-64 stack at a width they read
/// (`TILED_WEIGHT_BITS`); `None` for any other packing, which keeps MLX's
/// route. Whether this GPU proved that width is the kernels' own refusal.
fn tiled_expert_stack_of(affine_weights: &Qwen3_5AffineWeights) -> Option<ExpertStack<'_>> {
    match affine_weights {
        Qwen3_5AffineWeights::Quantized {
            packed_weight,
            quantization_scales,
            quantization_biases,
            quantization_bits,
            quantization_group_size: 64,
        } if TILED_WEIGHT_BITS.contains(quantization_bits) => Some(ExpertStack {
            packed_weight,
            scales: quantization_scales,
            biases: quantization_biases,
        }),
        _ => None,
    }
}

fn tiled_kernel_error(projection_error: SortedExpertProjectionError) -> TextExecutionError {
    TextExecutionError::Runtime(runtime_integration::MlxRuntimeError::RuntimeOperation {
        operation: "multiply the routed experts through the tiled sorted-expert kernels",
        description: projection_error.to_string(),
    })
}

#[cfg(test)]
mod tiled_routed_experts_tests {
    use super::should_take_tiled_routed_experts;

    #[test]
    fn should_enable_tiled_routed_experts_at_four_or_more_rows_per_expert_without_rotations() {
        // Positive & boundary (256 experts, top-8): 128 tokens = 1,024 assignments = 4 rows/expert.
        assert!(should_take_tiled_routed_experts(true, 128 * 8, 256));
        assert!(should_take_tiled_routed_experts(true, 512 * 8, 256));
        // Negative: 64 tokens = 2 rows/expert, 127 tokens < 4 rows/expert, rotated, or 0 experts.
        assert!(!should_take_tiled_routed_experts(true, 64 * 8, 256));
        assert!(!should_take_tiled_routed_experts(true, 128 * 8 - 1, 256));
        assert!(!should_take_tiled_routed_experts(false, 2048 * 8, 256));
        assert!(!should_take_tiled_routed_experts(true, 2048 * 8, 0));
    }
}
