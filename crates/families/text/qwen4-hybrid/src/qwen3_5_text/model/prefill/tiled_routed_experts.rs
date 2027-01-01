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
use crate::qwen3_5_text::sorted_expert_matmul::{
    ExpertStack, SortedExpertProjectionError, TILED_WEIGHT_BITS,
    sorted_expert_swiglu_from_token_rows, tiled_sorted_expert_matmul,
};

impl Qwen3_5Model {
    /// The chunk's routed down outputs `[assignments, 1, hidden]` in sorted
    /// order, or `None` when it keeps the routes before the tiled kernels: no
    /// proven kernels for the stacks' width, an unsorted or short chunk, or
    /// weights the kernels do not read (they refuse them rather than misread
    /// them).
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
            || !self.takes_tiled_routed_experts(selected_expert_indices)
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

    /// Whether the chunk is one the kernels were measured on: at least
    /// `TILED_MINIMUM_AVERAGE_ROWS_PER_EXPERT` rows an expert on average.
    fn takes_tiled_routed_experts(&self, selected_expert_indices: &MlxArray) -> bool {
        should_take_tiled_routed_experts(
            selected_expert_indices.element_count(),
            self.config.expert_count() as usize,
        )
    }
}

/// Pure eligibility predicate for [`Qwen3_5Model::takes_tiled_routed_experts`].
#[must_use]
const fn should_take_tiled_routed_experts(assignment_count: usize, expert_count: usize) -> bool {
    expert_count > 0 && assignment_count >= TILED_MINIMUM_AVERAGE_ROWS_PER_EXPERT * expert_count
}

/// Pure quantization-packing eligibility predicate for [`tiled_expert_stack_of`]:
/// accepts group-64 stacks at any width in [`TILED_WEIGHT_BITS`] and group-32
/// stacks at 4 bits (`Flash-Next` / `oQ4g32` routed experts).
#[must_use]
fn is_tiled_expert_stack_quantization_eligible(group_size: i32, bits: i32) -> bool {
    (group_size == 64 && TILED_WEIGHT_BITS.contains(&bits)) || (group_size == 32 && bits == 4)
}

/// The kernels' view of an affine group-64 stack at a width in
/// [`TILED_WEIGHT_BITS`] or a 4-bit group-32 stack; `None` for any other
/// packing, which keeps MLX's route. Whether this GPU proved that width is the
/// kernels' own refusal.
fn tiled_expert_stack_of(affine_weights: &Qwen3_5AffineWeights) -> Option<ExpertStack<'_>> {
    let view = affine_weights.as_quantized()?;
    is_tiled_expert_stack_quantization_eligible(view.group_size, view.bits).then_some(ExpertStack {
        packed_weight: view.packed_weight,
        scales: view.scales,
        biases: view.biases,
    })
}

fn tiled_kernel_error(projection_error: SortedExpertProjectionError) -> TextExecutionError {
    TextExecutionError::Runtime(runtime_integration::MlxRuntimeError::RuntimeOperation {
        operation: "multiply the routed experts through the tiled sorted-expert kernels",
        description: projection_error.to_string(),
    })
}

#[cfg(test)]
mod tiled_routed_experts_tests {
    use super::{
        TILED_WEIGHT_BITS, is_tiled_expert_stack_quantization_eligible,
        should_take_tiled_routed_experts,
    };

    #[test]
    fn should_enable_tiled_routed_experts_at_four_or_more_rows_per_expert() {
        // Positive & boundary (256 experts, top-8): 128 tokens = 1,024 assignments = 4 rows/expert.
        assert!(should_take_tiled_routed_experts(128 * 8, 256));
        assert!(should_take_tiled_routed_experts(512 * 8, 256));
        // Negative: 64 tokens = 2 rows/expert, 127 tokens < 4 rows/expert, or 0 experts.
        assert!(!should_take_tiled_routed_experts(64 * 8, 256));
        assert!(!should_take_tiled_routed_experts(128 * 8 - 1, 256));
        assert!(!should_take_tiled_routed_experts(2048 * 8, 0));
    }

    #[test]
    fn should_enable_tiled_routed_experts_for_flash_next_512_experts_top_10_and_group_32_four_bit()
    {
        // Positive (Flash-Next: 512 experts, top-10):
        // 256 tokens = 2,560 assignments = 5 >= 4 rows/expert;
        // 4,096 tokens = 40,960 assignments = 80 rows/expert.
        assert!(should_take_tiled_routed_experts(256 * 10, 512));
        assert!(should_take_tiled_routed_experts(4_096 * 10, 512));
        // Boundary: 2,048 assignments = exact 4 * 512 threshold (205 tokens * 10 = 2,050 >= 2,048).
        assert!(should_take_tiled_routed_experts(2_048, 512));
        assert!(should_take_tiled_routed_experts(205 * 10, 512));
        // Negative: 204 tokens * 10 = 2,040 < 2,048, and 128 tokens * 10 = 1,280 (2.5 rows/expert).
        assert!(!should_take_tiled_routed_experts(2_047, 512));
        assert!(!should_take_tiled_routed_experts(204 * 10, 512));
        assert!(!should_take_tiled_routed_experts(128 * 10, 512));

        // Positive quantization packing: group-32 4-bit and all group-64 TILED_WEIGHT_BITS.
        assert!(is_tiled_expert_stack_quantization_eligible(32, 4));
        for supported_bits in TILED_WEIGHT_BITS {
            assert!(is_tiled_expert_stack_quantization_eligible(
                64,
                supported_bits
            ));
        }

        // Negative & boundary quantization packing: reject group-32 8-bit (and 2/5/6-bit)
        // as well as unsupported group sizes or bit widths.
        assert!(!is_tiled_expert_stack_quantization_eligible(32, 8));
        assert!(!is_tiled_expert_stack_quantization_eligible(32, 6));
        assert!(!is_tiled_expert_stack_quantization_eligible(32, 5));
        assert!(!is_tiled_expert_stack_quantization_eligible(32, 2));
        assert!(!is_tiled_expert_stack_quantization_eligible(128, 4));
        assert!(!is_tiled_expert_stack_quantization_eligible(64, 3));
    }
}
