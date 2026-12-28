//! Which of Astronomical's own Metal kernels a loaded model holds, for the
//! status report. A kernel is held only when its capability probe passed on
//! this GPU and the model's shape and weights take it, so this is the answer
//! to "which kernels serve this model", where a probe verdict alone is not.

use crate::model::streaming_model::Qwen3_5TextModel;

impl Qwen3_5TextModel {
    /// The held kernels by stable use id, sorted: the probe family id where
    /// the kernel has a probe, otherwise the kernel's own name.
    #[must_use]
    pub fn custom_metal_kernels_in_use(&self) -> Vec<String> {
        let mut kernels_in_use = Vec::new();
        self.append_base_metal_kernels(&mut kernels_in_use);
        self.append_optional_accelerator_kernels(&mut kernels_in_use);
        kernels_in_use.sort();
        kernels_in_use
    }

    fn append_base_metal_kernels(&self, kernels_in_use: &mut Vec<String>) {
        let held_kernels = [
            (
                "gated_delta_sequence",
                self.base.gated_delta_kernel.is_some(),
            ),
            (
                "gated_delta_boundary_checkpoint",
                self.base.gated_delta_checkpoint_kernel.is_some(),
            ),
            (
                "gdn_decode_prework",
                self.base.gdn_decode_prework_kernel.is_some(),
            ),
            (
                "gdn_tree_prework",
                self.base.gdn_tree_prework_kernel.is_some(),
            ),
            (
                "sorted_expert_weighted_sum",
                self.base.sorted_expert_weighted_sum_kernel.is_some(),
            ),
            (
                "fused_jangtq2_gathered_projection",
                self.fused_jangtq2_gathered_projection_kernel.is_some(),
            ),
        ];
        push_held_kernels(kernels_in_use, &held_kernels);
    }

    fn append_optional_accelerator_kernels(&self, kernels_in_use: &mut Vec<String>) {
        self.append_expert_and_projection_accelerator_kernels(kernels_in_use);
        self.append_recurrence_and_flash_next_accelerator_kernels(kernels_in_use);
    }

    fn append_expert_and_projection_accelerator_kernels(&self, kernels_in_use: &mut Vec<String>) {
        let accelerators = &self.base.optional_accelerators;
        let tiled = accelerators.sorted_expert_tiled_kernels.as_ref();
        let held_kernels = [
            (
                "sorted_expert_shared_combination",
                accelerators
                    .sorted_expert_shared_combination_kernel
                    .is_some(),
            ),
            (
                "prism_hadamard_signed_rotation",
                accelerators.signed_hadamard_rotation_kernel.is_some(),
            ),
            (
                "sorted_expert_matmul",
                accelerators.sorted_expert_matmul_kernels.is_some(),
            ),
            (
                "sorted_expert_tiled_matmul",
                holds_tiled_kernels_for(tiled, 4),
            ),
            (
                "sorted_expert_tiled_matmul_2bit",
                holds_tiled_kernels_for(tiled, 2),
            ),
            (
                "sorted_expert_tiled_matmul_5bit",
                holds_tiled_kernels_for(tiled, 5),
            ),
            (
                "sorted_expert_tiled_matmul_6bit",
                holds_tiled_kernels_for(tiled, 6),
            ),
            (
                "sorted_expert_tiled_matmul_8bit",
                holds_tiled_kernels_for(tiled, 8),
            ),
            (
                "row_batched_matmul",
                accelerators.register_ordered_matmul_kernels.is_some(),
            ),
            (
                "fused_moe_decode",
                accelerators.fused_moe_decode_kernels.is_some(),
            ),
        ];
        push_held_kernels(kernels_in_use, &held_kernels);
    }

    fn append_recurrence_and_flash_next_accelerator_kernels(
        &self,
        kernels_in_use: &mut Vec<String>,
    ) {
        let accelerators = &self.base.optional_accelerators;
        let sparse_kernels =
            crate::qwen4_exp::accelerators::FlashNextModelAcceleratorsExt::sparse_attention_kernels(
                &self.base,
            );
        let held_kernels = [
            (
                "gated_delta_chunkwise_nax",
                accelerators
                    .gated_delta_chunkwise_nax_kernels
                    .as_ref()
                    .is_some_and(|kernels| kernels.is_enabled()),
            ),
            (
                "gated_delta_tree",
                accelerators.gated_delta_tree_kernel.is_some(),
            ),
            (
                "gated_delta_fold_deltas",
                accelerators.gated_delta_fold_deltas_kernel.is_some(),
            ),
            (
                "gated_delta_tree_fused_commit",
                accelerators.gated_delta_tree_fused_commit_kernel.is_some(),
            ),
            (
                "drafter_ring_gqa",
                accelerators.draft_runtime.as_ref().is_some_and(|runtime| {
                    runtime.drafter_weights.drafter_ring_gqa_kernels.is_some()
                }),
            ),
            (
                "row_exact_tree_attention",
                accelerators.row_exact_tree_attention_kernels.is_some(),
            ),
            (
                "lane_mixing",
                crate::qwen4_exp::accelerators::FlashNextModelAcceleratorsExt::lane_mixing_kernels(
                    &self.base,
                )
                .is_some(),
            ),
            (
                "hc_decode",
                crate::qwen4_exp::accelerators::FlashNextModelAcceleratorsExt::hc_decode_kernels(
                    &self.base,
                )
                .is_some(),
            ),
            ("sparse_attention_decode", sparse_kernels.is_some()),
            (
                "qsa_branch_and_bound",
                sparse_kernels.is_some_and(|kernels| kernels.branch_and_bound.is_enabled()),
            ),
            (
                "qsa_prefill_branch_and_bound",
                sparse_kernels.is_some_and(|kernels| kernels.prefill_branch_and_bound.is_enabled()),
            ),
        ];
        push_held_kernels(kernels_in_use, &held_kernels);
    }
}

fn push_held_kernels(kernels_in_use: &mut Vec<String>, held_kernels: &[(&str, bool)]) {
    for (kernel_use_id, is_held) in held_kernels {
        if *is_held {
            kernels_in_use.push((*kernel_use_id).to_owned());
        }
    }
}

/// Whether the tiled sorted-expert kernels are held for `weight_bits`
/// stacks: each width is kept only when its own probe passed.
fn holds_tiled_kernels_for(
    tiled_kernels: Option<&crate::sorted_expert_matmul::TiledExpertKernels>,
    weight_bits: i32,
) -> bool {
    match tiled_kernels {
        Some(tiled_kernels) => tiled_kernels.weight_bits().contains(&weight_bits),
        None => false,
    }
}
