//! Host wrapper for the branching draft-tree in-place sparse GQA SDPA kernel
//! (`astro_family_qwen4_hybrid_sparse_block_sdpa_tree`, issue #3778).

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel};
use model_primitives::metal_kernel_declaration::declare_metal_kernel;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::sparse_attention_kernels::{
    CommonSdpaGeometry, ensure_uint32, launch_split_k_sparse_sdpa_partials,
    split_k_if_within_decode_sram_budget, validated_sdpa_core_geometry,
};
use crate::metal_kernels::ASTRO_FAMILY_QWEN4_HYBRID_SPARSE_BLOCK_SDPA_TREE;

/// Maximum extra blocks completed inside `[past_tail, tree_rows]` supported by
/// the `[Q, 5]` suffix mask table (`1` always-visible mask + `4` extra-block masks).
pub const TREE_SPARSE_SDPA_MAX_EXTRA_BLOCKS: usize = 4;
pub const TREE_SPARSE_SDPA_MASK_STRIDE: usize = 1 + TREE_SPARSE_SDPA_MAX_EXTRA_BLOCKS;
pub const TREE_SPARSE_SDPA_MAX_SUFFIX_TOKENS: usize = 31;

/// Validated inputs for one branching-tree in-place sparse GQA SDPA launch.
pub struct TreeSparseBlockSdpaInputs<'a> {
    pub queries: &'a MlxArray,
    pub key_slab: &'a MlxArray,
    pub value_slab: &'a MlxArray,
    pub kept_blocks: &'a MlxArray,
    /// `[Q, 5]` uint32 bitmasks per query row: slot 0 = always-visible tail,
    /// slots `1..=4` = suffix tokens gated by `past_complete_blocks + (slot - 1)`.
    pub suffix_masks: &'a MlxArray,
    pub past_complete_blocks: i32,
    pub suffix_len: i32,
    pub compress_ratio: i32,
    pub attention_scale: f32,
}

#[derive(Debug)]
pub struct SparseAttentionTreeKernel {
    sparse_block_sdpa_tree: MlxMetalKernel,
}

impl SparseAttentionTreeKernel {
    pub fn declare() -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            sparse_block_sdpa_tree: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN4_HYBRID_SPARSE_BLOCK_SDPA_TREE,
                &[],
            )?,
        })
    }

    pub(super) fn launch_partials(
        &self,
        runtime: &MlxRuntime,
        inputs: &TreeSparseBlockSdpaInputs<'_>,
    ) -> Result<Option<([MlxArray; 3], CommonSdpaGeometry, i32)>, MlxRuntimeError> {
        let Some((common, split_k)) = validated_tree_sdpa_geometry(inputs) else {
            return Ok(None);
        };
        let kept_u32 = ensure_uint32(runtime, inputs.kept_blocks)?;
        let past_scalar = runtime.array_from_i32(&[inputs.past_complete_blocks], &[])?;
        let suffix_len_scalar = runtime.array_from_i32(&[inputs.suffix_len], &[])?;
        let scale_scalar = runtime.array_from_f32(&[inputs.attention_scale], &[])?;
        let partial_triplet = launch_split_k_sparse_sdpa_partials(
            runtime,
            &self.sparse_block_sdpa_tree,
            &[
                inputs.queries,
                inputs.key_slab,
                inputs.value_slab,
                &kept_u32,
                inputs.suffix_masks,
                &past_scalar,
                &suffix_len_scalar,
                &scale_scalar,
            ],
            &common,
            inputs.compress_ratio,
            split_k,
        )?;
        Ok(Some((partial_triplet, common, split_k)))
    }
}

/// Encodes per-row `suffix_column_gate_blocks [Q, suffix_len]` into `[Q, 5]`
/// `u32` bitmasks (`[always_visible, extra0, extra1, extra2, extra3]`) for
/// `astro_family_qwen4_hybrid_sparse_block_sdpa_tree`.
#[must_use]
pub fn encode_tree_suffix_visibility_masks(
    row_count: usize,
    suffix_len: usize,
    past_complete_blocks: i32,
    suffix_column_gate_blocks: &[i32],
) -> Option<Vec<u32>> {
    if row_count == 0
        || suffix_len > TREE_SPARSE_SDPA_MAX_SUFFIX_TOKENS
        || suffix_column_gate_blocks.len() != row_count * suffix_len
    {
        return None;
    }
    let mut masks = vec![0_u32; row_count * TREE_SPARSE_SDPA_MASK_STRIDE];
    for row_index in 0..row_count {
        let gate_row =
            &suffix_column_gate_blocks[row_index * suffix_len..(row_index + 1) * suffix_len];
        let mask_base = row_index * TREE_SPARSE_SDPA_MASK_STRIDE;
        for (column_index, &gate_block) in gate_row.iter().enumerate() {
            let bit = 1_u32 << column_index;
            if gate_block == -1 {
                masks[mask_base] |= bit;
            } else if gate_block >= past_complete_blocks {
                let extra_slot = (gate_block - past_complete_blocks) as usize;
                if extra_slot >= TREE_SPARSE_SDPA_MAX_EXTRA_BLOCKS {
                    return None;
                }
                masks[mask_base + 1 + extra_slot] |= bit;
            }
        }
    }
    Some(masks)
}

fn validated_tree_sdpa_geometry(
    inputs: &TreeSparseBlockSdpaInputs<'_>,
) -> Option<(CommonSdpaGeometry, i32)> {
    let arrays = (
        inputs.queries,
        inputs.key_slab,
        inputs.value_slab,
        inputs.kept_blocks,
    );
    let common = validated_sdpa_core_geometry(arrays, inputs.compress_ratio)?;
    let mask_valid = inputs.suffix_masks.dtype() == MlxDtype::UInt32
        && inputs.suffix_masks.shape() == [common.query_count, TREE_SPARSE_SDPA_MASK_STRIDE as i32];
    if !mask_valid
        || inputs.past_complete_blocks < 0
        || inputs.suffix_len < 0
        || (inputs.suffix_len as usize) > TREE_SPARSE_SDPA_MAX_SUFFIX_TOKENS
    {
        return None;
    }
    let split_k = split_k_if_within_decode_sram_budget(&common, inputs.compress_ratio)?;
    Some((common, split_k))
}

#[cfg(test)]
mod tests {
    use super::{TREE_SPARSE_SDPA_MASK_STRIDE, encode_tree_suffix_visibility_masks};

    #[test]
    fn should_encode_always_visible_and_extra_block_suffix_bitmasks_for_branching_tree() {
        // 2 rows, past_complete_blocks = 512, past_tail_len = 2, suffix_len = 4:
        // Row 0: [512, 512, 512, 512] -> extra block 0 gates cols 0..4
        // Row 1: [-1, -1, -2, -1] -> cols 0,1,3 always visible; col 2 non-ancestor
        let gates = vec![512, 512, 512, 512, -1, -1, -2, -1];
        let masks = encode_tree_suffix_visibility_masks(2, 4, 512, &gates).expect("valid masks");
        assert_eq!(masks.len(), 2 * TREE_SPARSE_SDPA_MASK_STRIDE);
        assert_eq!(masks[0], 0);
        assert_eq!(masks[1], 0b1111);
        assert_eq!(masks[TREE_SPARSE_SDPA_MASK_STRIDE], 0b1011);
        assert_eq!(masks[TREE_SPARSE_SDPA_MASK_STRIDE + 1], 0);
    }

    #[test]
    fn should_reject_out_of_range_suffix_len_or_extra_block_slots() {
        assert!(encode_tree_suffix_visibility_masks(1, 32, 10, &[-1; 32]).is_none());
        assert!(encode_tree_suffix_visibility_masks(1, 2, 10, &[14, -1]).is_none());
        assert!(encode_tree_suffix_visibility_masks(0, 2, 10, &[]).is_none());
    }
}
