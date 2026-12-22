//! Qwen's binding of a prompt's pictures into the identity of the
//! `astro_ssd_prompt_cache` blocks that read them. The planning is the text
//! shell's; Qwen names its own domain, which every block it has saved was
//! keyed under, so those blocks keep their names.

use text_generation::astro_ssd_prompt_cache_visual_identity::{
    VisualBlockCausalInputPlan, VisualBlockCausalInputPlanError, plan_visual_block_causal_inputs,
};

#[cfg(test)]
mod tests;

const QWEN_VISUAL_BLOCK_CAUSAL_INPUT_DOMAIN: &[u8] = b"astronomical-qwen3-5-visual-block-v1";

/// Canonical causal input for every prompt block, including the trailing partial block.
pub type Qwen3_5VisualAstroSsdPromptCacheIdentityPlan = VisualBlockCausalInputPlan;

/// Visual prompt geometry cannot produce safe per-block astro SSD prompt cache identity.
pub type Qwen3_5VisualAstroSsdPromptCacheIdentityPlanError = VisualBlockCausalInputPlanError;

/// Binds each image digest and row range to the block positions that consume it.
pub fn plan_qwen3_5_visual_astro_ssd_prompt_cache_block_inputs(
    prompt_token_ids: &[u32],
    block_token_count: usize,
    ordered_image_sha256_digests: &[[u8; 32]],
    ordered_image_visual_embedding_row_counts: &[usize],
    image_pad_token_id: u32,
) -> Result<
    Qwen3_5VisualAstroSsdPromptCacheIdentityPlan,
    Qwen3_5VisualAstroSsdPromptCacheIdentityPlanError,
> {
    plan_visual_block_causal_inputs(
        QWEN_VISUAL_BLOCK_CAUSAL_INPUT_DOMAIN,
        prompt_token_ids,
        block_token_count,
        ordered_image_sha256_digests,
        ordered_image_visual_embedding_row_counts,
        image_pad_token_id,
    )
}
