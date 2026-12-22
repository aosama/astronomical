//! The frozen Ornith 1.0 storage contract the prefix-lookup contracts run
//! against, built from the engine core's frozen geometry.

use crate::AstroSsdPromptCachePrefixLookup;
use crate::astro_ssd_prompt_cache::frozen_ornith_test_support::{
    FROZEN_ORNITH_1_0_MAXIMUM_POSITION_COUNT, ORNITH_1_0_35B_OPTIQ_4BIT_MODEL_ID,
    ORNITH_1_0_35B_OPTIQ_4BIT_REVISION, frozen_ornith_1_0_bfloat16_layout,
};
use crate::astro_ssd_prompt_cache::{
    AstroSsdPromptCacheBlockKey, AstroSsdPromptCacheModelContract,
    AstroSsdPromptCachePrefixLookupResult,
};

pub fn astro_ssd_prompt_cache_model_contract() -> AstroSsdPromptCacheModelContract {
    AstroSsdPromptCacheModelContract::resolve(
        ORNITH_1_0_35B_OPTIQ_4BIT_MODEL_ID.to_owned(),
        ORNITH_1_0_35B_OPTIQ_4BIT_REVISION.to_owned(),
        frozen_ornith_1_0_bfloat16_layout(256),
        FROZEN_ORNITH_1_0_MAXIMUM_POSITION_COUNT,
        20_000_000_000,
        50_000_000_000,
        None,
        4,
    )
    .expect("the frozen Ornith 1.0 geometry should resolve a storage contract")
}

pub fn astro_ssd_prompt_cache_model_contract_ref() -> &'static AstroSsdPromptCacheModelContract {
    static ASTRO_SSD_PROMPT_CACHE_MODEL_CONTRACT: std::sync::OnceLock<
        AstroSsdPromptCacheModelContract,
    > = std::sync::OnceLock::new();
    ASTRO_SSD_PROMPT_CACHE_MODEL_CONTRACT.get_or_init(astro_ssd_prompt_cache_model_contract)
}

pub fn astro_ssd_prompt_cache_block_token_count() -> usize {
    astro_ssd_prompt_cache_model_contract_ref().block_token_count()
}

pub fn prompt_tokens_with_complete_blocks_and_trailing_tokens(
    complete_block_count: usize,
    trailing_token_count: usize,
) -> Vec<u32> {
    let prompt_token_count =
        complete_block_count * astro_ssd_prompt_cache_block_token_count() + trailing_token_count;
    (0..prompt_token_count)
        .map(|token_index| token_index as u32)
        .collect()
}

pub fn astro_ssd_prompt_cache_block_keys_for_prompt(
    prompt_tokens: &[u32],
    requested_block_count: usize,
) -> Vec<AstroSsdPromptCacheBlockKey> {
    let mut block_keys = Vec::with_capacity(requested_block_count);
    let mut parent_astro_ssd_prompt_cache_block_key: Option<AstroSsdPromptCacheBlockKey> = None;
    for block_index in 0..requested_block_count {
        let block_start = block_index * astro_ssd_prompt_cache_block_token_count();
        let block_end = block_start + astro_ssd_prompt_cache_block_token_count();
        let astro_ssd_prompt_cache_block_key = match parent_astro_ssd_prompt_cache_block_key {
            Some(ref parent_astro_ssd_prompt_cache_block_key) => {
                parent_astro_ssd_prompt_cache_block_key
                    .for_child_block(&prompt_tokens[block_start..block_end])
                    .expect("the test should hash a child block")
            }
            None => AstroSsdPromptCacheBlockKey::for_root_block(
                astro_ssd_prompt_cache_model_contract_ref(),
                &prompt_tokens[block_start..block_end],
            )
            .expect("the test should hash the root block"),
        };
        parent_astro_ssd_prompt_cache_block_key = Some(astro_ssd_prompt_cache_block_key.clone());
        block_keys.push(astro_ssd_prompt_cache_block_key);
    }
    block_keys
}

pub fn stored_block_keys_contain(
    stored_block_keys: &[AstroSsdPromptCacheBlockKey],
    block_hash: &[u8; 32],
) -> bool {
    stored_block_keys
        .iter()
        .any(|block_key| block_key.block_hash() == *block_hash)
}

pub fn lookup_prompt_with_stored_blocks(
    prompt_tokens: &[u32],
    stored_block_keys: &[AstroSsdPromptCacheBlockKey],
    has_boundary_snapshot: impl Fn(&[u8; 32]) -> bool,
) -> AstroSsdPromptCachePrefixLookupResult {
    AstroSsdPromptCachePrefixLookup::for_prompt(
        astro_ssd_prompt_cache_model_contract_ref(),
        prompt_tokens,
        |block_hash| stored_block_keys_contain(stored_block_keys, block_hash),
        has_boundary_snapshot,
    )
}

pub fn lookup_prompt_with_partial_tail_recovery(
    prompt_tokens: &[u32],
    stored_block_keys: &[AstroSsdPromptCacheBlockKey],
    has_boundary_snapshot: impl Fn(&[u8; 32]) -> bool,
) -> AstroSsdPromptCachePrefixLookupResult {
    AstroSsdPromptCachePrefixLookup::for_prompt_with_partial_tail_block_recovery(
        astro_ssd_prompt_cache_model_contract_ref(),
        prompt_tokens,
        &[],
        |block_hash| stored_block_keys_contain(stored_block_keys, block_hash),
        has_boundary_snapshot,
    )
}
