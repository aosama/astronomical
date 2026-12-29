use engine_core::{
    AstroDecoderStateCacheLayerLayout, AstroDecoderStateCacheLayout,
    AstroDecoderStateCacheTensorDtype, AstroDecoderStateCacheTensorLayout,
    AstroSsdPromptCacheModelContract,
};
use ipc_protocol::worker_chunking_test_support::worker_chunking_with_prompt_chunks;

use super::{
    PromptCacheContractInputs, PromptChunkSizes, chunk_aligned_block_token_count,
    resolve_chunk_aligned_contract,
};

const ONE_GIGABYTE_BYTES: u64 = 1_073_741_824;

const ORNITH_PROMPT_CHUNK_SIZES: PromptChunkSizes = PromptChunkSizes {
    resident_token_count: 2_048,
    ssd_streaming_token_count: 4_096,
};

const M5_MOE_AUTOMATIC_PROMPT_CHUNK_SIZES: PromptChunkSizes = PromptChunkSizes {
    resident_token_count: 4_096,
    ssd_streaming_token_count: 4_096,
};

fn attention_tensor_layout(role_name: &str) -> AstroDecoderStateCacheTensorLayout {
    AstroDecoderStateCacheTensorLayout::sequence(
        role_name,
        AstroDecoderStateCacheTensorDtype::Float16,
        vec![1, 1, 0, 1],
        2,
    )
}

fn attention_contract_inputs(
    capacity_growth_tokens: usize,
    maximum_context_token_count: usize,
) -> PromptCacheContractInputs {
    PromptCacheContractInputs {
        model_id: "test-model".to_owned(),
        model_revision: "test-revision".to_owned(),
        astro_decoder_state_cache_layout: AstroDecoderStateCacheLayout::new(vec![
            AstroDecoderStateCacheLayerLayout::append_only_attention(
                attention_tensor_layout("attention.keys"),
                attention_tensor_layout("attention.values"),
                capacity_growth_tokens,
            ),
        ])
        .expect("the single-layer test layout validates"),
        maximum_context_token_count,
        active_memory_limit_bytes: ONE_GIGABYTE_BYTES,
        global_quota_bytes: 64 * ONE_GIGABYTE_BYTES,
        common_prefix_stride_blocks: 4,
    }
}

#[test]
fn should_resolve_chunk_aligned_or_configured_contracts_and_reject_invalid_configured_blocks() {
    for (growth_tokens, configured_block, chunk_sizes, expected_block_tokens) in [
        (256, None, ORNITH_PROMPT_CHUNK_SIZES, 4_096),
        (256, None, M5_MOE_AUTOMATIC_PROMPT_CHUNK_SIZES, 4_096),
        (256, Some(512), ORNITH_PROMPT_CHUNK_SIZES, 512),
        (3_000, None, ORNITH_PROMPT_CHUNK_SIZES, 3_000),
    ] {
        let model_contract = resolve_chunk_aligned_contract(
            AstroSsdPromptCacheModelContract::resolve,
            &attention_contract_inputs(growth_tokens, 262_144),
            configured_block,
            chunk_sizes,
        )
        .expect("the contract should resolve");
        assert_eq!(model_contract.block_token_count(), expected_block_tokens);
    }

    let invalid_configured = resolve_chunk_aligned_contract(
        AstroSsdPromptCacheModelContract::resolve,
        &attention_contract_inputs(256, 262_144),
        Some(300),
        ORNITH_PROMPT_CHUNK_SIZES,
    );
    assert!(invalid_configured.is_err());
}

#[test]
fn should_round_derived_blocks_to_chunk_multiples_within_context_and_guard_edge_inputs() {
    for (derived_block, resident_chunk, streaming_chunk, max_context, expected_aligned) in [
        (3_328, 2_048, 4_096, 262_144, Some(4_096)),
        (3_328, 4_096, 4_096, 262_144, Some(4_096)),
        (4_096, 4_096, 4_096, 262_144, None),
        (8_192, 4_096, 4_096, 262_144, None),
        (8_192, 2_048, 4_096, 262_144, None),
        (3_328, 2_048, 4_096, 4_096, Some(4_096)),
        (3_328, 2_048, 4_096, 4_000, None),
        (3_328, 2_048, 3_000, 262_144, Some(4_096)),
        (2_100, 2_048, 3_000, 262_144, Some(4_096)),
        (1_280, 2_048, 512, 262_144, Some(2_048)),
        (3_328, 0, 4_096, 262_144, None),
        (usize::MAX - 1, 2_048, 4_096, usize::MAX, None),
    ] {
        assert_eq!(
            chunk_aligned_block_token_count(
                derived_block,
                resident_chunk,
                streaming_chunk,
                max_context
            ),
            expected_aligned
        );
    }
}

#[test]
fn should_derive_prompt_chunk_sizes_from_settled_or_automatic_worker_chunking() {
    let settled = PromptChunkSizes::of(&worker_chunking_with_prompt_chunks(Some(2_048), 4_096));
    assert_eq!(settled.resident_token_count, 2_048);
    assert_eq!(settled.ssd_streaming_token_count, 4_096);

    let automatic = PromptChunkSizes::of(&worker_chunking_with_prompt_chunks(None, 4_096));
    assert_eq!(automatic.resident_token_count, 4_096);
    assert_eq!(automatic.ssd_streaming_token_count, 4_096);
}
