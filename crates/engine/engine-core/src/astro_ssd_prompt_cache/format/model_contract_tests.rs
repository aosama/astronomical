//! Beside-source unit tests for the pure units extracted out of
//! `AstroSsdPromptCacheModelContract::resolve` (`model_contract.rs`):
//! input validation, block token count selection, SSD-quota block file
//! sizing, block payload byte counts, and direct publication workspace
//! derivation.

use crate::astro_decoder_state_cache::{
    AstroDecoderStateCacheLayerLayout, AstroDecoderStateCacheLayout,
    AstroDecoderStateCacheTensorDtype, AstroDecoderStateCacheTensorLayout,
};
use crate::astro_ssd_prompt_cache::model_contract_error::AstroSsdPromptCacheModelContractError;
use crate::astro_ssd_prompt_cache::model_contract_storage_geometry::maximum_block_manifest_file_bytes;

use super::block_geometry::{capture_payload_byte_counts, resolve_block_file_geometry};
use super::{
    BlockFileSizingInputs, BlockTokenCountSizingInputs, block_file_geometry_within_ssd_quota,
    configured_or_derived_block_token_count,
    direct_publication_workspace_bytes_for_block_token_count, exact_state_file_bytes,
    validated_capture_budgets, validated_resolve_inputs,
};

const FIXTURE_MAXIMUM_CONTEXT_TOKEN_COUNT: usize = 128;
const FIXTURE_PERSISTENCE_ALIGNMENT_TOKEN_COUNT: usize = 4;
const FITTING_GLOBAL_SSD_QUOTA_BYTES: u64 = 1_000_000_000;

fn synthetic_hybrid_layout(boundary_element_count: usize) -> AstroDecoderStateCacheLayout {
    // One composite layer: sequence payload costs 8 bytes per token and the
    // boundary snapshot costs 4 bytes per element, so fixture byte budgets
    // stay small and predictable.
    AstroDecoderStateCacheLayout::new(vec![AstroDecoderStateCacheLayerLayout::composite(vec![
        AstroDecoderStateCacheLayerLayout::append_only_attention(
            AstroDecoderStateCacheTensorLayout::sequence(
                "attention.keys",
                AstroDecoderStateCacheTensorDtype::Float16,
                vec![1, 0, 2],
                1,
            ),
            AstroDecoderStateCacheTensorLayout::sequence(
                "attention.values",
                AstroDecoderStateCacheTensorDtype::Float16,
                vec![1, 0, 2],
                1,
            ),
            FIXTURE_PERSISTENCE_ALIGNMENT_TOKEN_COUNT,
        ),
        AstroDecoderStateCacheLayerLayout::recurrent_tensor(
            AstroDecoderStateCacheTensorLayout::fixed(
                "recurrent.state",
                AstroDecoderStateCacheTensorDtype::Float32,
                vec![boundary_element_count],
            ),
        ),
    ])])
    .expect("the synthetic hybrid layout should be valid")
}

fn synthetic_boundary_only_layout(boundary_element_count: usize) -> AstroDecoderStateCacheLayout {
    AstroDecoderStateCacheLayout::new(vec![AstroDecoderStateCacheLayerLayout::recurrent_tensor(
        AstroDecoderStateCacheTensorLayout::fixed(
            "recurrent.state",
            AstroDecoderStateCacheTensorDtype::Float32,
            vec![boundary_element_count],
        ),
    )])
    .expect("the synthetic boundary-only layout should be valid")
}

fn block_token_count_sizing_inputs_fixture(
    maximum_context_token_count: usize,
    persistence_alignment_token_count: usize,
    sequence_state_payload_bytes_per_token: usize,
    boundary_state_payload_bytes: usize,
) -> BlockTokenCountSizingInputs {
    BlockTokenCountSizingInputs {
        maximum_context_token_count,
        persistence_alignment_token_count,
        sequence_state_payload_bytes_per_token,
        boundary_state_payload_bytes,
        global_ssd_quota_bytes: FITTING_GLOBAL_SSD_QUOTA_BYTES,
    }
}

fn block_file_sizing_inputs_fixture(
    astro_decoder_state_cache_layout: &AstroDecoderStateCacheLayout,
    global_ssd_quota_bytes: u64,
    block_token_count_is_user_configured: bool,
) -> BlockFileSizingInputs<'_> {
    BlockFileSizingInputs {
        astro_decoder_state_cache_layout,
        maximum_context_token_count: FIXTURE_MAXIMUM_CONTEXT_TOKEN_COUNT,
        persistence_alignment_token_count: FIXTURE_PERSISTENCE_ALIGNMENT_TOKEN_COUNT,
        global_ssd_quota_bytes,
        block_token_count_is_user_configured,
        maximum_block_manifest_file_bytes: maximum_block_manifest_file_bytes(
            FIXTURE_MAXIMUM_CONTEXT_TOKEN_COUNT,
        )
        .expect("the fixture manifest size should resolve"),
    }
}

#[test]
fn should_validate_resolve_inputs_and_reject_empty_zero_or_stateless_contracts() {
    let hybrid_layout = synthetic_hybrid_layout(8);
    assert!(validated_resolve_inputs("model", "revision", &hybrid_layout, 1, 1).is_ok());

    assert!(matches!(
        validated_resolve_inputs("", "revision", &hybrid_layout, 128, 4),
        Err(AstroSsdPromptCacheModelContractError::EmptyModelId)
    ));
    assert!(matches!(
        validated_resolve_inputs("model", "", &hybrid_layout, 128, 4),
        Err(AstroSsdPromptCacheModelContractError::EmptyModelRevision)
    ));
    assert!(matches!(
        validated_resolve_inputs("model", "revision", &hybrid_layout, 0, 4),
        Err(AstroSsdPromptCacheModelContractError::ZeroMaximumContextTokenCount)
    ));
    assert!(matches!(
        validated_resolve_inputs("model", "revision", &hybrid_layout, 128, 0),
        Err(AstroSsdPromptCacheModelContractError::ZeroCommonPrefixCheckpointStrideBlocks)
    ));

    let empty_layout =
        AstroDecoderStateCacheLayout::new(vec![]).expect("an empty layout should still construct");
    assert!(matches!(
        validated_resolve_inputs("model", "revision", &empty_layout, 128, 4),
        Err(AstroSsdPromptCacheModelContractError::NoPersistentState)
    ));
}

#[test]
fn should_resolve_configured_and_derived_block_token_counts_and_reject_invalid_blocks() {
    let hybrid_layout = synthetic_hybrid_layout(8);
    let sizing_inputs = block_token_count_sizing_inputs_fixture(128, 4, 8, 32);

    assert_eq!(
        configured_or_derived_block_token_count(Some(16), &sizing_inputs).expect("aligned block"),
        16
    );
    assert_eq!(
        configured_or_derived_block_token_count(Some(128), &sizing_inputs).expect("context limit"),
        128
    );
    // The boundary payload amortization target is ceil(32 / 8) = 4 tokens.
    assert_eq!(
        configured_or_derived_block_token_count(None, &sizing_inputs).expect("derived block"),
        4
    );

    let (configured_geometry, manifest_file_bytes) =
        resolve_block_file_geometry(Some(16), &hybrid_layout, &sizing_inputs)
            .expect("configured geometry resolves");
    assert_eq!(configured_geometry.block_token_count, 16);
    assert_eq!(
        manifest_file_bytes,
        maximum_block_manifest_file_bytes(128).expect("manifest ceiling")
    );
    let (derived_geometry, _) =
        resolve_block_file_geometry(None, &hybrid_layout, &sizing_inputs).expect("derived");
    assert_eq!(derived_geometry.block_token_count, 4);

    for invalid_block_tokens in [0, 6, 256] {
        assert!(matches!(
            configured_or_derived_block_token_count(Some(invalid_block_tokens), &sizing_inputs),
            Err(
                AstroSsdPromptCacheModelContractError::InvalidConfiguredBlockTokenCount {
                    required_alignment_tokens: 4,
                    maximum_context_tokens: 128,
                }
            )
        ));
    }
}

#[test]
fn should_size_fitting_user_blocks_and_grow_automatic_blocks_within_ssd_quota() {
    let astro_decoder_state_cache_layout = synthetic_hybrid_layout(8);
    let format_tag = astro_decoder_state_cache_layout.kv_format().format_tag();

    let user_geometry = block_file_geometry_within_ssd_quota(
        16,
        &block_file_sizing_inputs_fixture(
            &astro_decoder_state_cache_layout,
            FITTING_GLOBAL_SSD_QUOTA_BYTES,
            true,
        ),
    )
    .expect("fitting user block resolves");
    assert_eq!(user_geometry.block_token_count, 16);
    assert_eq!(
        user_geometry.sequence_state_file_bytes,
        exact_state_file_bytes(
            16,
            format_tag,
            astro_decoder_state_cache_layout.sequence_tensor_layouts(),
        )
        .expect("sequence file size")
    );
    assert_eq!(
        user_geometry.boundary_state_file_bytes,
        exact_state_file_bytes(
            16,
            format_tag,
            astro_decoder_state_cache_layout.boundary_tensor_layouts(),
        )
        .expect("boundary file size")
    );
    assert!(
        user_geometry.maximum_committed_block_bytes
            > user_geometry
                .sequence_state_file_bytes
                .saturating_add(user_geometry.boundary_state_file_bytes)
    );

    let initial_auto_geometry = block_file_geometry_within_ssd_quota(
        4,
        &block_file_sizing_inputs_fixture(
            &astro_decoder_state_cache_layout,
            FITTING_GLOBAL_SSD_QUOTA_BYTES,
            false,
        ),
    )
    .expect("initial automatic block resolves");
    // 32 four-token blocks miss this quota by one byte, forcing growth to 8-token blocks.
    let tight_quota_bytes = initial_auto_geometry.maximum_committed_block_bytes * 32 - 1;
    let grown_geometry = block_file_geometry_within_ssd_quota(
        4,
        &block_file_sizing_inputs_fixture(
            &astro_decoder_state_cache_layout,
            tight_quota_bytes,
            false,
        ),
    )
    .expect("grown block chain fits tight quota");
    assert_eq!(grown_geometry.block_token_count, 8);
}

#[test]
fn should_reject_user_or_saturated_automatic_block_chains_exceeding_ssd_quota() {
    let astro_decoder_state_cache_layout = synthetic_hybrid_layout(8);
    let one_byte_quota_sizing = BlockTokenCountSizingInputs {
        global_ssd_quota_bytes: 1,
        ..block_token_count_sizing_inputs_fixture(128, 4, 8, 32)
    };
    assert!(matches!(
        resolve_block_file_geometry(
            Some(16),
            &astro_decoder_state_cache_layout,
            &one_byte_quota_sizing,
        ),
        Err(
            AstroSsdPromptCacheModelContractError::ConfiguredBlockChainExceedsSsdQuota {
                configured_block_tokens: 16,
                ..
            }
        )
    ));
    assert!(matches!(
        block_file_geometry_within_ssd_quota(
            FIXTURE_MAXIMUM_CONTEXT_TOKEN_COUNT,
            &block_file_sizing_inputs_fixture(&astro_decoder_state_cache_layout, 1, false),
        ),
        Err(AstroSsdPromptCacheModelContractError::BlockFilesExceedSsdQuota { .. })
    ));
}

#[test]
fn should_derive_direct_publication_workspace_from_largest_sequence_or_boundary_tensor() {
    // Each sequence tensor holds 4 bytes per token (2 elements, Float16), so
    // 16 tokens publish 64-byte tensors and beat the 32-byte boundary tensor.
    assert_eq!(
        direct_publication_workspace_bytes_for_block_token_count(&synthetic_hybrid_layout(8), 16)
            .expect("sequence-dominated workspace"),
        64
    );
    assert_eq!(
        direct_publication_workspace_bytes_for_block_token_count(&synthetic_hybrid_layout(64), 16)
            .expect("boundary-dominated workspace"),
        256
    );
    assert_eq!(
        direct_publication_workspace_bytes_for_block_token_count(
            &synthetic_boundary_only_layout(8),
            16,
        )
        .expect("boundary-only workspace"),
        32
    );
    assert_eq!(
        direct_publication_workspace_bytes_for_block_token_count(&synthetic_hybrid_layout(8), 0)
            .expect("zero-token workspace"),
        32
    );
}

#[test]
fn should_validate_capture_budgets_and_compute_payload_byte_counts_with_overflow_checks() {
    assert!(validated_capture_budgets(100, 200, 50, 100).is_ok());
    assert!(validated_capture_budgets(200, 200, 100, 100).is_ok());
    assert!(matches!(
        validated_capture_budgets(201, 200, 50, 100),
        Err(
            AstroSsdPromptCacheModelContractError::CaptureExceedsMlxMemoryCeiling {
                capture_memory_bytes: 201,
                effective_mlx_memory_ceiling_bytes: 200,
            }
        )
    ));
    assert!(matches!(
        validated_capture_budgets(100, 200, 101, 100),
        Err(
            AstroSsdPromptCacheModelContractError::BlockFilesExceedSsdQuota {
                block_file_bytes: 101,
                global_ssd_quota_bytes: 100,
            }
        )
    ));

    let populated_counts = capture_payload_byte_counts(8, 16, 32).expect("small block fits");
    assert_eq!(populated_counts.sequence_state_payload_bytes_per_block, 128);
    assert_eq!(populated_counts.capture_payload_bytes, 160);

    let zero_token_counts = capture_payload_byte_counts(8, 0, 32).expect("empty block fits");
    assert_eq!(zero_token_counts.sequence_state_payload_bytes_per_block, 0);
    assert_eq!(zero_token_counts.capture_payload_bytes, 32);

    assert!(matches!(
        capture_payload_byte_counts(usize::MAX, 2, 0),
        Err(AstroSsdPromptCacheModelContractError::SequenceStateBlockPayloadByteCountOverflow)
    ));
    assert!(matches!(
        capture_payload_byte_counts(usize::MAX, 1, 1),
        Err(AstroSsdPromptCacheModelContractError::CapturePayloadByteCountOverflow)
    ));
}
