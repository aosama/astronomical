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

use super::block_geometry::{capture_payload_byte_counts, resolve_block_file_geometry};
use super::{
    BlockFileSizingInputs, BlockTokenCountSizingInputs, block_file_geometry_within_ssd_quota,
    configured_or_derived_block_token_count,
    direct_publication_workspace_bytes_for_block_token_count, exact_state_file_bytes,
    validated_capture_budgets, validated_resolve_inputs,
};
use crate::astro_ssd_prompt_cache::model_contract_storage_geometry::maximum_block_manifest_file_bytes;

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

#[test]
fn should_accept_minimal_nonempty_resolve_inputs() {
    let validation =
        validated_resolve_inputs("model", "revision", &synthetic_hybrid_layout(8), 1, 1);

    assert!(matches!(validation, Ok(())));
}

#[test]
fn should_reject_an_empty_model_id() {
    let validation = validated_resolve_inputs("", "revision", &synthetic_hybrid_layout(8), 128, 4);

    assert!(matches!(
        validation,
        Err(AstroSsdPromptCacheModelContractError::EmptyModelId)
    ));
}

#[test]
fn should_reject_an_empty_model_revision() {
    let validation = validated_resolve_inputs("model", "", &synthetic_hybrid_layout(8), 128, 4);

    assert!(matches!(
        validation,
        Err(AstroSsdPromptCacheModelContractError::EmptyModelRevision)
    ));
}

#[test]
fn should_reject_a_zero_maximum_context_token_count() {
    let validation =
        validated_resolve_inputs("model", "revision", &synthetic_hybrid_layout(8), 0, 4);

    assert!(matches!(
        validation,
        Err(AstroSsdPromptCacheModelContractError::ZeroMaximumContextTokenCount)
    ));
}

#[test]
fn should_reject_a_zero_common_prefix_checkpoint_stride() {
    let validation =
        validated_resolve_inputs("model", "revision", &synthetic_hybrid_layout(8), 128, 0);

    assert!(matches!(
        validation,
        Err(AstroSsdPromptCacheModelContractError::ZeroCommonPrefixCheckpointStrideBlocks)
    ));
}

#[test]
fn should_reject_a_layout_without_any_persistent_state() {
    let empty_layout =
        AstroDecoderStateCacheLayout::new(vec![]).expect("an empty layout should still construct");

    let validation = validated_resolve_inputs("model", "revision", &empty_layout, 128, 4);

    assert!(matches!(
        validation,
        Err(AstroSsdPromptCacheModelContractError::NoPersistentState)
    ));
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

#[test]
fn should_accept_an_aligned_configured_block_within_context() {
    let block_token_count = configured_or_derived_block_token_count(
        Some(16),
        &block_token_count_sizing_inputs_fixture(128, 4, 8, 32),
    )
    .expect("the aligned configured block should be accepted");

    assert_eq!(block_token_count, 16);
}

#[test]
fn should_reject_a_configured_block_that_breaks_persistence_alignment() {
    let block_token_count = configured_or_derived_block_token_count(
        Some(6),
        &block_token_count_sizing_inputs_fixture(128, 4, 8, 32),
    );

    assert!(matches!(
        block_token_count,
        Err(
            AstroSsdPromptCacheModelContractError::InvalidConfiguredBlockTokenCount {
                required_alignment_tokens: 4,
                maximum_context_tokens: 128,
            }
        )
    ));
}

#[test]
fn should_reject_a_zero_configured_block() {
    let block_token_count = configured_or_derived_block_token_count(
        Some(0),
        &block_token_count_sizing_inputs_fixture(128, 4, 8, 32),
    );

    assert!(matches!(
        block_token_count,
        Err(AstroSsdPromptCacheModelContractError::InvalidConfiguredBlockTokenCount { .. })
    ));
}

#[test]
fn should_reject_a_configured_block_above_the_context_limit() {
    let block_token_count = configured_or_derived_block_token_count(
        Some(256),
        &block_token_count_sizing_inputs_fixture(128, 4, 8, 32),
    );

    assert!(matches!(
        block_token_count,
        Err(
            AstroSsdPromptCacheModelContractError::InvalidConfiguredBlockTokenCount {
                maximum_context_tokens: 128,
                ..
            }
        )
    ));
}

#[test]
fn should_accept_a_configured_block_exactly_at_the_context_limit() {
    let block_token_count = configured_or_derived_block_token_count(
        Some(128),
        &block_token_count_sizing_inputs_fixture(128, 4, 8, 32),
    )
    .expect("the context-limit configured block should be accepted");

    assert_eq!(block_token_count, 128);
}

#[test]
fn should_derive_the_block_from_boundary_payload_geometry_when_not_configured() {
    let block_token_count = configured_or_derived_block_token_count(
        None,
        &block_token_count_sizing_inputs_fixture(128, 4, 8, 32),
    )
    .expect("the derived block should resolve");

    // The boundary payload amortization target is ceil(32 / 8) = 4 tokens.
    assert_eq!(block_token_count, 4);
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
fn should_keep_a_user_block_whose_chain_fits_the_ssd_quota() {
    let astro_decoder_state_cache_layout = synthetic_hybrid_layout(8);

    let resolved_geometry = block_file_geometry_within_ssd_quota(
        16,
        &block_file_sizing_inputs_fixture(
            &astro_decoder_state_cache_layout,
            FITTING_GLOBAL_SSD_QUOTA_BYTES,
            true,
        ),
    )
    .expect("a fitting user block should resolve");

    assert_eq!(resolved_geometry.block_token_count, 16);
    assert_eq!(
        resolved_geometry.sequence_state_file_bytes,
        exact_state_file_bytes(
            16,
            astro_decoder_state_cache_layout.kv_format().format_tag(),
            astro_decoder_state_cache_layout.sequence_tensor_layouts(),
        )
        .expect("the fixture sequence file size should resolve")
    );
    assert_eq!(
        resolved_geometry.boundary_state_file_bytes,
        exact_state_file_bytes(
            16,
            astro_decoder_state_cache_layout.kv_format().format_tag(),
            astro_decoder_state_cache_layout.boundary_tensor_layouts(),
        )
        .expect("the fixture boundary file size should resolve")
    );
    assert!(
        resolved_geometry.maximum_committed_block_bytes
            > resolved_geometry
                .sequence_state_file_bytes
                .saturating_add(resolved_geometry.boundary_state_file_bytes)
    );
}

#[test]
fn should_reject_a_user_block_whose_chain_exceeds_the_ssd_quota() {
    let astro_decoder_state_cache_layout = synthetic_hybrid_layout(8);

    let resolved_geometry = block_file_geometry_within_ssd_quota(
        16,
        &block_file_sizing_inputs_fixture(&astro_decoder_state_cache_layout, 1, true),
    );

    assert!(matches!(
        resolved_geometry,
        Err(
            AstroSsdPromptCacheModelContractError::ConfiguredBlockChainExceedsSsdQuota {
                configured_block_tokens: 16,
                ..
            }
        )
    ));
}

#[test]
fn should_grow_an_automatic_block_until_its_chain_fits_the_ssd_quota() {
    let astro_decoder_state_cache_layout = synthetic_hybrid_layout(8);
    let fitting_geometry = block_file_geometry_within_ssd_quota(
        4,
        &block_file_sizing_inputs_fixture(
            &astro_decoder_state_cache_layout,
            FITTING_GLOBAL_SSD_QUOTA_BYTES,
            false,
        ),
    )
    .expect("the unbounded quota should resolve the initial block");
    // A chain of 32 blocks of the initial four-token block just misses this
    // quota, while the grown eight-token block (16 blocks) still fits.
    let tight_global_ssd_quota_bytes = fitting_geometry.maximum_committed_block_bytes * 32 - 1;

    let grown_geometry = block_file_geometry_within_ssd_quota(
        4,
        &block_file_sizing_inputs_fixture(
            &astro_decoder_state_cache_layout,
            tight_global_ssd_quota_bytes,
            false,
        ),
    )
    .expect("the grown block chain should fit the tight quota");

    assert_eq!(grown_geometry.block_token_count, 8);
    assert_eq!(
        grown_geometry.sequence_state_file_bytes,
        exact_state_file_bytes(
            8,
            astro_decoder_state_cache_layout.kv_format().format_tag(),
            astro_decoder_state_cache_layout.sequence_tensor_layouts(),
        )
        .expect("the grown sequence file size should resolve")
    );
}

#[test]
fn should_fail_when_a_saturated_block_chain_still_exceeds_the_ssd_quota() {
    let astro_decoder_state_cache_layout = synthetic_hybrid_layout(8);

    let resolved_geometry = block_file_geometry_within_ssd_quota(
        FIXTURE_MAXIMUM_CONTEXT_TOKEN_COUNT,
        &block_file_sizing_inputs_fixture(&astro_decoder_state_cache_layout, 1, false),
    );

    // The block token count is pinned at the context limit, so automatic
    // growth saturates and the failure names the one-block files instead.
    assert!(matches!(
        resolved_geometry,
        Err(AstroSsdPromptCacheModelContractError::BlockFilesExceedSsdQuota { .. })
    ));
}

#[test]
fn should_take_the_largest_individual_tensor_as_publication_workspace() {
    // Each sequence tensor holds 4 bytes per token (2 elements, Float16), so
    // 16 tokens publish 64-byte tensors and beat the 32-byte boundary tensor.
    let workspace_bytes =
        direct_publication_workspace_bytes_for_block_token_count(&synthetic_hybrid_layout(8), 16)
            .expect("the hybrid workspace should derive");

    assert_eq!(workspace_bytes, 64);
}

#[test]
fn should_take_a_boundary_tensor_when_it_exceeds_every_sequence_tensor() {
    let workspace_bytes =
        direct_publication_workspace_bytes_for_block_token_count(&synthetic_hybrid_layout(64), 16)
            .expect("the boundary-dominated workspace should derive");

    assert_eq!(workspace_bytes, 256);
}

#[test]
fn should_fall_back_to_boundary_payloads_when_no_sequence_state_is_published() {
    let workspace_bytes = direct_publication_workspace_bytes_for_block_token_count(
        &synthetic_boundary_only_layout(8),
        16,
    )
    .expect("the sequence-free workspace should derive");

    assert_eq!(workspace_bytes, 32);
}

#[test]
fn should_derive_zero_sequence_workspace_for_a_zero_block_token_count() {
    let workspace_bytes =
        direct_publication_workspace_bytes_for_block_token_count(&synthetic_hybrid_layout(8), 0)
            .expect("the zero-length workspace should derive");

    assert_eq!(workspace_bytes, 32);
}

#[test]
fn should_accept_captured_state_within_both_budgets() {
    let validation = validated_capture_budgets(100, 200, 50, 100);

    assert!(matches!(validation, Ok(())));
}

#[test]
fn should_reject_capture_when_publication_workspace_exceeds_the_mlx_memory_ceiling() {
    let validation = validated_capture_budgets(201, 200, 50, 100);

    assert!(matches!(
        validation,
        Err(
            AstroSsdPromptCacheModelContractError::CaptureExceedsMlxMemoryCeiling {
                capture_memory_bytes: 201,
                effective_mlx_memory_ceiling_bytes: 200,
            }
        )
    ));
}

#[test]
fn should_reject_capture_when_one_committed_block_exceeds_the_ssd_quota() {
    let validation = validated_capture_budgets(100, 200, 101, 100);

    assert!(matches!(
        validation,
        Err(
            AstroSsdPromptCacheModelContractError::BlockFilesExceedSsdQuota {
                block_file_bytes: 101,
                global_ssd_quota_bytes: 100,
            }
        )
    ));
}

#[test]
fn should_accept_captured_state_exactly_at_both_budget_limits() {
    let validation = validated_capture_budgets(200, 200, 100, 100);

    assert!(matches!(validation, Ok(())));
}

#[test]
fn should_add_the_boundary_snapshot_to_the_sequence_payload_of_a_whole_block() {
    let payload_byte_counts =
        capture_payload_byte_counts(8, 16, 32).expect("a small block should fit the platform word");

    assert_eq!(
        payload_byte_counts.sequence_state_payload_bytes_per_block,
        128
    );
    assert_eq!(payload_byte_counts.capture_payload_bytes, 160);
}

#[test]
fn should_count_only_the_boundary_snapshot_for_a_block_without_tokens() {
    let payload_byte_counts =
        capture_payload_byte_counts(8, 0, 32).expect("an empty block should not overflow");

    assert_eq!(
        payload_byte_counts.sequence_state_payload_bytes_per_block,
        0
    );
    assert_eq!(payload_byte_counts.capture_payload_bytes, 32);
}

#[test]
fn should_name_which_payload_total_overflowed_the_platform_word() {
    let sequence_overflow = capture_payload_byte_counts(usize::MAX, 2, 0);
    let capture_overflow = capture_payload_byte_counts(usize::MAX, 1, 1);

    assert!(matches!(
        sequence_overflow,
        Err(AstroSsdPromptCacheModelContractError::SequenceStateBlockPayloadByteCountOverflow)
    ));
    assert!(matches!(
        capture_overflow,
        Err(AstroSsdPromptCacheModelContractError::CapturePayloadByteCountOverflow)
    ));
}

#[test]
fn should_resolve_a_configured_block_with_the_manifest_ceiling_for_its_context() {
    let astro_decoder_state_cache_layout = synthetic_hybrid_layout(8);

    let (resolved_geometry, manifest_file_bytes) = resolve_block_file_geometry(
        Some(16),
        &astro_decoder_state_cache_layout,
        &block_token_count_sizing_inputs_fixture(128, 4, 8, 32),
    )
    .expect("an aligned configured block that fits the quota should resolve");

    assert_eq!(resolved_geometry.block_token_count, 16);
    assert_eq!(
        manifest_file_bytes,
        maximum_block_manifest_file_bytes(128).expect("the manifest ceiling should resolve")
    );
}

#[test]
fn should_derive_the_block_when_none_is_configured() {
    let astro_decoder_state_cache_layout = synthetic_hybrid_layout(8);

    let (resolved_geometry, _manifest_file_bytes) = resolve_block_file_geometry(
        None,
        &astro_decoder_state_cache_layout,
        &block_token_count_sizing_inputs_fixture(128, 4, 8, 32),
    )
    .expect("the derived block should resolve");

    // The boundary payload amortization target is ceil(32 / 8) = 4 tokens.
    assert_eq!(resolved_geometry.block_token_count, 4);
}

#[test]
fn should_refuse_a_configured_block_that_is_misaligned_or_whose_chain_misses_the_quota() {
    let astro_decoder_state_cache_layout = synthetic_hybrid_layout(8);
    let misaligned = resolve_block_file_geometry(
        Some(6),
        &astro_decoder_state_cache_layout,
        &block_token_count_sizing_inputs_fixture(128, 4, 8, 32),
    );
    let one_byte_quota = BlockTokenCountSizingInputs {
        global_ssd_quota_bytes: 1,
        ..block_token_count_sizing_inputs_fixture(128, 4, 8, 32)
    };
    let over_quota =
        resolve_block_file_geometry(Some(16), &astro_decoder_state_cache_layout, &one_byte_quota);

    assert!(matches!(
        misaligned,
        Err(AstroSsdPromptCacheModelContractError::InvalidConfiguredBlockTokenCount { .. })
    ));
    assert!(matches!(
        over_quota,
        Err(
            AstroSsdPromptCacheModelContractError::ConfiguredBlockChainExceedsSsdQuota {
                configured_block_tokens: 16,
                ..
            }
        )
    ));
}
