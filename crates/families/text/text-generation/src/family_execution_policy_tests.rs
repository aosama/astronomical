use ipc_protocol::PromptProcessingChunkReason;

use super::{FamilyExecutionPolicy, PromptChunkGpu, settle_policy_prompt_chunk};

const SAMPLE_WIDTHS: [usize; 3] = [1, 8, 16];

const fn sample_policy() -> FamilyExecutionPolicy {
    FamilyExecutionPolicy {
        in_memory_prompt_chunk_tokens: 2_048,
        streaming_prompt_chunk_tokens: 4_096,
        prefill_layer_submission_interval: 1,
        decode_layer_submission_interval: 3,
        use_gated_delta_chunkwise_nax_prefill: true,
        use_causal_prefill_sdpa_d256_nax: false,
        use_row_exact_tree_attention: true,
        use_register_ordered_projections_for_draft_tree: true,
        use_gpu_keyed_draft_verification_sampling: true,
        use_two_tier_draft_shortlist: true,
        draft_tree_node_budget_override: None,
        candidate_verify_widths: &SAMPLE_WIDTHS,
        enable_early_successor_submission: false,
    }
}

#[test]
fn should_select_policy_in_memory_chunk_when_unconfigured_and_model_is_resident() {
    let policy = FamilyExecutionPolicy {
        in_memory_prompt_chunk_tokens: 4_096,
        ..sample_policy()
    };
    let settled = settle_policy_prompt_chunk(None, policy, true, true, PromptChunkGpu::M5OrNewer);
    assert_eq!(settled.chunk_tokens, 4_096);
    assert_eq!(
        settled.report.reason,
        PromptProcessingChunkReason::ExpertModelOnM5OrNewer
    );

    let dense_settled = settle_policy_prompt_chunk(
        None,
        sample_policy(),
        true,
        false,
        PromptChunkGpu::M5OrNewer,
    );
    assert_eq!(dense_settled.chunk_tokens, 2_048);
    assert_eq!(
        dense_settled.report.reason,
        PromptProcessingChunkReason::ModelWithoutExperts
    );
}

#[test]
fn should_honor_explicit_configured_chunk_or_streaming_chunk_on_boundary_cases() {
    // Positive override when resident.
    let configured = settle_policy_prompt_chunk(
        Some(1_024),
        sample_policy(),
        true,
        false,
        PromptChunkGpu::OlderThanM5,
    );
    assert_eq!(configured.chunk_tokens, 1_024);
    assert_eq!(
        configured.report.reason,
        PromptProcessingChunkReason::Configured
    );

    // Streaming mode overrides in-memory setting with policy streaming chunk size.
    let streaming = settle_policy_prompt_chunk(
        Some(1_024),
        sample_policy(),
        false,
        true,
        PromptChunkGpu::M5OrNewer,
    );
    assert_eq!(streaming.chunk_tokens, 4_096);
    assert_eq!(
        streaming.report.reason,
        PromptProcessingChunkReason::SsdStreaming
    );
}

#[test]
fn should_clamp_zero_chunk_sizes_to_at_least_one_token() {
    let zero_policy = FamilyExecutionPolicy {
        in_memory_prompt_chunk_tokens: 0,
        streaming_prompt_chunk_tokens: 0,
        ..sample_policy()
    };
    let clamped_configured =
        settle_policy_prompt_chunk(Some(0), zero_policy, true, false, PromptChunkGpu::CpuOnly);
    assert_eq!(clamped_configured.chunk_tokens, 1);

    let clamped_streaming =
        settle_policy_prompt_chunk(None, zero_policy, false, true, PromptChunkGpu::CpuOnly);
    assert_eq!(clamped_streaming.chunk_tokens, 1);
}
