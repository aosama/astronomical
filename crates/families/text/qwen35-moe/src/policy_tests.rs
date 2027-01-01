use text_generation::PromptChunkGpu;

use super::{QWEN35_MOE_CANDIDATE_VERIFY_WIDTHS, resolve_qwen35_moe_execution_policy};

#[test]
fn should_select_4096_in_memory_chunk_on_m5_and_2048_on_older_or_cpu_targets() {
    let m5_policy = resolve_qwen35_moe_execution_policy(PromptChunkGpu::M5OrNewer);
    assert_eq!(m5_policy.in_memory_prompt_chunk_tokens, 4_096);
    assert_eq!(m5_policy.streaming_prompt_chunk_tokens, 4_096);
    assert_eq!(m5_policy.prefill_layer_submission_interval, 1);
    assert_eq!(m5_policy.decode_layer_submission_interval, 3);
    assert!(m5_policy.use_gated_delta_chunkwise_nax_prefill);
    assert!(m5_policy.use_row_exact_tree_attention);
    assert!(m5_policy.use_gpu_keyed_draft_verification_sampling);
    assert!(m5_policy.use_two_tier_draft_shortlist);
    assert_eq!(
        m5_policy.candidate_verify_widths,
        &QWEN35_MOE_CANDIDATE_VERIFY_WIDTHS
    );

    let pre_m5_policy = resolve_qwen35_moe_execution_policy(PromptChunkGpu::OlderThanM5);
    assert_eq!(pre_m5_policy.in_memory_prompt_chunk_tokens, 2_048);
    assert_eq!(pre_m5_policy.streaming_prompt_chunk_tokens, 4_096);

    let cpu_policy = resolve_qwen35_moe_execution_policy(PromptChunkGpu::CpuOnly);
    assert_eq!(cpu_policy.in_memory_prompt_chunk_tokens, 2_048);
}

#[test]
fn should_keep_register_ordered_target_projections_and_early_successor_disabled_on_moe() {
    // Negative: register-ordered target projections measured as a dead-end on
    // 4-row MoE verify and must stay off across all GPU generations.
    for gpu in [
        PromptChunkGpu::M5OrNewer,
        PromptChunkGpu::OlderThanM5,
        PromptChunkGpu::CpuOnly,
    ] {
        let policy = resolve_qwen35_moe_execution_policy(gpu);
        assert!(!policy.use_register_ordered_projections_for_draft_tree);
        assert!(!policy.enable_early_successor_submission);
        assert_eq!(policy.draft_tree_node_budget_override, None);
    }
}
