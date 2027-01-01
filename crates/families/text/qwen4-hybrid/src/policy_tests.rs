use engine_core::speculative_decoding::draft_policy::MAXIMUM_POLICY_VERIFY_ROWS;
use text_generation::PromptChunkGpu;

use crate::qwen3_5_core::frozen_config_test_support::frozen_ornith_1_0_config;
use crate::qwen3_5_core::qwen4_exp_config_test_support::{
    frozen_flash_next_config, frozen_qwen4_35b_a3b_config,
};

use super::{
    LEGACY_QWEN35_MOE_CANDIDATE_VERIFY_WIDTHS, QWEN4_EXP_CANDIDATE_VERIFY_WIDTHS,
    QWEN4_MOE_CANDIDATE_VERIFY_WIDTHS, Qwen4SubfamilyKind, classify_qwen4_subfamily,
    resolve_qwen4_hybrid_execution_policy,
};

#[test]
fn should_resolve_qwen4_moe_policy_with_ane_overlap_and_resident_macos_file_cache_reuse() {
    let qwen4_moe_config = frozen_qwen4_35b_a3b_config();
    assert_eq!(qwen4_moe_config.expert_count(), 256);
    assert_eq!(qwen4_moe_config.experts_per_token(), 8);
    assert_eq!(qwen4_moe_config.hidden_size(), 2_048);
    assert_eq!(
        classify_qwen4_subfamily(&qwen4_moe_config),
        Qwen4SubfamilyKind::Qwen4Moe
    );

    let m5_policy =
        resolve_qwen4_hybrid_execution_policy(&qwen4_moe_config, PromptChunkGpu::M5OrNewer);
    assert_eq!(m5_policy.subfamily, Qwen4SubfamilyKind::Qwen4Moe);
    assert_eq!(m5_policy.in_memory_prompt_chunk_tokens, 4_096);
    assert_eq!(m5_policy.streaming_prompt_chunk_tokens, 4_096);
    assert_eq!(m5_policy.prefill_layer_submission_interval, 1);
    assert_eq!(m5_policy.reply_submission_layer_interval, 8);
    assert_eq!(m5_policy.tree_async_submission_layer_interval, 4);
    assert_eq!(
        m5_policy.candidate_verify_widths,
        &QWEN4_MOE_CANDIDATE_VERIFY_WIDTHS
    );
    assert!(m5_policy.allow_neural_engine_prefill_overlap);
    assert!(m5_policy.allow_resident_dflash_branching_tree);
    assert!(m5_policy.should_use_dflash_branching_tree(true));
    assert!(!m5_policy.should_use_dflash_branching_tree(false));
    assert!(!m5_policy.ngram_always_bypass_macos_file_cache);
    assert!(!m5_policy.should_bypass_ngram_macos_file_cache(true));
    assert!(m5_policy.should_bypass_ngram_macos_file_cache(false));

    for pre_m5_gpu in [PromptChunkGpu::OlderThanM5, PromptChunkGpu::CpuOnly] {
        let older_policy = resolve_qwen4_hybrid_execution_policy(&qwen4_moe_config, pre_m5_gpu);
        assert_eq!(older_policy.in_memory_prompt_chunk_tokens, 2_048);
        assert_eq!(older_policy.streaming_prompt_chunk_tokens, 4_096);
        assert!(older_policy.allow_neural_engine_prefill_overlap);
        assert!(!older_policy.ngram_always_bypass_macos_file_cache);
    }
}

#[test]
fn should_resolve_qwen4_exp_flash_next_policy_with_four_row_verify_ceiling_across_gpus() {
    let flash_next_config = frozen_flash_next_config();
    assert_eq!(flash_next_config.expert_count(), 512);
    assert_eq!(flash_next_config.experts_per_token(), 10);
    assert_eq!(flash_next_config.hidden_size(), 2_560);
    assert_eq!(
        classify_qwen4_subfamily(&flash_next_config),
        Qwen4SubfamilyKind::Qwen4Exp
    );

    let m5_policy =
        resolve_qwen4_hybrid_execution_policy(&flash_next_config, PromptChunkGpu::M5OrNewer);
    assert_eq!(m5_policy.subfamily, Qwen4SubfamilyKind::Qwen4Exp);
    assert_eq!(m5_policy.in_memory_prompt_chunk_tokens, 4_096);
    assert_eq!(m5_policy.streaming_prompt_chunk_tokens, 4_096);
    assert_eq!(m5_policy.prefill_layer_submission_interval, 1);
    assert_eq!(m5_policy.reply_submission_layer_interval, 8);
    assert_eq!(m5_policy.tree_async_submission_layer_interval, 4);
    assert_eq!(
        m5_policy.candidate_verify_widths,
        &QWEN4_EXP_CANDIDATE_VERIFY_WIDTHS
    );
    assert_eq!(m5_policy.max_verify_rows(None), 4);

    let older_policy =
        resolve_qwen4_hybrid_execution_policy(&flash_next_config, PromptChunkGpu::OlderThanM5);
    assert_eq!(older_policy.in_memory_prompt_chunk_tokens, 2_048);
    let cpu_policy =
        resolve_qwen4_hybrid_execution_policy(&flash_next_config, PromptChunkGpu::CpuOnly);
    assert_eq!(cpu_policy.in_memory_prompt_chunk_tokens, 2_048);
}

#[test]
fn should_never_enable_neural_engine_prefill_overlap_or_macos_file_cache_on_qwen4_exp() {
    let flash_next_config = frozen_flash_next_config();
    for gpu in [
        PromptChunkGpu::M5OrNewer,
        PromptChunkGpu::OlderThanM5,
        PromptChunkGpu::CpuOnly,
    ] {
        let policy = resolve_qwen4_hybrid_execution_policy(&flash_next_config, gpu);
        assert!(!policy.allow_neural_engine_prefill_overlap);
        assert!(!policy.allow_resident_dflash_branching_tree);
        assert!(!policy.should_use_dflash_branching_tree(true));
        assert!(policy.ngram_always_bypass_macos_file_cache);
        // Negative: even when every expert layer is marked resident, Flash-Next's
        // 30 GB N-gram table must still use `F_NOCACHE`.
        assert!(policy.should_bypass_ngram_macos_file_cache(true));
        assert!(policy.should_bypass_ngram_macos_file_cache(false));
        assert!(!policy.candidate_verify_widths.contains(&6));
        assert!(!policy.candidate_verify_widths.contains(&8));
    }
}

#[test]
fn should_classify_and_resolve_legacy_single_lane_qwen35_separately_from_qwen4_subfamilies() {
    let legacy_moe_config = frozen_ornith_1_0_config();
    assert_eq!(
        classify_qwen4_subfamily(&legacy_moe_config),
        Qwen4SubfamilyKind::LegacySingleLaneQwen35
    );
    let m5_policy =
        resolve_qwen4_hybrid_execution_policy(&legacy_moe_config, PromptChunkGpu::M5OrNewer);
    assert_eq!(
        m5_policy.subfamily,
        Qwen4SubfamilyKind::LegacySingleLaneQwen35
    );
    assert_eq!(m5_policy.in_memory_prompt_chunk_tokens, 4_096);
    assert_eq!(
        m5_policy.candidate_verify_widths,
        &LEGACY_QWEN35_MOE_CANDIDATE_VERIFY_WIDTHS
    );
    assert!(!m5_policy.allow_neural_engine_prefill_overlap);
    assert!(!m5_policy.allow_resident_dflash_branching_tree);
    assert!(!m5_policy.should_use_dflash_branching_tree(true));
    assert!(!m5_policy.ngram_always_bypass_macos_file_cache);
}

#[test]
fn should_respect_subfamily_verify_widths_and_handle_hosted_dflash_drafter_boundaries() {
    let flash_next_config = frozen_flash_next_config();
    let flash_next_policy =
        resolve_qwen4_hybrid_execution_policy(&flash_next_config, PromptChunkGpu::M5OrNewer);

    // Without a hosted DFlash2 drafter, Flash-Next stays capped at 4 verify rows.
    assert_eq!(flash_next_policy.max_verify_rows(None), 4);
    assert_eq!(
        flash_next_policy.candidate_verify_widths_for_drafter(512, None),
        &[1, 2, 4]
    );

    // Boundary: zero-node drafter budget clamps to plain decode (1 row).
    assert_eq!(flash_next_policy.max_verify_rows(Some(0)), 1);
    assert_eq!(
        flash_next_policy.candidate_verify_widths_for_drafter(512, Some(0)),
        &[1]
    );

    // Boundary: a 3-node DFlash2 budget equals Flash-Next's 4-row ceiling.
    assert_eq!(flash_next_policy.max_verify_rows(Some(3)), 4);
    assert_eq!(
        flash_next_policy.candidate_verify_widths_for_drafter(512, Some(3)),
        &[1, 2, 4]
    );

    // Override: an explicit 7-node hosted DFlash2 drafter widens MoE verify up to 8 rows,
    // while oversized budgets clamp cleanly at MAXIMUM_POLICY_VERIFY_ROWS.
    assert_eq!(flash_next_policy.max_verify_rows(Some(7)), 8);
    assert_eq!(
        flash_next_policy.candidate_verify_widths_for_drafter(512, Some(7)),
        &QWEN4_MOE_CANDIDATE_VERIFY_WIDTHS
    );
    assert_eq!(
        flash_next_policy.max_verify_rows(Some(usize::MAX)),
        MAXIMUM_POLICY_VERIFY_ROWS
    );

    // Narrow hosted DFlash2 budget on Qwen4Moe trims widths above the hosted budget.
    let qwen4_moe_config = frozen_qwen4_35b_a3b_config();
    let qwen4_moe_policy =
        resolve_qwen4_hybrid_execution_policy(&qwen4_moe_config, PromptChunkGpu::M5OrNewer);
    assert_eq!(
        qwen4_moe_policy.candidate_verify_widths_for_drafter(256, Some(3)),
        &[1, 2, 4]
    );
    assert_eq!(
        qwen4_moe_policy.candidate_verify_widths_for_drafter(256, Some(7)),
        &[1, 2, 4, 6, 8]
    );
}
