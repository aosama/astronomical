//! Unit tests for pure-ANE DFlash2 speculative decoding orchestration,
//! lossless `keyed_sample` verification, tap buffering, and payoff guard.

use super::*;
use model_discovery::families::bonsai_ane::BonsaiAneDrafterAttentionKind;

pub(crate) fn sample_drafter_manifest() -> BonsaiAneDrafterManifest {
    BonsaiAneDrafterManifest {
        drafter_file: "drafter.mlmodelc".to_owned(),
        selector_codebooks_file: Some("selector_codebooks.bin".to_owned()),
        block_size: 8,
        mask_token_id: 248_077,
        hidden_channels: 4,
        intermediate_channels: 8,
        attention_heads: 2,
        key_value_heads: 1,
        head_dimension: 2,
        sliding_window: 6,
        kv_slot_count: 14,
        ingest_context_width: 8,
        layer_attention: vec![BonsaiAneDrafterAttentionKind::SlidingWindow],
        block_is_causal: false,
        conv_kernel_size: 2,
        conv_group_size: 2,
        selector_rank: Some(64),
        selector_top_k: 4,
        target_layer_ids: vec![1, 5],
        rms_norm_epsilon: 1e-6,
        rope_theta: 10_000_000.0,
    }
}

#[test]
fn should_verify_linear_chain_losslessly_for_greedy_and_keyed_sampling() {
    let draft_tokens = vec![10, 20, 30, 40];
    let distributions = vec![
        FilteredTargetDistribution {
            argmax_token_id: 10,
            token_ids: vec![10],
            probabilities: vec![1.0],
        },
        FilteredTargetDistribution {
            argmax_token_id: 20,
            token_ids: vec![20],
            probabilities: vec![1.0],
        },
        FilteredTargetDistribution {
            argmax_token_id: 99,
            token_ids: vec![99],
            probabilities: vec![1.0],
        },
        FilteredTargetDistribution {
            argmax_token_id: 40,
            token_ids: vec![40],
            probabilities: vec![1.0],
        },
        FilteredTargetDistribution {
            argmax_token_id: 50,
            token_ids: vec![50],
            probabilities: vec![1.0],
        },
    ];

    // Positive: greedy accepts 2 drafts + bonus token 99 = 3 emitted tokens.
    let (emitted, accepted) = verify_linear_chain(
        &draft_tokens,
        &distributions,
        12,
        SamplingParameters::greedy(),
        42,
    );
    assert_eq!(accepted, 2);
    assert_eq!(emitted, vec![10, 20, 99]);

    // Positive: sampled (T=0.7) with point-mass distributions agrees identically.
    let sampled_params = SamplingParameters {
        temperature: 0.7,
        top_p: 0.9,
        top_k: 20,
    };
    let (emitted_sampled, accepted_sampled) =
        verify_linear_chain(&draft_tokens, &distributions, 12, sampled_params, 42);
    assert_eq!(accepted_sampled, 2);
    assert_eq!(emitted_sampled, vec![10, 20, 99]);

    // Edge: all drafts accepted yields W emitted tokens (W-1 accepted + 1 bonus).
    let all_match_dists: Vec<FilteredTargetDistribution> = [10, 20, 30, 40, 50]
        .into_iter()
        .map(|tok| FilteredTargetDistribution {
            argmax_token_id: tok,
            token_ids: vec![tok],
            probabilities: vec![1.0],
        })
        .collect();
    let (all_emitted, all_accepted) = verify_linear_chain(
        &draft_tokens,
        &all_match_dists,
        12,
        SamplingParameters::greedy(),
        0,
    );
    assert_eq!(all_accepted, 4);
    assert_eq!(all_emitted, vec![10, 20, 30, 40, 50]);

    // Negative: first draft rejected immediately emits only the target bonus token.
    let mut reject_first = distributions;
    reject_first[0].argmax_token_id = 777;
    let (first_only, zero_accepted) = verify_linear_chain(
        &draft_tokens,
        &reject_first,
        12,
        SamplingParameters::greedy(),
        0,
    );
    assert_eq!(zero_accepted, 0);
    assert_eq!(first_only, vec![777]);
}

#[test]
fn should_buffer_and_trim_prompt_taps_and_trigger_payoff_cooldown_only_on_zero_streak() {
    let manifest = sample_drafter_manifest();
    let mut session = AneSpeculationSession::new(7, &manifest);

    // Append 4 tokens then 5 tokens into sliding_window=6 -> trims oldest 3 tokens.
    let chunk_a = vec![vec![1_u16; 4 * 4], vec![2_u16; 4 * 4]];
    let chunk_b = vec![vec![3_u16; 4 * 5], vec![4_u16; 4 * 5]];
    session.append_channel_major_taps(&chunk_a, 10, 4);
    assert_eq!(session.pending_token_count, 4);
    assert_eq!(session.first_pending_position, 10);

    session.append_channel_major_taps(&chunk_b, 14, 5);
    assert_eq!(session.pending_token_count, 6);
    assert_eq!(session.first_pending_position, 13);
    // First column of each channel in tap 0 is 1 (from chunk_a tail), remaining 5 are 3 (from chunk_b).
    assert_eq!(&session.pending_taps[0][0..6], &[1, 3, 3, 3, 3, 3]);

    // Payoff guard stays off while 4-round average beats break-even (1.75 kept/round):
    // [1, 1, 4, 2] -> avg 2.00 stays active, then 4 consecutive 0-accept rounds cool down.
    session.record_round_stats(7, 0, 36.0);
    session.record_round_stats(7, 0, 36.0);
    session.record_round_stats(7, 3, 36.0);
    session.record_round_stats(7, 1, 36.0);
    assert!(!session.payoff.is_cooling_down());
    for _ in 0..4 {
        session.record_round_stats(7, 0, 36.0);
    }
    assert!(session.payoff.is_cooling_down());
    assert!(!session.note_fallback_token(22.0));

    // Discarding queued tokens withdraws unsent accepted count cleanly.
    session.queued_tokens.extend([101, 102]);
    let before = session.statistics().accepted_token_count;
    session.discard_queued_tokens();
    assert!(session.queued_tokens.is_empty());
    assert_eq!(
        session.statistics().accepted_token_count,
        before.saturating_sub(2)
    );
}
