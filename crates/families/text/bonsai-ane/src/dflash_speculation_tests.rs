//! Unit tests for pure-ANE DFlash2 speculative decoding orchestration,
//! lossless `keyed_sample` verification, queued-token discard tap alignment,
//! and payoff guard integration (issues #3506, #3551).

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
fn should_trim_unemitted_taps_on_queue_discard_and_keep_initial_cooldown_taps_contiguous() {
    let manifest = sample_drafter_manifest();
    let mut session = AneSpeculationSession::new_with_alignment(7, &manifest, true);
    assert!(session.drafter_initialized);

    // Simulate a round committing 4 tokens [r_0, d_1, d_2, d_3] while emitting d_1 (EOS)
    // and leaving [d_2, d_3, bonus_4] (3 tokens) in `queued_tokens`.
    session.tap_buffer.replace_with_verified_prefix(
        vec![
            [11_u16, 12, 13, 14].repeat(4),
            [21_u16, 22, 23, 24].repeat(4),
        ],
        &[500, 501, 502, 503],
        10,
    );
    session.record_round_stats(7, 3, 36.0);
    session.queued_tokens.extend([502, 503, 504]);
    let accepted_before = session.statistics().accepted_token_count;

    // Discarding 3 queued tokens trims `3 - 1 = 2` committed tap columns ([502, 503]),
    // leaving exact emitted prefix [500, 501] in `tap_buffer` and withdrawing 3 accepted stats.
    session.discard_queued_tokens();
    assert!(session.queued_tokens.is_empty());
    assert_eq!(session.tap_buffer.pending_token_ids(), &[500, 501]);
    assert_eq!(
        session.statistics().accepted_token_count,
        accepted_before.saturating_sub(3)
    );

    // 6 consecutive zero-accept rounds enter the initial 32-token cooldown, during
    // which `note_fallback_token` MUST return `true` so tap continuity is unbroken.
    for _ in 0..6 {
        session.record_round_stats(7, 0, 36.0);
    }
    assert!(session.payoff.is_cooling_down());
    assert!(session.note_fallback_token(22.0));
}
