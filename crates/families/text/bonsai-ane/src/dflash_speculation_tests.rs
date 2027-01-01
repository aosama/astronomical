//! Unit tests for pure-ANE DFlash2 + zero-drafter `ContextCopyProposer`
//! speculative decoding orchestration, lossless `keyed_sample` verification,
//! padded short-copy verification safety, contiguous `PendingTapBuffer`
//! preservation, rolling copy cooldown backoff, and queued-token discard tap
//! alignment (issues #3506, #3551, #3765).

use super::*;
use crate::dflash_chain_verification::{build_padded_verify_block, verify_linear_chain};
use crate::policy::{BonsaiAneExecutionPolicy, resolve_bonsai_ane_execution_policy};
use model_discovery::families::bonsai_ane::BonsaiAneDrafterAttentionKind;
use neural_engine::decoder_run::locked_surface_sampling::FilteredTargetDistribution;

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

fn deterministic_distributions(argmax_tokens: &[u32]) -> Vec<FilteredTargetDistribution> {
    argmax_tokens
        .iter()
        .copied()
        .map(|token_id| FilteredTargetDistribution {
            argmax_token_id: token_id,
            token_ids: vec![token_id],
            probabilities: vec![1.0],
        })
        .collect()
}

fn synthetic_channel_major_taps(
    tap_count: usize,
    hidden_channels: usize,
    token_ids: &[u32],
) -> Vec<Vec<u16>> {
    (0..tap_count)
        .map(|tap_index| {
            let mut tap_matrix = Vec::with_capacity(hidden_channels * token_ids.len());
            for channel_index in 0..hidden_channels {
                for &token_id in token_ids {
                    let marker =
                        (tap_index as u16) * 1_000 + (channel_index as u16) * 100 + token_id as u16;
                    tap_matrix.push(marker);
                }
            }
            tap_matrix
        })
        .collect()
}

#[test]
fn should_verify_linear_chain_losslessly_for_greedy_and_keyed_sampling() {
    let draft_tokens = vec![10, 20, 30, 40];
    let distributions = deterministic_distributions(&[10, 20, 99, 40, 50]);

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
    let all_match_dists = deterministic_distributions(&[10, 20, 30, 40, 50]);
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

fn session_with_seeded_prompt_tail_taps(
    sliding_window: usize,
    prompt_tokens: &[u32],
    tail_len: usize,
) -> AneSpeculationSession {
    let mut manifest = sample_drafter_manifest();
    manifest.sliding_window = sliding_window;
    let policy = resolve_bonsai_ane_execution_policy(manifest.hidden_channels);
    let mut session =
        AneSpeculationSession::new_with_policy(99, &manifest, false, policy, prompt_tokens);
    if tail_len > 0 {
        let start = prompt_tokens.len() - tail_len;
        let tail_tokens = &prompt_tokens[start..];
        let tail_taps = synthetic_channel_major_taps(2, 4, tail_tokens);
        session.tap_buffer.append_channel_major_taps(
            &tail_taps,
            tail_tokens,
            start,
            Some(prompt_tokens),
        );
    }
    session
}

#[test]
fn should_accept_partial_zero_drafter_copy_chain_without_accepting_padded_slots() {
    // Trailing 4-token periodic loop [80, 81, 82, 83] repeated 4 times: its 12-token
    // suffix match sits at `len - 4`, so `propose_for_dflash_skip(7)` returns 4 tokens (< 7).
    let mut prompt_tokens = Vec::new();
    for _ in 0..3 {
        prompt_tokens.extend_from_slice(&[80_u32, 81, 82, 83]);
    }
    prompt_tokens.extend_from_slice(&[80, 81, 82]);
    let prompt_len = prompt_tokens.len();
    let mut session = session_with_seeded_prompt_tail_taps(16, &prompt_tokens, 3);

    let round1_anchor = 83_u32;
    session.record_committed_context_tokens(&[round1_anchor]);
    let short_copy = session
        .try_propose_zero_drafter_copy(7)
        .expect("12-token periodic match with 4-token tail must trigger zero-drafter copy");
    assert_eq!(short_copy, vec![80, 81, 82, 83]);

    let padded_block = build_padded_verify_block(round1_anchor, &short_copy, 8);
    assert_eq!(padded_block, vec![83, 80, 81, 82, 83, 83, 83, 83]);

    // Even when target distributions at padded columns 4..8 match the pad token 83,
    // `verify_linear_chain` MUST stop at `short_copy.len() == 4` and never accept pad slots!
    let round1_dists = deterministic_distributions(&[80, 81, 82, 83, 83, 83, 83, 83]);
    let (emitted1, accepted1) = verify_linear_chain(
        &short_copy,
        &round1_dists,
        prompt_len as u64,
        SamplingParameters::greedy(),
        99,
    );
    assert_eq!(accepted1, 4);
    assert_eq!(emitted1, vec![80, 81, 82, 83, 83]);
    let committed1 = &padded_block[..accepted1 + 1];
    assert_eq!(committed1, &[83, 80, 81, 82, 83]);
    let verified_taps1 = synthetic_channel_major_taps(2, 4, committed1);
    let first_out1 = session.finish_zero_drafter_copy_round(
        committed1,
        &verified_taps1,
        prompt_len,
        short_copy.len(),
        accepted1,
        emitted1,
        24.0,
    );
    assert_eq!(first_out1, 80);
    assert_eq!(
        session.tap_buffer.pending_token_ids(),
        &[80, 81, 82, 83, 80, 81, 82, 83]
    );
}

#[test]
fn should_accept_full_zero_drafter_copy_chain_and_preserve_contiguous_sliding_taps() {
    let mut prompt_tokens: Vec<u32> = (40..52).collect();
    prompt_tokens.extend(60..70);
    let prompt_len = prompt_tokens.len();
    let mut session = session_with_seeded_prompt_tail_taps(10, &prompt_tokens, 4);

    let mut cursor_pos = prompt_len;
    for token_id in 40_u32..51 {
        let _ = session.note_fallback_committed_token(token_id, 18.0, true);
        let tap = synthetic_channel_major_taps(2, 4, &[token_id]);
        session
            .tap_buffer
            .append_channel_major_taps(&tap, &[token_id], cursor_pos, None);
        cursor_pos += 1;
    }

    // Consecutive copied rounds: Round 1 accepts 4 tokens [60..64] + bonus 64,
    // followed immediately by Round 2 accepting full 7 tokens!
    session.record_committed_context_tokens(&[51]);
    let full_copy = session
        .try_propose_zero_drafter_copy(7)
        .expect("12-token match with >= 7 continuation tokens must propose full 7 slots");
    assert_eq!(full_copy, vec![60, 61, 62, 63, 64, 65, 66]);
    let full_block = build_padded_verify_block(51, &full_copy, 8);
    assert_eq!(full_block, vec![51, 60, 61, 62, 63, 64, 65, 66]);
    let round_dists = deterministic_distributions(&[60, 61, 62, 63, 64, 65, 66, 67]);
    let (emitted, accepted) = verify_linear_chain(
        &full_copy,
        &round_dists,
        cursor_pos as u64,
        SamplingParameters::greedy(),
        99,
    );
    assert_eq!(accepted, 7);
    let committed = &full_block[..accepted + 1];
    let verified_taps = synthetic_channel_major_taps(2, 4, committed);
    let first_out = session.finish_zero_drafter_copy_round(
        committed,
        &verified_taps,
        cursor_pos,
        full_copy.len(),
        accepted,
        emitted,
        25.0,
    );
    assert_eq!(first_out, 60);
    assert_eq!(session.tap_buffer.pending_token_count(), 10);
    assert_eq!(
        session.tap_buffer.first_pending_position() + 10,
        cursor_pos + 8
    );
    assert_eq!(
        session
            .tap_buffer
            .prefix_before_first_position()
            .map(<[u32]>::len),
        Some(session.tap_buffer.first_pending_position())
    );
}

#[test]
fn should_back_off_to_neural_dflash_after_repeated_zero_accept_copy_attempts() {
    let manifest = sample_drafter_manifest();
    let policy = resolve_bonsai_ane_execution_policy(manifest.hidden_channels);
    let prompt_tokens: Vec<u32> = (100..160).collect();
    let mut session =
        AneSpeculationSession::new_with_policy(7, &manifest, true, policy, &prompt_tokens);

    // Repeat prompt[0..16] so `ContextCopyProposer` proposes 7 tokens, then reject
    // all 4 consecutive copy attempts (0 accepted), committing the target's rejected
    // bonus token `900 + attempt` between attempts.
    let mut anchor_pos = prompt_tokens.len();
    for attempt in 0..4_u32 {
        if attempt > 0 {
            session.record_committed_context_tokens(&[900 + attempt]);
            anchor_pos += 1;
        }
        session.record_committed_context_tokens(&prompt_tokens[0..15]);
        anchor_pos += 15;
        let anchor_tok = prompt_tokens[15];
        session.record_committed_context_tokens(&[anchor_tok]);
        let copied = session
            .try_propose_zero_drafter_copy(7)
            .expect("copy proposer should still be active before 4th miss");
        assert_eq!(copied.len(), 7);
        let committed = [anchor_tok];
        let taps = synthetic_channel_major_taps(2, 4, &committed);
        let _ = session.finish_zero_drafter_copy_round(
            &committed,
            &taps,
            anchor_pos,
            copied.len(),
            0,
            vec![900 + attempt + 1],
            22.0,
        );
        anchor_pos += 1;
    }

    // Negative invariant: after 4 consecutive 0-accept misses, `ContextCopyProposer`
    // enters its 8-round quiet cooldown (`try_propose_zero_drafter_copy` returns `None`),
    // while `AneSpeculationPayoff` is NOT in plain-decode cooldown so neural DFlash2 runs!
    assert!(!session.payoff.is_cooling_down());
    session.record_committed_context_tokens(&[999]);
    session.record_committed_context_tokens(&prompt_tokens[0..18]);
    for _quiet_round in 0..8 {
        assert!(session.try_propose_zero_drafter_copy(7).is_none());
    }
    // 9th round exits quiet window and matches the 18-token prompt prefix [100..118] -> [118..125].
    assert_eq!(
        session.try_propose_zero_drafter_copy(7),
        Some(prompt_tokens[18..25].to_vec())
    );

    // Explicit policy toggle `enable_zero_drafter_context_copy: false` disables copy completely.
    let disabled_policy = BonsaiAneExecutionPolicy {
        enable_zero_drafter_context_copy: false,
        ..policy
    };
    let mut disabled_session =
        AneSpeculationSession::new_with_policy(7, &manifest, true, disabled_policy, &prompt_tokens);
    disabled_session.record_committed_context_tokens(&prompt_tokens[0..16]);
    assert!(disabled_session.try_propose_zero_drafter_copy(7).is_none());
}

#[test]
fn should_trim_unemitted_taps_and_stats_on_early_eos_after_zero_drafter_copy_round() {
    let mut manifest = sample_drafter_manifest();
    manifest.sliding_window = 12;
    let policy = resolve_bonsai_ane_execution_policy(manifest.hidden_channels);
    let prompt_tokens: Vec<u32> = (200..240).collect();
    let mut session =
        AneSpeculationSession::new_with_policy(11, &manifest, true, policy, &prompt_tokens);

    // Buffer 2 earlier taps [214, 215] at positions [40, 41] before the copy round.
    let prior_tokens = [214_u32, 215];
    let prior_taps = synthetic_channel_major_taps(2, 4, &prior_tokens);
    session
        .tap_buffer
        .append_channel_major_taps(&prior_taps, &prior_tokens, 40, None);

    // Seed matching prefix [200..215] and run a copied round at anchor 215 (position 42)
    // proposing 5 tokens [216..221] and accepting 3 ([216, 217, 218]) + bonus 999.
    session.record_committed_context_tokens(&prompt_tokens[0..15]);
    session.record_committed_context_tokens(&[215]);
    let copied = session
        .try_propose_zero_drafter_copy(5)
        .expect("copy chain proposed");
    assert_eq!(copied, vec![216, 217, 218, 219, 220]);

    let committed = [215_u32, 216, 217, 218];
    let verified_taps = synthetic_channel_major_taps(2, 4, &committed);
    let first_emitted = session.finish_zero_drafter_copy_round(
        &committed,
        &verified_taps,
        42,
        copied.len(),
        3,
        vec![216, 217, 218, 999],
        20.0,
    );
    // `first_emitted` (216) is EOS! Queued tokens hold [217, 218, 999] (3 tokens).
    assert_eq!(first_emitted, 216);
    assert_eq!(session.statistics().drafted_token_count, 5);
    assert_eq!(session.statistics().accepted_token_count, 3);
    assert_eq!(
        session.tap_buffer.pending_token_ids(),
        &[214, 215, 215, 216, 217, 218]
    );

    // Boundary: `discard_queued_tokens` discards 3 queued tokens, trims `3 - 1 = 2`
    // unemitted committed tap columns ([217, 218]) while preserving earlier buffered
    // taps [214, 215] + emitted [215, 216], and withdraws 3 unsent accepted tokens!
    session.discard_queued_tokens();
    assert!(session.pop_queued_token().is_none());
    assert_eq!(
        session.tap_buffer.pending_token_ids(),
        &[214, 215, 215, 216]
    );
    assert_eq!(session.statistics().accepted_token_count, 0);
    assert_eq!(session.statistics().round_count, 1);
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

    // 6 consecutive zero-accept neural rounds enter the initial 32-token cooldown,
    // during which `note_fallback_committed_token` MUST return `true` for tap continuity.
    for _ in 0..6 {
        session.record_round_stats(7, 0, 36.0);
    }
    assert!(session.payoff.is_cooling_down());
    assert!(session.note_fallback_committed_token(502, 22.0, true));
}
