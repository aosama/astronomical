use super::{
    astro_ssd_prompt_cache_boundary_clamped_prefill_chunk_end,
    astro_ssd_prompt_cache_boundary_completed_prefill_chunk_tokens,
    astro_ssd_prompt_cache_clamped_prefill_chunk_end,
    astro_ssd_prompt_cache_partial_tail_capture_end, next_unaligned_pinned_prefix_capture_end,
    resolve_prompt_prefill_chunk_span,
};

#[test]
fn should_report_completed_boundary_tokens_and_clamp_prefill_to_next_persistent_boundary() {
    for (chunk_start, chunk_end, block_tokens, expected_completed) in [
        (0, 128, 2_048, Vec::new()),
        (0, 2_048, 2_048, vec![2_048]),
        (0, 4_096, 2_048, vec![2_048, 4_096]),
        (128, 4_096, 2_048, vec![1_920, 3_968]),
        (22_528, 26_624, 2_048, vec![2_048, 4_096]),
        (22_528, 25_000, 2_048, vec![2_048]),
        (0, 1_536, 512, vec![512, 1_024, 1_536]),
        (2_048, 2_048, 2_048, Vec::new()),
        (4_096, 2_048, 2_048, Vec::new()),
        (0, 4_096, 0, Vec::new()),
        (usize::MAX - 1_024, usize::MAX, 2_048, Vec::new()),
    ] {
        assert_eq!(
            astro_ssd_prompt_cache_boundary_completed_prefill_chunk_tokens(
                chunk_start,
                chunk_end,
                block_tokens,
            ),
            expected_completed
        );
    }

    for (chunk_start, requested_end, block_tokens, expected_end) in [
        (0, 128, 2_048, 128),
        (0, 4_096, 2_048, 2_048),
        (128, 4_096, 2_048, 2_048),
        (2_048, 8_192, 2_048, 4_096),
        (2_048, 2_048, 2_048, 2_048),
        (4_096, 2_048, 2_048, 2_048),
        (0, 4_096, 0, 4_096),
        (usize::MAX - 1_024, usize::MAX, 2_048, usize::MAX),
    ] {
        assert_eq!(
            astro_ssd_prompt_cache_boundary_clamped_prefill_chunk_end(
                chunk_start,
                requested_end,
                block_tokens,
            ),
            expected_end
        );
    }
}

#[test]
fn should_compose_durable_boundary_partial_tail_and_unaligned_pinned_prefix_clamps() {
    for (prompt_tokens, block_tokens, expected_tail_end) in [
        (7_722, 3_328, 7_721),
        (1, 3_328, 0),
        (3_328, 3_328, 3_328),
        (6_656, 3_328, 6_656),
        (0, 3_328, 0),
    ] {
        assert_eq!(
            astro_ssd_prompt_cache_partial_tail_capture_end(prompt_tokens, block_tokens),
            expected_tail_end
        );
    }

    // Covers terminal partial-tail clamping (keep 1 token for terminal forward),
    // single-publication clamping on multi-boundary chunks, aligned prompts, and 1-token remainders.
    for (chunk_start, requested_end, prompt_tokens, block_tokens, expected_end) in [
        (6_144, 7_722, 7_722, 3_328, 7_721),
        (0, 2_048, 7_722, 512, 512),
        (2_048, 4_096, 7_722, 512, 2_560),
        (7_168, 7_722, 7_722, 512, 7_721),
        (3_328, 6_656, 6_656, 3_328, 6_656),
        (3_328, 3_329, 3_329, 3_328, 3_329),
    ] {
        assert_eq!(
            astro_ssd_prompt_cache_clamped_prefill_chunk_end(
                chunk_start,
                requested_end,
                prompt_tokens,
                block_tokens,
            ),
            expected_end
        );
    }

    assert_eq!(
        next_unaligned_pinned_prefix_capture_end(0, 4_096, 4_096, &[1_500, 2_048]),
        Some(1_500)
    );
    assert_eq!(
        next_unaligned_pinned_prefix_capture_end(0, 2_048, 4_096, &[2_048]),
        Some(2_048)
    );
    assert_eq!(
        next_unaligned_pinned_prefix_capture_end(0, 8_192, 4_096, &[0, 4_096, 8_192]),
        None
    );
    assert_eq!(
        next_unaligned_pinned_prefix_capture_end(500, 2_048, 4_096, &[500, 250]),
        None
    );
    assert_eq!(
        next_unaligned_pinned_prefix_capture_end(0, 2_048, 0, &[512]),
        None
    );
}

#[test]
fn should_resolve_pending_prompt_prefill_chunk_spans_respecting_cache_eligibility_and_completion() {
    assert!(resolve_prompt_prefill_chunk_span(8, 8, 8, true, true, 4).is_none());
    assert!(resolve_prompt_prefill_chunk_span(9, 8, 8, true, true, 4).is_none());

    // Neither availability without request permission nor permission without availability clamps.
    for (cache_available, request_permitted) in [(false, true), (true, false)] {
        let unclamped = resolve_prompt_prefill_chunk_span(
            0,
            2_048,
            1_792,
            cache_available,
            request_permitted,
            512,
        )
        .expect("prompt work is pending");
        assert_eq!(unclamped.prefill_start, 0);
        assert_eq!(unclamped.attempted_prefill_chunk_token_count, 1_792);
    }

    let boundary_clamped =
        resolve_prompt_prefill_chunk_span(0, 2_048, 1_792, true, true, 512).expect("pending");
    assert_eq!(boundary_clamped.attempted_prefill_chunk_token_count, 512);

    let terminal_clamped =
        resolve_prompt_prefill_chunk_span(8, 17, 17, true, true, 4).expect("pending");
    assert_eq!(
        terminal_clamped.attempted_prefill_chunk_token_count,
        astro_ssd_prompt_cache_clamped_prefill_chunk_end(8, 17, 17, 4) - 8
    );
    assert!(terminal_clamped.attempted_prefill_chunk_token_count < 9);
}
