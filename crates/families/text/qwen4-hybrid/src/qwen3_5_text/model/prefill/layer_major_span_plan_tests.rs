//! Layer-major span plans: the chunk path's spans with `astro_ssd_prompt_cache`
//! on and off, a prompt one span long, a block-aligned prompt, pinned partial
//! prefixes, and cursors starting past zero.

use super::{
    layer_major_span_plan, layer_major_span_plan_up_to_frontier,
    layer_major_span_plan_with_pinned_prefixes,
};
use crate::qwen3_5_text::model::layer_major_prefill::LayerMajorSpan;

const CHUNK_TOKENS: usize = 4096;
const BLOCK_TOKENS: usize = 1792;

fn span(
    start_token: usize,
    end_token: usize,
    interior_boundary_tokens: Vec<usize>,
    ends_at_inner_boundary: bool,
) -> LayerMajorSpan {
    LayerMajorSpan {
        start_token,
        end_token,
        interior_boundary_tokens,
        ends_at_inner_boundary,
    }
}

#[test]
fn should_plan_unchunked_and_chunked_layer_major_spans_across_cursors_and_degenerate_inputs() {
    let multi_chunk_plan =
        layer_major_span_plan(0, 10_000, CHUNK_TOKENS, None).expect("three spans");
    assert_eq!(multi_chunk_plan.group_end_token, 10_000);
    assert_eq!(
        multi_chunk_plan.spans,
        vec![
            span(0, 4096, Vec::new(), false),
            span(4096, 8192, Vec::new(), false),
            span(8192, 10_000, Vec::new(), false),
        ]
    );
    assert_eq!(
        layer_major_span_plan(0, 10_000, CHUNK_TOKENS, Some(0)),
        Some(multi_chunk_plan)
    );

    for single_span_length in [1000, CHUNK_TOKENS] {
        let single_span_plan =
            layer_major_span_plan(0, single_span_length, CHUNK_TOKENS, None).expect("one span");
        assert_eq!(single_span_plan.group_end_token, single_span_length);
        assert_eq!(
            single_span_plan.spans,
            vec![span(0, single_span_length, Vec::new(), false)]
        );
    }

    let offset_cursor_plan =
        layer_major_span_plan(1000, 9200, CHUNK_TOKENS, None).expect("offset plan");
    assert_eq!(offset_cursor_plan.group_end_token, 9200);
    assert_eq!(
        offset_cursor_plan.spans,
        vec![
            span(0, 4096, Vec::new(), false),
            span(4096, 8192, Vec::new(), false),
            span(8192, 8200, Vec::new(), false),
        ]
    );

    assert_eq!(layer_major_span_plan(1000, 1000, CHUNK_TOKENS, None), None);
    let zero_chunk_plan = layer_major_span_plan(0, 3, 0, None).expect("one-token progress spans");
    assert_eq!(zero_chunk_plan.spans.len(), 3);
}

#[test]
fn should_align_spans_and_interior_boundaries_for_astro_ssd_prompt_cache_blocks() {
    let tail_capture_plan =
        layer_major_span_plan(0, 4350, CHUNK_TOKENS, Some(BLOCK_TOKENS)).expect("two spans");
    assert_eq!(tail_capture_plan.group_end_token, 4349);
    assert_eq!(tail_capture_plan.largest_span_token_count(), 2557);
    assert_eq!(
        tail_capture_plan.spans,
        vec![
            span(0, 1792, Vec::new(), true),
            span(1792, 4349, vec![1792], false),
        ]
    );

    let block_aligned_plan =
        layer_major_span_plan(0, 3584, CHUNK_TOKENS, Some(BLOCK_TOKENS)).expect("aligned spans");
    assert_eq!(block_aligned_plan.group_end_token, 3584);
    assert_eq!(
        block_aligned_plan.spans,
        vec![
            span(0, 1792, Vec::new(), true),
            span(1792, 3584, Vec::new(), false),
        ]
    );

    let interior_boundary_plan =
        layer_major_span_plan(0, 5000, 2048, Some(BLOCK_TOKENS)).expect("multi-block chunk");
    assert_eq!(
        interior_boundary_plan.spans[0],
        span(0, 2048, vec![1792], false)
    );

    let one_short_plan =
        layer_major_span_plan(1791, 4350, CHUNK_TOKENS, Some(BLOCK_TOKENS)).expect("1-short");
    assert_eq!(one_short_plan.spans[0], span(0, 1, Vec::new(), true));
    assert_eq!(one_short_plan.group_end_token, 4349);

    let from_block_cursor_plan =
        layer_major_span_plan(1792, 4350, CHUNK_TOKENS, Some(BLOCK_TOKENS)).expect("from block");
    assert_eq!(
        from_block_cursor_plan.spans,
        vec![span(0, 2557, vec![1792], false)]
    );
}

#[test]
fn should_stop_group_early_at_unaligned_pinned_prefixes_and_skip_aligned_offsets() {
    let interior_pinned = layer_major_span_plan_with_pinned_prefixes(
        0,
        4_350,
        CHUNK_TOKENS,
        Some(BLOCK_TOKENS),
        &[1_024],
    )
    .expect("interior pinned offset");
    assert_eq!(interior_pinned.group_end_token, 1_024);
    assert_eq!(
        interior_pinned.spans,
        vec![span(0, 1_024, Vec::new(), false)]
    );

    let exact_chunk_pinned =
        layer_major_span_plan_with_pinned_prefixes(0, 6_000, 1_024, Some(4_096), &[1_024])
            .expect("exact chunk-end pinned offset");
    assert_eq!(exact_chunk_pinned.group_end_token, 1_024);

    let block_aligned_pinned = layer_major_span_plan_with_pinned_prefixes(
        0,
        4_350,
        CHUNK_TOKENS,
        Some(BLOCK_TOKENS),
        &[BLOCK_TOKENS],
    )
    .expect("aligned pinned offset");
    assert_eq!(block_aligned_pinned.group_end_token, 4_349);
}

#[test]
fn should_limit_multi_span_plans_to_their_first_span_and_step_across_a_full_prompt() {
    let first_block_span = layer_major_span_plan(0, 4350, CHUNK_TOKENS, Some(BLOCK_TOKENS))
        .expect("two spans")
        .limited_to_first_span(0);
    assert_eq!(first_block_span.group_end_token, 1792);
    assert_eq!(
        first_block_span.spans,
        vec![span(0, 1792, Vec::new(), false)]
    );

    let one_span_plan = layer_major_span_plan(0, 1000, CHUNK_TOKENS, None).expect("one span");
    assert_eq!(
        one_span_plan.clone().limited_to_first_span(0),
        one_span_plan
    );

    let offset_first_span = layer_major_span_plan(1000, 10_000, CHUNK_TOKENS, None)
        .expect("three spans")
        .limited_to_first_span(1000);
    assert_eq!(offset_first_span.group_end_token, 1000 + CHUNK_TOKENS);
    assert_eq!(offset_first_span.largest_span_token_count(), CHUNK_TOKENS);

    let mut prefill_cursor = 0;
    let mut group_end_tokens = Vec::new();
    while let Some(span_plan) = layer_major_span_plan(prefill_cursor, 10_000, CHUNK_TOKENS, None) {
        let single_step_plan = span_plan.limited_to_first_span(prefill_cursor);
        prefill_cursor = single_step_plan.group_end_token;
        group_end_tokens.push(prefill_cursor);
    }
    assert_eq!(group_end_tokens, vec![4096, 8192, 10_000]);
}

#[test]
fn should_bound_layer_major_span_groups_to_workspace_budget_and_progress_through_long_prompt() {
    let qwen4_hidden_bytes_per_token: u64 = 4 * 2_048 * 2;
    let boundary_snapshot_bytes: u64 = 64 * 1_024 * 1_024;
    let prompt_tokens = 142_590;
    let block_tokens = 3_328;
    let one_gib: u64 = 1 << 30;

    // Positive: 142,590-token prompt splits into bounded multi-span groups
    // whose peak buffered workspace stays within the 1 GiB budget.
    let mut cursor = 0_usize;
    let mut group_count = 0_usize;
    while let Some(full_plan) =
        layer_major_span_plan(cursor, prompt_tokens, CHUNK_TOKENS, Some(block_tokens))
    {
        let bounded = full_plan.bounded_to_workspace_budget(
            cursor,
            qwen4_hidden_bytes_per_token,
            boundary_snapshot_bytes,
            one_gib,
        );
        assert!(!bounded.spans.is_empty());
        assert!(
            !bounded
                .spans
                .last()
                .expect("last span")
                .ends_at_inner_boundary,
            "the last span of a truncated group captures from live state, not an inner snapshot"
        );
        assert!(
            bounded.peak_workspace_bytes(qwen4_hidden_bytes_per_token, boundary_snapshot_bytes)
                <= one_gib
        );
        assert!(bounded.group_end_token > cursor);
        cursor = bounded.group_end_token;
        group_count += 1;
    }
    assert_eq!(cursor, prompt_tokens);
    assert!(
        group_count > 1 && group_count < 35,
        "1 GiB budget should pack multiple spans per group instead of 1 or all: groups={group_count}"
    );

    // Boundary: zero budget (resident model) keeps exactly one span per group
    // and still makes forward progress across every token.
    let zero_budget_plan =
        layer_major_span_plan(0, prompt_tokens, CHUNK_TOKENS, Some(block_tokens))
            .expect("long prompt plan")
            .bounded_to_workspace_budget(
                0,
                qwen4_hidden_bytes_per_token,
                boundary_snapshot_bytes,
                0,
            );
    assert_eq!(zero_budget_plan.spans.len(), 1);
    assert!(!zero_budget_plan.spans[0].ends_at_inner_boundary);

    // Negative / degenerate: span_count=0 clamps to 1, oversized span_count keeps all.
    let two_span_plan =
        layer_major_span_plan(0, 4_350, CHUNK_TOKENS, Some(BLOCK_TOKENS)).expect("two spans");
    assert_eq!(
        two_span_plan
            .clone()
            .limited_to_span_count(0, 0)
            .spans
            .len(),
        1
    );
    assert_eq!(
        two_span_plan.clone().limited_to_span_count(0, 99),
        two_span_plan
    );
}

#[test]
fn should_clamp_spans_at_ready_token_frontier_without_premature_partial_tail_stop() {
    // Positive: stopping at an intermediate image frontier (`500 < 2_500`) must
    // run right up to `500` instead of stopping 1 token short at `499`.
    let intermediate_plan =
        layer_major_span_plan_up_to_frontier(0, 2_500, 500, CHUNK_TOKENS, Some(BLOCK_TOKENS), &[])
            .expect("intermediate frontier plan");
    assert_eq!(intermediate_plan.group_end_token, 500);
    assert_eq!(
        intermediate_plan.spans,
        vec![span(0, 500, Vec::new(), false)]
    );

    // Boundary: crossing an `astro_ssd_prompt_cache` block boundary (`1_792`)
    // before the frontier (`2_100 < 2_500`) still captures `1_792` cleanly.
    let block_crossing_plan = layer_major_span_plan_up_to_frontier(
        500,
        2_500,
        2_100,
        CHUNK_TOKENS,
        Some(BLOCK_TOKENS),
        &[],
    )
    .expect("block-crossing frontier plan");
    assert_eq!(block_crossing_plan.group_end_token, 2_100);
    assert_eq!(
        block_crossing_plan.spans,
        vec![span(0, 1_600, vec![1_292], false)]
    );

    // Final frontier (`>= 2_500`) restores normal `prompt_token_count - 1` partial tail capture.
    let final_plan = layer_major_span_plan_up_to_frontier(
        2_100,
        2_500,
        2_500,
        CHUNK_TOKENS,
        Some(BLOCK_TOKENS),
        &[],
    )
    .expect("final frontier plan");
    assert_eq!(final_plan.group_end_token, 2_499);

    // Negative: cursor at or past frontier yields `None`.
    assert_eq!(
        layer_major_span_plan_up_to_frontier(
            500,
            2_500,
            500,
            CHUNK_TOKENS,
            Some(BLOCK_TOKENS),
            &[]
        ),
        None
    );
}

#[test]
fn should_split_single_large_span_for_ane_lookahead_and_leave_multi_span_plans_unchanged() {
    // Positive: single 4,096-token and 4,001-token spans split into two 512-aligned sub-spans.
    let single_4k = layer_major_span_plan(0, 4_096, 4_096, None)
        .expect("single 4k")
        .split_single_span_for_ane_lookahead(0, 512, None);
    assert_eq!(single_4k.group_end_token, 4_096);
    assert_eq!(
        single_4k.spans,
        vec![
            span(0, 2_048, vec![], false),
            span(2_048, 4_096, vec![], false)
        ]
    );

    let single_4001 = layer_major_span_plan(0, 4_001, 4_096, None)
        .expect("single 4001")
        .split_single_span_for_ane_lookahead(0, 512, None);
    assert_eq!(single_4001.group_end_token, 4_001);
    assert_eq!(
        single_4001.spans,
        vec![
            span(0, 2_048, vec![], false),
            span(2_048, 4_001, vec![], false)
        ]
    );

    // Positive with astro_ssd_prompt_cache block boundaries (block = 2,048).
    let with_cache = layer_major_span_plan(0, 4_096, 4_096, Some(2_048))
        .expect("single 4k cached")
        .split_single_span_for_ane_lookahead(0, 512, Some(2_048));
    assert_eq!(
        with_cache.spans,
        vec![
            span(0, 2_048, vec![], true),
            span(2_048, 4_096, vec![], false)
        ]
    );

    // Boundary / Negative: multi-span plan (>= 8K), short span (< 2 * tile), and tile=0 stay untouched.
    let multi_span = layer_major_span_plan(0, 8_192, 4_096, None).expect("multi span");
    assert_eq!(
        multi_span
            .clone()
            .split_single_span_for_ane_lookahead(0, 512, None),
        multi_span
    );
    let short_span = layer_major_span_plan(0, 1_000, 4_096, None).expect("short span");
    assert_eq!(
        short_span
            .clone()
            .split_single_span_for_ane_lookahead(0, 512, None),
        short_span
    );
    assert_eq!(
        short_span
            .clone()
            .split_single_span_for_ane_lookahead(0, 0, None),
        short_span
    );
}
