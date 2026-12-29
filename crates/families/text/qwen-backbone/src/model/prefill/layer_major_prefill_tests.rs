//! Span tiling for layer-major prefill: spans must start at zero, follow one
//! another without gaps or overlaps, never be empty, and cover every token.
//! Only the span that ends a prompt records its expert routes boosted.

use super::{
    LayerMajorSpan, LayerPass, even_layer_major_spans, span_demand_weight,
    validate_layer_major_spans,
};

fn span(start_token: usize, end_token: usize) -> LayerMajorSpan {
    LayerMajorSpan {
        start_token,
        end_token,
        interior_boundary_tokens: Vec::new(),
        ends_at_inner_boundary: false,
    }
}

fn layer_pass(starting_position_tokens: u32, last_span_ends_the_prompt: bool) -> LayerPass {
    LayerPass {
        layer_index: 0,
        starting_position_tokens,
        last_span_ends_the_prompt,
    }
}

#[test]
fn should_validate_contiguous_non_empty_span_tilings_and_reject_malformed_layouts() {
    assert!(
        validate_layer_major_spans(4350, &[span(0, 1792), span(1792, 4349), span(4349, 4350)])
            .is_ok()
    );
    assert!(validate_layer_major_spans(10, &[span(0, 10)]).is_ok());

    for (total_tokens, invalid_spans) in [
        (0, &[][..]),
        (20, &[span(0, 10), span(11, 20)][..]),
        (20, &[span(0, 10), span(9, 20)][..]),
        (10, &[span(0, 10), span(10, 10)][..]),
        (20, &[span(0, 10), span(10, 19)][..]),
        (10, &[span(1, 10)][..]),
    ] {
        assert!(validate_layer_major_spans(total_tokens, invalid_spans).is_err());
    }
}

#[test]
fn should_tile_prompts_into_even_layer_major_spans_including_short_and_empty_boundaries() {
    let multi_spans = even_layer_major_spans(1000, 256);
    assert_eq!(multi_spans.len(), 4);
    assert_eq!(
        multi_spans
            .last()
            .map(|last_span| (last_span.start_token, last_span.end_token)),
        Some((768, 1000))
    );
    assert!(validate_layer_major_spans(1000, &multi_spans).is_ok());

    assert_eq!(even_layer_major_spans(100, 256).len(), 1);
    assert!(even_layer_major_spans(0, 256).is_empty());
}

#[test]
fn should_boost_demand_weight_only_for_the_terminal_span_of_a_multi_span_or_restored_prompt() {
    for (pass, active_span, is_last_span, expected_weight) in [
        (layer_pass(0, true), span(8_192, 10_240), true, 4),
        (layer_pass(4_096, true), span(4_096, 6_144), true, 4),
        (layer_pass(0, true), span(0, 4_096), false, 1),
        (layer_pass(0, false), span(8_192, 10_240), true, 1),
        (layer_pass(0, true), span(0, 900), true, 1),
    ] {
        assert_eq!(
            span_demand_weight(pass, &active_span, is_last_span),
            expected_weight
        );
    }
}
