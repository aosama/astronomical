use crate::qwen3_5_text::model::prefill_complete_layer_prefetch::{
    next_prefill_prefetch_layer_index, prefill_chunk_routes_complete_layer,
};

#[test]
fn should_treat_a_full_prefill_chunk_as_routing_every_expert() {
    assert!(prefill_chunk_routes_complete_layer(2_048, 8, 256));
}

#[test]
fn should_require_exactly_eight_assignments_per_expert_at_the_boundary() {
    assert!(prefill_chunk_routes_complete_layer(256, 8, 256));
    assert!(!prefill_chunk_routes_complete_layer(255, 8, 256));
}

#[test]
fn should_never_prefetch_for_a_decode_token_or_an_invalid_shape() {
    assert!(!prefill_chunk_routes_complete_layer(1, 2_048, 256));
    assert!(!prefill_chunk_routes_complete_layer(0, 8, 256));
    assert!(!prefill_chunk_routes_complete_layer(-4, 8, 256));
    assert!(!prefill_chunk_routes_complete_layer(2_048, 8, 0));
}

#[test]
fn should_pick_the_nearest_later_candidate_layer() {
    let streamed_layers = [3_usize, 7, 9];
    assert_eq!(
        next_prefill_prefetch_layer_index(3, 10, |layer_index| streamed_layers
            .contains(&layer_index)),
        Some(7)
    );
    assert_eq!(
        next_prefill_prefetch_layer_index(0, 10, |layer_index| streamed_layers
            .contains(&layer_index)),
        Some(3)
    );
}

#[test]
fn should_find_no_candidate_after_the_last_layer_or_when_none_stream() {
    assert_eq!(next_prefill_prefetch_layer_index(9, 10, |_| true), None);
    assert_eq!(
        next_prefill_prefetch_layer_index(usize::MAX, 10, |_| true),
        None
    );
    assert_eq!(next_prefill_prefetch_layer_index(0, 10, |_| false), None);
}
