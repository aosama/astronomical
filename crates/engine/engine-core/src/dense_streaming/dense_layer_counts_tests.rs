//! Kept-layer counts after releases and for a given room: nothing to
//! release, an exact layer, a partial layer, more than is kept, and the
//! leading layers that fit.

use super::{
    kept_layer_count_after_release, leading_layer_count_within, streaming_slot_count_in_use,
};

const LAYER_BYTES: [u64; 4] = [100, 100, 150, 100];

#[test]
fn should_release_trailing_kept_layers_until_required_bytes_are_covered_or_zero_remain() {
    for (kept_count, required_bytes, expected_kept_and_freed) in [
        (4, 0, (4, 0)),
        (4, 1, (3, 100)),
        (4, 100, (3, 100)),
        (4, 101, (2, 250)),
        (2, 10_000, (0, 200)),
        (0, 500, (0, 0)),
    ] {
        assert_eq!(
            kept_layer_count_after_release(&LAYER_BYTES, kept_count, required_bytes),
            expected_kept_and_freed
        );
    }
}

#[test]
fn should_count_fitting_leading_layers_and_active_streaming_slots() {
    for (room_bytes, expected_leading_count) in [(0, 0), (99, 0), (349, 2), (350, 3), (10_000, 4)] {
        assert_eq!(
            leading_layer_count_within(&LAYER_BYTES, room_bytes),
            expected_leading_count
        );
    }
    assert_eq!(leading_layer_count_within(&[], 1_000), 0);

    for (total_layers, kept_layers, slot_capacity, expected_slots_in_use) in
        [(32, 32, 2, 0), (32, 31, 2, 1), (32, 0, 2, 2)]
    {
        assert_eq!(
            streaming_slot_count_in_use(total_layers, kept_layers, slot_capacity),
            expected_slots_in_use
        );
    }
}
