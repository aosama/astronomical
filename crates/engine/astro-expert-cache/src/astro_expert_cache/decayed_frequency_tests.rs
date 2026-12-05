use std::cmp::Ordering;

use super::LayerDecayedFrequency;

#[test]
fn should_evict_stale_frequent_expert_before_recently_reused_expert() {
    let mut tracker = LayerDecayedFrequency::default();
    for _ in 0..4 {
        tracker.record_route_step(&[10]);
    }
    for _ in 0..200 {
        tracker.record_route_step(&[99]);
    }
    tracker.record_route_step(&[20]);
    assert_eq!(
        tracker.compare_eviction_priority(Some(10), 0, Some(20), 1),
        Ordering::Less,
        "an expert idle for 200 steps must decay below a freshly used expert"
    );
}

#[test]
fn should_preserve_ghost_history_when_expert_returns_after_short_absence() {
    let mut tracker = LayerDecayedFrequency::default();
    for _ in 0..5 {
        tracker.record_route_step(&[7]);
    }
    for _ in 0..10 {
        tracker.record_route_step(&[1]);
    }
    tracker.record_route_step(&[7, 8]);
    assert!(
        tracker.current_score(7) > tracker.current_score(8),
        "returning expert should retain decayed ghost frequency above a first-time expert"
    );
}

#[test]
fn should_break_equal_score_ties_by_recency_then_slot_index() {
    let mut tracker = LayerDecayedFrequency::default();
    assert_eq!(tracker.current_score(42), 0.0);
    assert_eq!(tracker.last_used_step(42), 0);
    assert_eq!(
        tracker.compare_eviction_priority(None, 3, Some(42), 1),
        Ordering::Greater,
        "equal zero scores and zero recency fall back to slot index"
    );
    tracker.record_route_step(&[1]);
    tracker.record_route_step(&[2]);
    assert_eq!(
        tracker.compare_eviction_priority(Some(1), 5, Some(2), 1),
        Ordering::Less,
        "older expert decays slightly below more recent expert with same hit count"
    );
}

#[test]
fn should_handle_empty_route_and_unseen_experts_without_panicking() {
    let mut tracker = LayerDecayedFrequency::default();
    tracker.record_route_step(&[]);
    assert_eq!(tracker.current_score(255), 0.0);
    assert_eq!(tracker.last_used_step(255), 0);
    assert_eq!(
        tracker.compare_eviction_priority(Some(255), 0, Some(0), 1),
        Ordering::Less
    );
}
