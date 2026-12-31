use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use super::load_layer_slots_parallel;

#[derive(Debug)]
struct TrackedLayerHandle {
    layer_index: usize,
    live_handle_count: Arc<AtomicUsize>,
}

impl TrackedLayerHandle {
    fn open(layer_index: usize, live_handle_count: Arc<AtomicUsize>) -> Self {
        live_handle_count.fetch_add(1, Ordering::SeqCst);
        Self {
            layer_index,
            live_handle_count,
        }
    }
}

impl Drop for TrackedLayerHandle {
    fn drop(&mut self) {
        self.live_handle_count.fetch_sub(1, Ordering::SeqCst);
    }
}

#[test]
fn should_populate_every_slot_in_exact_index_order_with_monotonic_progress() {
    let live_handle_count = Arc::new(AtomicUsize::new(0));
    let mut layer_slots: Vec<Option<TrackedLayerHandle>> =
        std::iter::repeat_with(|| None).take(16).collect();
    let mut observed_progress = Vec::new();

    load_layer_slots_parallel(
        &mut layer_slots,
        4,
        |layer_index| {
            // Stagger durations so out-of-order worker completion exercises
            // index placement and monotonic caller-thread progress ticks.
            let sleep_ms = u64::try_from((16 - layer_index) % 5).unwrap_or(0);
            std::thread::sleep(Duration::from_millis(sleep_ms));
            Ok::<_, String>(TrackedLayerHandle::open(
                layer_index,
                Arc::clone(&live_handle_count),
            ))
        },
        |completed, total| observed_progress.push((completed, total)),
    )
    .expect("parallel load should succeed");

    assert_eq!(live_handle_count.load(Ordering::SeqCst), 16);
    for (expected_index, slot) in layer_slots.iter().enumerate() {
        let handle = slot.as_ref().expect("slot should be populated");
        assert_eq!(handle.layer_index, expected_index);
    }
    let expected_progress: Vec<(usize, usize)> = (1..=16).map(|step| (step, 16)).collect();
    assert_eq!(observed_progress, expected_progress);

    drop(layer_slots);
    assert_eq!(live_handle_count.load(Ordering::SeqCst), 0);
}

#[test]
fn should_skip_already_loaded_slots_and_handle_empty_and_zero_concurrency_boundaries() {
    let mut empty_slots: Vec<Option<usize>> = Vec::new();
    let mut empty_ticks = 0usize;
    load_layer_slots_parallel(
        &mut empty_slots,
        4,
        Ok::<_, ()>,
        |_, _| empty_ticks += 1,
    )
    .expect("empty slot slice should be a no-op");
    assert_eq!(empty_ticks, 0);

    let mut partially_loaded = vec![Some(100), None, Some(102), None];
    let mut progress_ticks = Vec::new();
    load_layer_slots_parallel(
        &mut partially_loaded,
        0,
        Ok::<_, ()>,
        |completed, total| progress_ticks.push((completed, total)),
    )
    .expect("zero concurrency should clamp to sequential");
    assert_eq!(partially_loaded, vec![Some(100), Some(1), Some(102), Some(3)]);
    assert_eq!(progress_ticks, vec![(3, 4), (4, 4)]);
}

#[test]
fn should_drop_all_newly_loaded_handles_when_parallel_or_sequential_load_fails() {
    let live_handle_count = Arc::new(AtomicUsize::new(0));
    let mut parallel_slots: Vec<Option<TrackedLayerHandle>> =
        std::iter::repeat_with(|| None).take(12).collect();
    parallel_slots[0] = Some(TrackedLayerHandle::open(0, Arc::clone(&live_handle_count)));

    let parallel_outcome = load_layer_slots_parallel(
        &mut parallel_slots,
        4,
        |layer_index| {
            if layer_index == 5 {
                return Err("synthetic parallel load failure");
            }
            std::thread::sleep(Duration::from_millis(2));
            Ok(TrackedLayerHandle::open(
                layer_index,
                Arc::clone(&live_handle_count),
            ))
        },
        |_, _| {},
    );
    assert_eq!(parallel_outcome, Err("synthetic parallel load failure"));
    // Only the pre-existing slot 0 should remain alive; all newly loaded
    // handles must have been dropped cleanly with zero leaks.
    assert_eq!(live_handle_count.load(Ordering::SeqCst), 1);
    assert!(parallel_slots[0].is_some());
    assert!(parallel_slots[1..].iter().all(Option::is_none));

    let sequential_outcome = load_layer_slots_parallel(
        &mut parallel_slots,
        1,
        |layer_index| {
            if layer_index == 3 {
                return Err("synthetic sequential load failure");
            }
            Ok(TrackedLayerHandle::open(
                layer_index,
                Arc::clone(&live_handle_count),
            ))
        },
        |_, _| {},
    );
    assert_eq!(sequential_outcome, Err("synthetic sequential load failure"));
    assert_eq!(live_handle_count.load(Ordering::SeqCst), 1);
    assert!(parallel_slots[1..].iter().all(Option::is_none));
}
