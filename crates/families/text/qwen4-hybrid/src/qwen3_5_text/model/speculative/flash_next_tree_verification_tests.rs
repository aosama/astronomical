use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;
use text_generation::execution_error::TextExecutionError;

use super::{capture_layer_tap, collect_flash_next_tree_taps};

#[test]
#[file_serial]
fn should_capture_requested_attention_input_and_final_mixer_taps_in_order() {
    let runtime = MlxRuntime::initialize(
        MlxMemoryLimits::new(512 * 1024 * 1024, 512 * 1024 * 1024)
            .expect("test memory limits should be valid"),
    )
    .expect("direct MLX runtime initializes");
    let sample_block_input = runtime
        .array_from_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 2, 2])
        .expect("sample tensor allocates");
    let tap_layer_ids = [0, 19, 3, 19, 40];
    let mut tap_slots = vec![None, None, None, None, None];

    capture_layer_tap(0, &sample_block_input, &tap_layer_ids, &mut tap_slots)
        .expect("layer 0 captures pre-layer tap 0");
    assert!(tap_slots[0].is_some());
    assert!(tap_slots[1..].iter().all(Option::is_none));

    capture_layer_tap(1, &sample_block_input, &tap_layer_ids, &mut tap_slots)
        .expect("unrequested layer 1 should be ignored");
    capture_layer_tap(39, &sample_block_input, &tap_layer_ids, &mut tap_slots)
        .expect("unrequested layer 39 should be ignored");
    capture_layer_tap(41, &sample_block_input, &tap_layer_ids, &mut tap_slots)
        .expect("unrequested layer 41 should be ignored");
    assert!(tap_slots[1..].iter().all(Option::is_none));

    capture_layer_tap(3, &sample_block_input, &tap_layer_ids, &mut tap_slots)
        .expect("layer 3 captures tap 3");
    assert!(tap_slots[2].is_some());

    capture_layer_tap(19, &sample_block_input, &tap_layer_ids, &mut tap_slots)
        .expect("layer 19 captures duplicate tap slots");
    capture_layer_tap(40, &sample_block_input, &tap_layer_ids, &mut tap_slots)
        .expect("final mixer captures tap at layer_count");
    let collected = collect_flash_next_tree_taps(tap_slots).expect("all requested taps captured");
    assert_eq!(collected.len(), 5);
}

#[test]
fn should_fail_when_any_requested_tap_slot_was_never_captured() {
    let missing_tap_result = collect_flash_next_tree_taps(vec![None]);
    assert!(matches!(
        missing_tap_result,
        Err(TextExecutionError::InvalidInput { .. })
    ));
}
