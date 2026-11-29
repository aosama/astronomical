use model_primitives::synthetic_weights_test_support::initialize_test_runtime;
use serial_test::file_serial;

use super::key_positions;

#[test]
#[file_serial]
fn should_number_keys_oldest_first_after_a_prompt_chunk() {
    let runtime = initialize_test_runtime();
    let positions = key_positions(&runtime, 10, 4, None).expect("positions build");
    assert_eq!(
        positions.to_vec_f32().expect("readable"),
        vec![6.0, 7.0, 8.0, 9.0]
    );
}

#[test]
#[file_serial]
fn should_place_the_newest_key_before_the_write_slot_of_a_rotated_window() {
    let runtime = initialize_test_runtime();
    // A full four-key window whose next write goes to slot 2: slot 1 was
    // written last, so it holds the newest position.
    let rotated = key_positions(&runtime, 10, 4, Some(2)).expect("positions build");
    assert_eq!(
        rotated.to_vec_f32().expect("readable"),
        vec![8.0, 9.0, 6.0, 7.0]
    );
    // Before the window fills, the write slot equals the key count and the
    // slab is still oldest first.
    let growing = key_positions(&runtime, 3, 3, Some(3)).expect("positions build");
    assert_eq!(growing.to_vec_f32().expect("readable"), vec![0.0, 1.0, 2.0]);
}
