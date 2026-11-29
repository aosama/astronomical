use model_primitives::synthetic_weights_test_support::initialize_test_runtime;
use serial_test::file_serial;

use super::log_position_scale;
use crate::pack::AttentionShape;

fn shape_with_floor(log_scaling_floor_tokens: f32) -> AttentionShape {
    AttentionShape {
        query_head_count: 2,
        key_value_head_count: 1,
        head_dimension: 4,
        sliding_window_tokens: 8,
        query_key_clip_threshold: 4.0,
        relative_clip_threshold: 4.0,
        log_scaling_alpha: 0.5,
        log_scaling_floor_tokens,
    }
}

#[test]
#[file_serial]
fn should_leave_queries_unscaled_up_to_the_floor_and_grow_them_after_it() {
    let runtime = initialize_test_runtime();
    // Positions 2, 3, 4 and 5 with a floor of 4: positions 2 and 3 are at or
    // under the floor (position + 1 <= 4), the next two are past it.
    let scale = log_position_scale(&runtime, 2, 4, &shape_with_floor(4.0))
        .expect("the scale builds")
        .to_vec_f32()
        .expect("readable");
    assert_eq!(scale[0], 1.0);
    assert_eq!(scale[1], 1.0);
    assert!((scale[2] - (1.0 + 0.5 * (5.0_f32 / 4.0).ln())).abs() < 1e-6);
    assert!((scale[3] - (1.0 + 0.5 * (6.0_f32 / 4.0).ln())).abs() < 1e-6);
}

#[test]
#[file_serial]
fn should_scale_by_absolute_position_not_by_place_in_the_chunk() {
    let runtime = initialize_test_runtime();
    let shape = shape_with_floor(4.0);
    let whole = log_position_scale(&runtime, 0, 8, &shape)
        .expect("the scale builds")
        .to_vec_f32()
        .expect("readable");
    let later_chunk = log_position_scale(&runtime, 5, 3, &shape)
        .expect("the scale builds")
        .to_vec_f32()
        .expect("readable");
    assert_eq!(later_chunk, whole[5..8]);
}
