use model_primitives::synthetic_weights_test_support::initialize_test_runtime;
use serial_test::file_serial;

use super::{reclaim_mlx_buffer_cache, reclaimed_pass_count};
use crate::decision_models::training::gpu_math::GpuMath;

#[test]
#[file_serial]
fn should_reclaim_mlx_buffer_cache_at_threshold_track_passes_and_skip_below_threshold() {
    let runtime = initialize_test_runtime();
    // Positive: any `mlx_buffer_cache`, even an empty one, reaches a zero threshold.
    assert!(matches!(
        runtime.reclaim_mlx_buffer_cache_if_above_threshold(0),
        Ok(true)
    ));

    // Boundary: reclaimed pass count is monotonic across reclaim calls.
    let count_before = reclaimed_pass_count();
    reclaim_mlx_buffer_cache(GpuMath { runtime: &runtime }).unwrap();
    assert!(reclaimed_pass_count() >= count_before);

    // Negative: threshold above `mlx_buffer_cache` footprint skips clearing.
    assert!(matches!(
        runtime.reclaim_mlx_buffer_cache_if_above_threshold(usize::MAX),
        Ok(false)
    ));
}
