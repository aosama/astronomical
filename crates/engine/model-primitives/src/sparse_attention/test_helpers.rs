//! Shared deterministic tensor and runtime helpers for sparse attention GPU tests.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};

pub(super) fn test_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(1024 * 1024 * 1024, 256 * 1024 * 1024)
            .expect("test memory limits are valid"),
    )
    .expect("direct MLX runtime initializes")
}

pub(super) fn deterministic_values(element_count: usize, phase_salt: f32) -> Vec<f32> {
    let mut values = Vec::with_capacity(element_count);
    for element_index in 0..element_count {
        let phase = (element_index as f32) * 0.113 + phase_salt;
        values.push(phase.sin() * 0.65 + (phase * 0.43).cos() * 0.30);
    }
    values
}

pub(super) fn cast_deterministic_array(
    runtime: &MlxRuntime,
    shape: &[i32],
    phase_salt: f32,
    dtype: MlxDtype,
) -> (MlxArray, Vec<f32>) {
    let element_count: usize = shape.iter().map(|&dim| dim as usize).product();
    let host_f32 = deterministic_values(element_count, phase_salt);
    let typed_array = runtime
        .astype(
            &runtime
                .array_from_f32(&host_f32, shape)
                .expect("create f32 tensor"),
            dtype,
        )
        .expect("cast tensor");
    let roundtrip_f32 = runtime
        .array_to_vec_f32(
            &runtime
                .astype(&typed_array, MlxDtype::Float32)
                .expect("cast roundtrip f32"),
        )
        .expect("read roundtrip host");
    (typed_array, roundtrip_f32)
}

pub(super) fn max_abs_diff(actual_values: &[f32], expected_values: &[f32]) -> f32 {
    let mut max_diff = 0.0_f32;
    for (&actual_value, &expected_value) in actual_values.iter().zip(expected_values.iter()) {
        let abs_diff = (actual_value - expected_value).abs();
        if abs_diff > max_diff {
            max_diff = abs_diff;
        }
    }
    max_diff
}
