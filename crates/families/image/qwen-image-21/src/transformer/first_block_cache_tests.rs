//! Unit and GPU tests for `FirstBlockResidualCacheConfig` and `FirstBlockResidualCacheState`.

use mlx_bridge::MlxDtype;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};

use super::{FirstBlockResidualCacheConfig, FirstBlockResidualCacheState};

fn shared_test_runtime() -> MlxRuntime {
    let ceiling = 8 * 1024 * 1024 * 1024;
    let limits =
        MlxMemoryLimits::new(ceiling, 256 * 1024 * 1024).expect("valid test memory limits");
    MlxRuntime::initialize_or_adopt_active_limits(limits).expect("MLX test runtime")
}

#[test]
fn should_disable_probing_on_short_schedules_warmup_tail_and_consecutive_cap() {
    let disabled = FirstBlockResidualCacheConfig::disabled();
    assert!(!disabled.is_enabled_for_schedule(40));
    assert!(!disabled.can_probe_step(10, 40, 0, true));

    let served = FirstBlockResidualCacheConfig::default_served();
    assert!(!served.is_enabled_for_schedule(6));
    assert!(served.is_enabled_for_schedule(40));

    let balanced = FirstBlockResidualCacheConfig::balanced(0.06);
    assert!(!balanced.is_enabled_for_schedule(6));
    assert!(!balanced.is_enabled_for_schedule(7));
    assert!(balanced.is_enabled_for_schedule(8));

    assert!(!balanced.can_probe_step(3, 40, 0, true));
    assert!(balanced.can_probe_step(4, 40, 0, true));
    assert!(!balanced.can_probe_step(4, 40, 0, false));
    assert!(!balanced.can_probe_step(10, 40, 3, true));
    assert!(balanced.can_probe_step(36, 40, 0, true));
    assert!(!balanced.can_probe_step(37, 40, 0, true));
}

#[test]
#[serial_test::file_serial]
fn should_hit_on_small_block0_drift_and_miss_when_drift_exceeds_threshold() {
    let runtime = shared_test_runtime();
    let mut cache = FirstBlockResidualCacheState::new(
        FirstBlockResidualCacheConfig {
            relative_l1_threshold: 0.05,
            warmup_steps: 2,
            tail_steps: 2,
            max_consecutive_cached_steps: 2,
            taylor_extrapolation_damping: 0.5,
        },
        10,
    );

    let h0 = runtime
        .array_from_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 2, 2])
        .unwrap();
    let h1_anchor = runtime
        .array_from_f32(&[2.0, 4.0, 6.0, 8.0], &[1, 2, 2])
        .unwrap();
    let h32_anchor = runtime
        .array_from_f32(&[12.0, 14.0, 16.0, 18.0], &[1, 2, 2])
        .unwrap();
    let delta0 = runtime.subtract(&h1_anchor, &h0).unwrap();
    let pending = FirstBlockResidualCacheState::build_pending_anchor(
        &runtime,
        delta0,
        &h1_anchor,
        &h32_anchor,
        0.8,
    )
    .unwrap();
    runtime
        .evaluate_arrays(&[
            &pending.block0_delta,
            &pending.block0_mean_l1_scalar,
            &pending.trunk_residual,
        ])
        .unwrap();
    cache.commit_full_step(Some(pending)).unwrap();

    // Small 2% drift on Block 0 (`<= 5%` threshold) -> cache hit!
    let h1_small_drift = runtime
        .array_from_f32(&[2.02, 4.04, 6.06, 8.08], &[1, 2, 2])
        .unwrap();
    let modulated_dummy = runtime.astype(&h1_small_drift, MlxDtype::Float32).unwrap();
    let (hit_hidden, _) = cache
        .probe_block0_and_try_reuse(&runtime, &h0, &h1_small_drift, &modulated_dummy, 0.75)
        .unwrap();
    let approx = hit_hidden.expect("2% Block-0 drift should hit trunk cache");
    let approx_vals = approx.to_vec_f32().unwrap();
    assert!((approx_vals[0] - 12.02).abs() < 1e-4);
    assert_eq!(cache.telemetry().cached_trunk_steps, 1);

    // Large 30% drift on Block 0 (`> 5%` threshold) -> cache miss!
    let h1_large_drift = runtime
        .array_from_f32(&[2.5, 5.0, 7.5, 10.0], &[1, 2, 2])
        .unwrap();
    let (miss_hidden, _) = cache
        .probe_block0_and_try_reuse(&runtime, &h0, &h1_large_drift, &modulated_dummy, 0.70)
        .unwrap();
    assert!(miss_hidden.is_none());
    assert_eq!(cache.telemetry().miss_after_probe_steps, 1);
}
