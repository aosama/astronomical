//! Beside-source unit tests for the MLX buffer-cache reclaim threshold policy.
//!
//! The threshold boundary (exactly-at-threshold counts as reclaimable) is the
//! contract the prefill cadence depends on; these tests pin it so a future
//! refactor of the comparison cannot quietly change the reclamation
//! behavior.

use crate::mlx_runtime_types::{
    MLX_BUFFER_CACHE_RECLAIM_THRESHOLD_BYTES, mlx_buffer_cache_exceeds_reclaim_threshold,
};

#[test]
fn should_leave_small_mlx_buffer_cache_pooled_after_a_prefill_chunk() {
    assert!(!mlx_buffer_cache_exceeds_reclaim_threshold(
        MLX_BUFFER_CACHE_RECLAIM_THRESHOLD_BYTES - 1,
        MLX_BUFFER_CACHE_RECLAIM_THRESHOLD_BYTES,
    ));
}

#[test]
fn should_reclaim_mlx_buffer_cache_at_the_policy_threshold() {
    assert!(mlx_buffer_cache_exceeds_reclaim_threshold(
        MLX_BUFFER_CACHE_RECLAIM_THRESHOLD_BYTES,
        MLX_BUFFER_CACHE_RECLAIM_THRESHOLD_BYTES,
    ));
}

mod live_runtime_admission {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::mlx_runtime::memory_policy::{
        ProcessMemoryPolicy, admit_or_adopt_active_runtime_memory_limits,
        admit_runtime_memory_limits, release_runtime_from,
    };
    use crate::{MlxMemoryLimits, MlxRuntimeError};

    // One counter per test that counts native installs, so parallel tests
    // never share one.
    static NATIVE_INSTALLS_FOR_IDENTICAL: AtomicUsize = AtomicUsize::new(0);

    fn accept_native_install(_memory_limits: MlxMemoryLimits) -> Result<(), MlxRuntimeError> {
        Ok(())
    }

    fn count_identical_install(_memory_limits: MlxMemoryLimits) -> Result<(), MlxRuntimeError> {
        NATIVE_INSTALLS_FOR_IDENTICAL.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn refuse_native_install(_memory_limits: MlxMemoryLimits) -> Result<(), MlxRuntimeError> {
        Err(MlxRuntimeError::InvalidMemoryLimits {
            description: "scripted native refusal",
        })
    }

    fn limits(active_memory_limit_gigabytes: usize) -> MlxMemoryLimits {
        let limit_bytes = active_memory_limit_gigabytes << 30;
        MlxMemoryLimits::new(limit_bytes, limit_bytes).expect("positive limits should be valid")
    }

    fn policy(
        installed_limits: Option<MlxMemoryLimits>,
        live_runtime_count: usize,
    ) -> Mutex<ProcessMemoryPolicy> {
        Mutex::new(ProcessMemoryPolicy {
            installed_limits,
            live_runtime_count,
        })
    }

    #[test]
    fn should_install_new_limits_once_every_runtime_is_gone() {
        // The 8 GB a dropped engine left behind gives way to the 32 GB the
        // next engine starts at (#1906).
        let process_policy = policy(Some(limits(8)), 0);
        admit_runtime_memory_limits(&process_policy, limits(32), accept_native_install)
            .expect("no live runtime depends on the old limits");
        assert_eq!(
            *process_policy.lock().unwrap(),
            ProcessMemoryPolicy {
                installed_limits: Some(limits(32)),
                live_runtime_count: 1,
            }
        );
    }

    #[test]
    fn should_refuse_different_limits_beside_a_live_runtime() {
        let process_policy = policy(Some(limits(8)), 1);
        assert!(matches!(
            admit_runtime_memory_limits(&process_policy, limits(32), accept_native_install),
            Err(MlxRuntimeError::RuntimeAlreadyConfigured { .. })
        ));
        assert_eq!(
            *process_policy.lock().unwrap(),
            ProcessMemoryPolicy {
                installed_limits: Some(limits(8)),
                live_runtime_count: 1,
            }
        );
    }

    #[test]
    fn should_share_identical_limits_without_a_second_native_install() {
        let process_policy = policy(Some(limits(16)), 1);
        admit_runtime_memory_limits(&process_policy, limits(16), count_identical_install)
            .expect("identical limits are shared");
        assert_eq!(process_policy.lock().unwrap().live_runtime_count, 2);
        assert_eq!(NATIVE_INSTALLS_FOR_IDENTICAL.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn should_leave_the_policy_untouched_when_the_native_install_fails() {
        let process_policy = policy(None, 0);
        assert!(
            admit_runtime_memory_limits(&process_policy, limits(16), refuse_native_install)
                .is_err()
        );
        assert_eq!(
            *process_policy.lock().unwrap(),
            ProcessMemoryPolicy::UNCONFIGURED
        );
    }

    #[test]
    fn should_count_releases_down_to_zero_and_never_below() {
        let process_policy = policy(Some(limits(16)), 2);
        release_runtime_from(&process_policy);
        assert_eq!(process_policy.lock().unwrap().live_runtime_count, 1);
        release_runtime_from(&process_policy);
        release_runtime_from(&process_policy);
        assert_eq!(
            process_policy.lock().unwrap().live_runtime_count,
            0,
            "a stray release must not wrap the count"
        );
        admit_runtime_memory_limits(&process_policy, limits(32), accept_native_install)
            .expect("after the last release new limits install");
    }

    #[test]
    fn should_adopt_active_limits_for_coresident_helper_without_reapplying() {
        let active_limits = MlxMemoryLimits::new(24 << 30, 2 << 30).expect("valid active limits");
        let process_policy = policy(Some(active_limits), 1);

        let adopted_first = admit_or_adopt_active_runtime_memory_limits(
            &process_policy,
            limits(32),
            refuse_native_install,
        )
        .expect(
            "first coresident helper should adopt active limits without touching native controls",
        );
        let adopted_second = admit_or_adopt_active_runtime_memory_limits(
            &process_policy,
            limits(16),
            refuse_native_install,
        )
        .expect("second coresident helper should also adopt active limits");

        assert_eq!(adopted_first, active_limits);
        assert_eq!(adopted_second, active_limits);
        assert_eq!(
            *process_policy.lock().unwrap(),
            ProcessMemoryPolicy {
                installed_limits: Some(active_limits),
                live_runtime_count: 3,
            }
        );

        // Releasing all three live runtimes returns count to zero so a fresh
        // standalone runtime can later install new limits.
        release_runtime_from(&process_policy);
        release_runtime_from(&process_policy);
        release_runtime_from(&process_policy);
        let reinstalled = admit_or_adopt_active_runtime_memory_limits(
            &process_policy,
            limits(64),
            accept_native_install,
        )
        .expect("after all runtimes drop, fallback limits should install");
        assert_eq!(reinstalled, limits(64));
    }

    #[test]
    fn should_install_fallback_limits_when_policy_is_unconfigured_or_idle() {
        let unconfigured_policy = policy(None, 0);
        let first_limits = admit_or_adopt_active_runtime_memory_limits(
            &unconfigured_policy,
            limits(16),
            accept_native_install,
        )
        .expect("fresh unconfigured policy should install fallback limits");
        assert_eq!(first_limits, limits(16));

        let idle_policy = policy(Some(limits(8)), 0);
        let installed_limits = admit_or_adopt_active_runtime_memory_limits(
            &idle_policy,
            limits(32),
            accept_native_install,
        )
        .expect("standalone helper should install its own fallback limits");

        assert_eq!(installed_limits, limits(32));
        assert_eq!(
            *idle_policy.lock().unwrap(),
            ProcessMemoryPolicy {
                installed_limits: Some(limits(32)),
                live_runtime_count: 1,
            }
        );
    }

    #[test]
    fn should_leave_policy_unchanged_when_standalone_fallback_install_fails() {
        let process_policy = policy(None, 0);

        assert!(
            admit_or_adopt_active_runtime_memory_limits(
                &process_policy,
                limits(16),
                refuse_native_install,
            )
            .is_err()
        );
        assert_eq!(
            *process_policy.lock().unwrap(),
            ProcessMemoryPolicy::UNCONFIGURED
        );
    }
}
