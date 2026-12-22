use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Duration;

use engine_core::memory::VmPressureLevel;
use tokio::time::Instant;

use super::{
    AgxResidencyKeepAliveConfig, AgxResidencyKeepAliveState, DEFAULT_AGX_KEEP_ALIVE_PULSE_INTERVAL,
    DEFAULT_AGX_KEEP_ALIVE_WINDOW, KeepAliveWaitPlan,
};

fn pressure_from_code(code: u8) -> VmPressureLevel {
    match code {
        0 => VmPressureLevel::Normal,
        1 => VmPressureLevel::Warning,
        _ => VmPressureLevel::Critical,
    }
}

#[tokio::test(start_paused = true)]
async fn should_pulse_within_window_and_stop_at_idle_timeout() {
    let pressure_code = Arc::new(AtomicU8::new(0));
    let reader_code = Arc::clone(&pressure_code);
    let mut state = AgxResidencyKeepAliveState::new(AgxResidencyKeepAliveConfig::default())
        .with_pressure_reader(move || pressure_from_code(reader_code.load(Ordering::Relaxed)));

    // Negative: before any request runs, an idle worker never wakes.
    assert_eq!(
        state.plan_next_wait(Instant::now(), true),
        KeepAliveWaitPlan::Stop
    );

    let start = Instant::now();
    state.record_activity(start);
    assert_eq!(
        state.plan_next_wait(start, true),
        KeepAliveWaitPlan::PulseAfter(DEFAULT_AGX_KEEP_ALIVE_PULSE_INTERVAL)
    );
    assert!(state.should_emit_pulse_now(start + Duration::from_secs(10), true));

    // Boundary: remaining time shorter than pulse_interval clamps the wait.
    let near_end = start + DEFAULT_AGX_KEEP_ALIVE_WINDOW - Duration::from_millis(200);
    assert_eq!(
        state.plan_next_wait(near_end, true),
        KeepAliveWaitPlan::PulseAfter(Duration::from_millis(200))
    );

    // Boundary: at or past the 120s idle timeout, keep-alive halts immediately.
    let at_timeout = start + DEFAULT_AGX_KEEP_ALIVE_WINDOW;
    assert_eq!(
        state.plan_next_wait(at_timeout, true),
        KeepAliveWaitPlan::Stop
    );
    assert!(!state.should_emit_pulse_now(at_timeout, true));
}

#[tokio::test(start_paused = true)]
async fn should_halt_immediately_on_warning_or_critical_vm_pressure_and_resume_after_new_activity()
{
    let pressure_code = Arc::new(AtomicU8::new(0));
    let reader_code = Arc::clone(&pressure_code);
    let mut state = AgxResidencyKeepAliveState::new(AgxResidencyKeepAliveConfig::default())
        .with_pressure_reader(move || pressure_from_code(reader_code.load(Ordering::Relaxed)));

    let start = Instant::now();
    state.record_activity(start);
    assert!(state.should_emit_pulse_now(start + Duration::from_millis(750), true));

    // Warning pressure halts keep-alive immediately without waiting for timeout.
    pressure_code.store(1, Ordering::Relaxed);
    assert!(!state.should_emit_pulse_now(start + Duration::from_millis(1_500), true));
    assert!(state.has_halted_for_pressure());
    assert_eq!(
        state.plan_next_wait(start + Duration::from_millis(1_500), true),
        KeepAliveWaitPlan::Stop
    );

    // Critical pressure after fresh activity also halts immediately.
    pressure_code.store(2, Ordering::Relaxed);
    state.record_activity(start + Duration::from_secs(5));
    assert_eq!(
        state.plan_next_wait(start + Duration::from_secs(5), true),
        KeepAliveWaitPlan::Stop
    );
    assert!(state.has_halted_for_pressure());

    // Returning to Normal pressure and serving a new reply re-arms the window.
    pressure_code.store(0, Ordering::Relaxed);
    state.record_activity(start + Duration::from_secs(10));
    assert!(!state.has_halted_for_pressure());
    assert_eq!(
        state.plan_next_wait(start + Duration::from_secs(10), true),
        KeepAliveWaitPlan::PulseAfter(DEFAULT_AGX_KEEP_ALIVE_PULSE_INTERVAL)
    );
}

#[tokio::test(start_paused = true)]
async fn should_never_pulse_when_disabled_or_when_no_autoregressive_model_is_loaded() {
    let start = Instant::now();
    let mut disabled = AgxResidencyKeepAliveState::new(AgxResidencyKeepAliveConfig::disabled())
        .with_pressure_reader(|| VmPressureLevel::Normal);
    disabled.record_activity(start);
    assert_eq!(
        disabled.plan_next_wait(start, true),
        KeepAliveWaitPlan::Stop
    );

    let mut unloaded = AgxResidencyKeepAliveState::new(AgxResidencyKeepAliveConfig::default())
        .with_pressure_reader(|| VmPressureLevel::Normal);
    unloaded.record_activity(start);
    assert_eq!(
        unloaded.plan_next_wait(start, false),
        KeepAliveWaitPlan::Stop
    );

    // Zero window or zero cadence also never spin.
    let mut zero_cadence = AgxResidencyKeepAliveState::new(AgxResidencyKeepAliveConfig {
        is_enabled: true,
        active_window: DEFAULT_AGX_KEEP_ALIVE_WINDOW,
        pulse_interval: Duration::ZERO,
    })
    .with_pressure_reader(|| VmPressureLevel::Normal);
    zero_cadence.record_activity(start);
    assert_eq!(
        zero_cadence.plan_next_wait(start, true),
        KeepAliveWaitPlan::Stop
    );

    let mut zero_window = AgxResidencyKeepAliveState::new(AgxResidencyKeepAliveConfig {
        is_enabled: true,
        active_window: Duration::ZERO,
        pulse_interval: DEFAULT_AGX_KEEP_ALIVE_PULSE_INTERVAL,
    })
    .with_pressure_reader(|| VmPressureLevel::Normal);
    zero_window.record_activity(start);
    assert_eq!(
        zero_window.plan_next_wait(start, true),
        KeepAliveWaitPlan::Stop
    );

    // Clearing (on model swap/unload) and disabling via set_config disarm active windows.
    let mut cleared = AgxResidencyKeepAliveState::new(AgxResidencyKeepAliveConfig::default())
        .with_pressure_reader(|| VmPressureLevel::Normal);
    cleared.record_activity(start);
    assert!(cleared.should_emit_pulse_now(start, true));
    cleared.clear();
    assert_eq!(cleared.plan_next_wait(start, true), KeepAliveWaitPlan::Stop);

    cleared.record_activity(start);
    cleared.set_config(AgxResidencyKeepAliveConfig::disabled());
    assert_eq!(cleared.plan_next_wait(start, true), KeepAliveWaitPlan::Stop);
}
