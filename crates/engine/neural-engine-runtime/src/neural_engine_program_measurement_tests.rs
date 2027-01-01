use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use super::{
    FinishedMeasurement, MeasurableProgram, MeasurementAction, MeasurementOutcome,
    ProgramMeasurement, ProgramsToMeasure, WiredMemorySource, action_after_measurement,
    measure_until_settled_with_clock,
};

const VIRTUAL_TICK: Duration = Duration::from_millis(20);
const SHORT_LIMIT: Duration = Duration::from_millis(40);
/// Past the settling window, for the journeys that reach a settled reading.
const LONG_LIMIT: Duration = Duration::from_secs(10);
const GIBIBYTE: u64 = 1024 * 1024 * 1024;

/// Deterministic elapsed clock that advances by a fixed step per observation.
struct SteppingClock {
    elapsed: Duration,
    step: Duration,
}

impl SteppingClock {
    const fn new(step: Duration) -> Self {
        Self {
            elapsed: Duration::ZERO,
            step,
        }
    }

    fn advance(&mut self) -> Duration {
        self.elapsed += self.step;
        self.elapsed
    }
}

/// Sleeps like a real program would, so a settling window passes in a few cycles.
struct FakeProgram {
    runs_before_failing: Option<u32>,
    run_duration: Duration,
}

impl FakeProgram {
    const fn healthy(run_duration: Duration) -> Self {
        Self {
            runs_before_failing: None,
            run_duration,
        }
    }

    const fn failing_after(run_count: u32) -> Self {
        Self {
            runs_before_failing: Some(run_count),
            run_duration: Duration::ZERO,
        }
    }
}

impl MeasurableProgram for FakeProgram {
    fn run_once(&mut self) -> bool {
        std::thread::sleep(self.run_duration);
        match &mut self.runs_before_failing {
            Some(0) => false,
            Some(remaining_runs) => {
                *remaining_runs -= 1;
                true
            }
            None => true,
        }
    }
}

/// Reads `before` once, then `after` from then on.
struct ScriptedWiredMemory {
    next_reading: u64,
    after: u64,
}

impl ScriptedWiredMemory {
    const fn reading(before: u64, after: u64) -> Self {
        Self {
            next_reading: before,
            after,
        }
    }
}

impl WiredMemorySource for ScriptedWiredMemory {
    fn wired_bytes(&mut self) -> u64 {
        std::mem::replace(&mut self.next_reading, self.after)
    }
}

/// Grows on every reading, like a Mac too busy to settle.
struct RisingWiredMemory {
    next_reading: u64,
}

impl WiredMemorySource for RisingWiredMemory {
    fn wired_bytes(&mut self) -> u64 {
        self.next_reading += GIBIBYTE;
        self.next_reading
    }
}

struct CancelsWhileRunning {
    should_cancel: Arc<AtomicBool>,
}

impl MeasurableProgram for CancelsWhileRunning {
    fn run_once(&mut self) -> bool {
        self.should_cancel.store(true, Ordering::Relaxed);
        true
    }
}

struct PanickingProgram;

impl MeasurableProgram for PanickingProgram {
    fn run_once(&mut self) -> bool {
        panic!("a program that takes its thread down");
    }
}

fn programs_of(
    mlp_programs: Vec<FakeProgram>,
    output_gate_programs: Vec<(usize, FakeProgram)>,
) -> ProgramsToMeasure<FakeProgram> {
    ProgramsToMeasure {
        mlp_programs,
        output_gate_programs,
    }
}

fn wait_for_finish(
    measurement: &mut ProgramMeasurement<FakeProgram>,
) -> (ProgramsToMeasure<FakeProgram>, MeasurementOutcome) {
    for _attempt in 0..1000 {
        match measurement.take_finished() {
            Some(FinishedMeasurement::Ended(programs, outcome)) => return (programs, outcome),
            Some(FinishedMeasurement::Lost) => panic!("the measuring thread panicked"),
            None => std::thread::sleep(Duration::from_millis(5)),
        }
    }
    panic!("the measurement should end");
}

#[test]
fn should_settle_wired_growth_above_weights_and_report_unsettled_on_flat_zero_or_rising_readings() {
    let mut healthy = programs_of(vec![FakeProgram::healthy(Duration::ZERO)], Vec::new());
    let no_cancel = AtomicBool::new(false);
    let mut healthy_clock = SteppingClock::new(VIRTUAL_TICK);
    assert_eq!(
        measure_until_settled_with_clock(
            &mut healthy,
            10 * GIBIBYTE,
            &mut ScriptedWiredMemory::reading(4 * GIBIBYTE, 17 * GIBIBYTE),
            &no_cancel,
            LONG_LIMIT,
            &mut || healthy_clock.advance(),
        ),
        MeasurementOutcome::Settled {
            wired_bytes: 13 * GIBIBYTE,
        }
    );

    let mut fast_healthy = programs_of(vec![FakeProgram::healthy(Duration::ZERO)], Vec::new());
    for (initial_bytes, steady_bytes) in [(4 * GIBIBYTE, 4 * GIBIBYTE), (0, 30 * GIBIBYTE)] {
        let mut unsettled_clock = SteppingClock::new(VIRTUAL_TICK);
        assert_eq!(
            measure_until_settled_with_clock(
                &mut fast_healthy,
                10 * GIBIBYTE,
                &mut ScriptedWiredMemory::reading(initial_bytes, steady_bytes),
                &no_cancel,
                SHORT_LIMIT,
                &mut || unsettled_clock.advance(),
            ),
            MeasurementOutcome::Unsettled
        );
    }

    let mut rising_clock = SteppingClock::new(VIRTUAL_TICK);
    assert_eq!(
        measure_until_settled_with_clock(
            &mut fast_healthy,
            GIBIBYTE,
            &mut RisingWiredMemory {
                next_reading: GIBIBYTE,
            },
            &no_cancel,
            SHORT_LIMIT,
            &mut || rising_clock.advance(),
        ),
        MeasurementOutcome::Unsettled
    );
}

#[test]
fn should_report_cancellation_and_distinguish_mlp_failures_from_output_gate_failures() {
    let mut pre_cancelled = programs_of(vec![FakeProgram::failing_after(0)], Vec::new());
    let mut pre_cancel_clock = SteppingClock::new(VIRTUAL_TICK);
    assert_eq!(
        measure_until_settled_with_clock(
            &mut pre_cancelled,
            10 * GIBIBYTE,
            &mut ScriptedWiredMemory::reading(4 * GIBIBYTE, 17 * GIBIBYTE),
            &AtomicBool::new(true),
            LONG_LIMIT,
            &mut || pre_cancel_clock.advance(),
        ),
        MeasurementOutcome::Cancelled
    );

    let cancel_mid_run = Arc::new(AtomicBool::new(false));
    let mut mid_run_programs = ProgramsToMeasure {
        mlp_programs: vec![CancelsWhileRunning {
            should_cancel: Arc::clone(&cancel_mid_run),
        }],
        output_gate_programs: Vec::new(),
    };
    let mut mid_cancel_clock = SteppingClock::new(VIRTUAL_TICK);
    assert_eq!(
        measure_until_settled_with_clock(
            &mut mid_run_programs,
            GIBIBYTE,
            &mut ScriptedWiredMemory::reading(4 * GIBIBYTE, 17 * GIBIBYTE),
            &cancel_mid_run,
            Duration::ZERO,
            &mut || mid_cancel_clock.advance(),
        ),
        MeasurementOutcome::Cancelled
    );

    let no_cancel = AtomicBool::new(false);
    let mut failing_mlp = programs_of(vec![FakeProgram::failing_after(2)], Vec::new());
    let mut failing_mlp_clock = SteppingClock::new(VIRTUAL_TICK);
    assert_eq!(
        measure_until_settled_with_clock(
            &mut failing_mlp,
            10 * GIBIBYTE,
            &mut ScriptedWiredMemory::reading(4 * GIBIBYTE, 4 * GIBIBYTE),
            &no_cancel,
            LONG_LIMIT,
            &mut || failing_mlp_clock.advance(),
        ),
        MeasurementOutcome::MlpProgramFailed
    );

    let mut failing_gate = programs_of(
        vec![FakeProgram::healthy(Duration::ZERO)],
        vec![(3, FakeProgram::failing_after(1))],
    );
    let mut failing_gate_clock = SteppingClock::new(VIRTUAL_TICK);
    assert_eq!(
        measure_until_settled_with_clock(
            &mut failing_gate,
            10 * GIBIBYTE,
            &mut ScriptedWiredMemory::reading(4 * GIBIBYTE, 4 * GIBIBYTE),
            &no_cancel,
            LONG_LIMIT,
            &mut || failing_gate_clock.advance(),
        ),
        MeasurementOutcome::OutputGateFailed
    );
}

#[test]
fn should_map_measurement_outcomes_and_gpu_interference_to_followup_actions() {
    assert_eq!(
        action_after_measurement(MeasurementOutcome::Settled { wired_bytes: 13 }, false),
        MeasurementAction::Keep { wired_bytes: 13 }
    );
    assert_eq!(
        action_after_measurement(MeasurementOutcome::Unsettled, false),
        MeasurementAction::MeasureAgainAfterUnsettled
    );
    assert_eq!(
        action_after_measurement(MeasurementOutcome::Cancelled, false),
        MeasurementAction::MeasureAgain
    );
    for gpu_interfered_outcome in [
        MeasurementOutcome::Settled { wired_bytes: 13 },
        MeasurementOutcome::Unsettled,
        MeasurementOutcome::Cancelled,
    ] {
        assert_eq!(
            action_after_measurement(gpu_interfered_outcome, true),
            MeasurementAction::MeasureAgain
        );
    }
    for has_gpu_been_used in [false, true] {
        assert_eq!(
            action_after_measurement(MeasurementOutcome::MlpProgramFailed, has_gpu_been_used),
            MeasurementAction::GiveUp
        );
    }
    assert_eq!(
        action_after_measurement(MeasurementOutcome::OutputGateFailed, true),
        MeasurementAction::MeasureAgainWithoutOutputGates
    );
}

#[test]
fn should_manage_background_measurement_thread_cancellation_single_completion_panic_and_drop() {
    let mut cancelled_measurement = ProgramMeasurement::start(
        programs_of(
            vec![FakeProgram::healthy(Duration::from_millis(1))],
            vec![(3, FakeProgram::healthy(Duration::from_millis(1)))],
        ),
        10 * GIBIBYTE,
        ScriptedWiredMemory::reading(4 * GIBIBYTE, 4 * GIBIBYTE),
    )
    .expect("the thread starts");
    cancelled_measurement.cancel();
    let (returned_programs, cancelled_outcome) = wait_for_finish(&mut cancelled_measurement);
    assert_eq!(cancelled_outcome, MeasurementOutcome::Cancelled);
    assert_eq!(returned_programs.mlp_programs.len(), 1);
    assert_eq!(returned_programs.output_gate_programs.len(), 1);
    assert!(cancelled_measurement.take_finished().is_none());

    let dropped_measurement = ProgramMeasurement::start(
        programs_of(
            vec![FakeProgram::healthy(Duration::from_millis(1))],
            Vec::new(),
        ),
        10 * GIBIBYTE,
        ScriptedWiredMemory::reading(4 * GIBIBYTE, 4 * GIBIBYTE),
    )
    .expect("the thread starts");
    drop(dropped_measurement);

    let mut panicking_measurement = ProgramMeasurement::start(
        ProgramsToMeasure {
            mlp_programs: vec![PanickingProgram],
            output_gate_programs: Vec::new(),
        },
        10 * GIBIBYTE,
        ScriptedWiredMemory::reading(4 * GIBIBYTE, 4 * GIBIBYTE),
    )
    .expect("the thread starts");
    let mut reported_lost = false;
    for _attempt in 0..1000 {
        match panicking_measurement.take_finished() {
            Some(FinishedMeasurement::Lost) => {
                reported_lost = true;
                break;
            }
            Some(FinishedMeasurement::Ended(..)) => panic!("the thread should not end cleanly"),
            None => std::thread::sleep(Duration::from_millis(5)),
        }
    }
    assert!(
        reported_lost,
        "the measurement should report Lost after panic"
    );
}
