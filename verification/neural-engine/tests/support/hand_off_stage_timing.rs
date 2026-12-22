//! The stage timings every hand-off call reports, shared by the hand-off and
//! token-split journeys. The hand-off steps themselves are serving code, in
//! `neural_engine::mlx_hand_off`.

use std::time::{Duration, Instant};

use astronomical_neural_engine_research::timing_summary::TimingSummary;
use mlx_bridge::MlxArray;
use neural_engine::core_ml::CoreMlProgram;
use neural_engine::mlx_hand_off::{
    OutputHandOff, SplitAxis, channel_major_fp16, merge_surface_with_gpu_slice,
    write_prepared_input,
};
use runtime_integration::MlxRuntime;

use super::measured_projection::{
    MEASURED_CALL_COUNT, MINIMUM_WARM_UP_CALL_COUNT, MINIMUM_WARM_UP_DURATION, report_progress,
};

pub(crate) struct StageDurations {
    pub(crate) input_preparation: Duration,
    pub(crate) surface_write: Duration,
    pub(crate) engines_after_write: Duration,
    pub(crate) merge: Duration,
    pub(crate) total: Duration,
}

pub(crate) struct StageSummaries {
    pub(crate) input_preparation: TimingSummary,
    pub(crate) surface_write: TimingSummary,
    pub(crate) engines_after_write: TimingSummary,
    pub(crate) merge: TimingSummary,
    pub(crate) total: TimingSummary,
}

pub(crate) fn summarize_stages(stage_samples: &[StageDurations]) -> StageSummaries {
    let mut input_preparation = Vec::with_capacity(stage_samples.len());
    let mut surface_write = Vec::with_capacity(stage_samples.len());
    let mut engines_after_write = Vec::with_capacity(stage_samples.len());
    let mut merge = Vec::with_capacity(stage_samples.len());
    let mut total = Vec::with_capacity(stage_samples.len());
    for stages in stage_samples {
        input_preparation.push(stages.input_preparation);
        surface_write.push(stages.surface_write);
        engines_after_write.push(stages.engines_after_write);
        merge.push(stages.merge);
        total.push(stages.total);
    }
    StageSummaries {
        input_preparation: TimingSummary::from_samples(&input_preparation).expect("timed"),
        surface_write: TimingSummary::from_samples(&surface_write).expect("timed"),
        engines_after_write: TimingSummary::from_samples(&engines_after_write).expect("timed"),
        merge: TimingSummary::from_samples(&merge).expect("timed"),
        total: TimingSummary::from_samples(&total).expect("timed"),
    }
}

/// Split axis, output hand-off mode, and Neural Engine completion timeout for
/// a two-engine timed call.
pub(crate) struct HandOffExecutionPolicy {
    pub(crate) split_axis: SplitAxis,
    pub(crate) output_hand_off: OutputHandOff,
    pub(crate) finish_timeout: Duration,
}

/// Runs the shared two-engine MLX/Neural Engine hand-off sequence from
/// `call_started_at`, returning the per-stage timings and merged output array.
pub(crate) fn run_timed_hand_off_from(
    call_started_at: Instant,
    runtime: &MlxRuntime,
    neural_engine_input: &MlxArray,
    build_gpu_slice: impl FnOnce() -> MlxArray,
    projection: &mut CoreMlProgram,
    policy: HandOffExecutionPolicy,
) -> (StageDurations, MlxArray) {
    let prepared = channel_major_fp16(runtime, neural_engine_input).expect("the reorder builds");
    runtime
        .evaluate_arrays(&[&prepared])
        .expect("the activations prepare");
    let input_preparation = call_started_at.elapsed();
    let gpu_slice = build_gpu_slice();
    runtime
        .async_eval_arrays(&[&gpu_slice])
        .expect("the GPU slice starts");
    let write_started_at = Instant::now();
    write_prepared_input(&prepared, projection).expect("the activations fit");
    let surface_write = write_started_at.elapsed();
    let engines_started_at = Instant::now();
    let pending = projection.begin_prediction().expect("the program starts");
    runtime
        .evaluate_arrays(&[&gpu_slice])
        .expect("the GPU slice evaluates");
    pending
        .finish(policy.finish_timeout)
        .expect("the program finishes");
    let engines_after_write = engines_started_at.elapsed();
    let merge_started_at = Instant::now();
    let merged = merge_surface_with_gpu_slice(
        runtime,
        projection,
        &gpu_slice,
        policy.split_axis,
        policy.output_hand_off,
    )
    .expect("the slices merge");
    let stages = StageDurations {
        input_preparation,
        surface_write,
        engines_after_write,
        merge: merge_started_at.elapsed(),
        total: call_started_at.elapsed(),
    };
    (stages, merged)
}

/// Warms up and measures a staged two-engine hand-off call, reporting progress
/// every five seconds and returning stage summaries plus the last merged array.
pub(crate) fn time_staged_hand_off(
    progress_label: &str,
    mut run_call: impl FnMut() -> (StageDurations, MlxArray),
) -> (StageSummaries, MlxArray) {
    let warm_up_started_at = Instant::now();
    let mut warm_up_call_count = 0;
    while warm_up_call_count < MINIMUM_WARM_UP_CALL_COUNT
        || warm_up_started_at.elapsed() < MINIMUM_WARM_UP_DURATION
    {
        let _ = run_call();
        warm_up_call_count += 1;
    }
    let mut stage_samples = Vec::with_capacity(MEASURED_CALL_COUNT);
    let mut last_merged = MlxArray::from_bool(false);
    let measuring_started_at = Instant::now();
    let mut last_progress_at = measuring_started_at;
    for call_index in 0..MEASURED_CALL_COUNT {
        let (stages, merged) = run_call();
        stage_samples.push(stages);
        last_merged = merged;
        if last_progress_at.elapsed() >= Duration::from_secs(5) {
            report_progress(
                progress_label,
                call_index + 1,
                measuring_started_at.elapsed(),
            );
            last_progress_at = Instant::now();
        }
    }
    (summarize_stages(&stage_samples), last_merged)
}

#[cfg(test)]
#[path = "hand_off_stage_timing_tests.rs"]
mod tests;
