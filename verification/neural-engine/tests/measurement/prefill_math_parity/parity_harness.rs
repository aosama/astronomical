//! Shared timing, accuracy, surface hand-off, progress/ETA, and scorecard
//! helpers for the prompt-prefill ANE vs MLX GPU parity benchmark.

use std::time::{Duration, Instant};

use astronomical_neural_engine_research::numerical_comparison::compare_values;
use astronomical_neural_engine_research::timing_summary::TimingSummary;
use mlx_bridge::{MlxArray, MlxDtype};
use neural_engine::core_ml::CoreMlGraphProgram;
use neural_engine::mlx_hand_off::{
    OutputHandOff, channel_major_fp16, graph_output_as_channel_major, write_graph_input_fp16,
};
use runtime_integration::MlxRuntime;

pub(super) const WARMUP_ROUND_COUNT: usize = 3;
pub(super) const MEASURED_ROUND_COUNT: usize = 12;
const PROGRESS_REPORT_INTERVAL: Duration = Duration::from_secs(5);

/// One measured row comparing GPU-only execution against ANE-only execution.
pub(super) struct ParityBenchmarkRow {
    pub(super) family: &'static str,
    pub(super) label: String,
    pub(super) is_weightless: bool,
    pub(super) off_ane_operations: usize,
    pub(super) gpu_median_milliseconds: f64,
    pub(super) ane_compute_milliseconds: f64,
    pub(super) ane_end_to_end_milliseconds: f64,
    pub(super) cosine_similarity: f64,
    pub(super) max_abs_error: f64,
    pub(super) notes: String,
}

/// Measurements produced by one ANE round-trip run.
pub(super) struct AneRoundtripMeasurement {
    pub(super) off_ane_operations: usize,
    pub(super) compute_milliseconds: f64,
    pub(super) end_to_end_milliseconds: f64,
    pub(super) output: MlxArray,
}

impl AneRoundtripMeasurement {
    pub(super) fn new(
        off_ane_operations: usize,
        compute_milliseconds: f64,
        end_to_end_milliseconds: f64,
        output: MlxArray,
    ) -> Self {
        Self {
            off_ane_operations,
            compute_milliseconds,
            end_to_end_milliseconds,
            output,
        }
    }

    pub(super) fn to_row(
        &self,
        family: &'static str,
        label: impl Into<String>,
        is_weightless: bool,
        gpu_median_milliseconds: f64,
        (cosine_similarity, max_abs_error): (f64, f64),
        notes: impl Into<String>,
    ) -> ParityBenchmarkRow {
        ParityBenchmarkRow {
            family,
            label: label.into(),
            is_weightless,
            off_ane_operations: self.off_ane_operations,
            gpu_median_milliseconds,
            ane_compute_milliseconds: self.compute_milliseconds,
            ane_end_to_end_milliseconds: self.end_to_end_milliseconds,
            cosine_similarity,
            max_abs_error,
            notes: notes.into(),
        }
    }
}

/// Prints elapsed time and ETA across benchmark stages and sub-cases.
pub(super) struct ProgressReporter {
    started_at: Instant,
    last_reported_at: Instant,
    total_stages: usize,
    completed_stages: usize,
}

impl ProgressReporter {
    pub(super) fn start(total_stages: usize) -> Self {
        let now = Instant::now();
        Self {
            started_at: now,
            last_reported_at: now,
            total_stages,
            completed_stages: 0,
        }
    }

    pub(super) fn mark_stage_done(&mut self, stage_label: &str) {
        self.completed_stages += 1;
        let elapsed_seconds = self.started_at.elapsed().as_secs_f64();
        let remaining_stages = self.total_stages.saturating_sub(self.completed_stages);
        let estimated_remaining_seconds = if self.completed_stages > 0 {
            elapsed_seconds / self.completed_stages as f64 * remaining_stages as f64
        } else {
            0.0
        };
        eprintln!(
            "[prefill-parity] progress {}/{} ({:.0}%) finished {stage_label} | elapsed {:.1}s | ETA {:.1}s",
            self.completed_stages,
            self.total_stages,
            100.0 * self.completed_stages as f64 / self.total_stages as f64,
            elapsed_seconds,
            estimated_remaining_seconds,
        );
        self.last_reported_at = Instant::now();
    }
}

/// Times a repeatable closure with warmup and periodic 5-second progress logs.
pub(super) fn time_repeated_milliseconds(
    case_label: &str,
    mut step: impl FnMut() -> Duration,
) -> f64 {
    for _ in 0..WARMUP_ROUND_COUNT {
        let _ = step();
    }
    let mut sample_durations = Vec::with_capacity(MEASURED_ROUND_COUNT);
    let started_at = Instant::now();
    let mut last_log_at = started_at;
    for sample_index in 0..MEASURED_ROUND_COUNT {
        sample_durations.push(step());
        if last_log_at.elapsed() >= PROGRESS_REPORT_INTERVAL {
            let completed = sample_index + 1;
            let elapsed_seconds = started_at.elapsed().as_secs_f64();
            let eta_seconds =
                elapsed_seconds / completed as f64 * (MEASURED_ROUND_COUNT - completed) as f64;
            eprintln!(
                "[prefill-parity]   {case_label}: {completed}/{MEASURED_ROUND_COUNT} ({:.0}%), ETA {eta_seconds:.1}s",
                100.0 * completed as f64 / MEASURED_ROUND_COUNT as f64,
            );
            last_log_at = Instant::now();
        }
    }
    TimingSummary::from_samples(&sample_durations)
        .expect("at least one sample")
        .median
        .as_secs_f64()
        * 1_000.0
}

/// Times an MLX GPU computation closure that returns evaluated arrays.
pub(super) fn time_mlx_gpu_milliseconds(
    runtime: &MlxRuntime,
    case_label: &str,
    mut build_outputs: impl FnMut() -> Vec<MlxArray>,
) -> f64 {
    time_repeated_milliseconds(case_label, || {
        let started_at = Instant::now();
        let outputs = build_outputs();
        let refs: Vec<&MlxArray> = outputs.iter().collect();
        runtime
            .evaluate_arrays(&refs)
            .expect("GPU benchmark evaluates");
        started_at.elapsed()
    })
}

/// Times pure ANE `CoreMlGraphProgram::predict()` without surface copies.
pub(super) fn time_ane_predict_milliseconds(
    program: &mut CoreMlGraphProgram,
    case_label: &str,
) -> f64 {
    time_repeated_milliseconds(case_label, || {
        program.predict().expect("ANE prediction succeeds")
    })
}

/// Forces any 2D `[rows, cols]` MLX array into row-contiguous fp16 storage so
/// its raw bytes can be copied directly into an IOSurface.
pub(super) fn materialize_contiguous_fp16_2d(
    runtime: &MlxRuntime,
    source_array: &MlxArray,
) -> MlxArray {
    let shape = source_array.shape();
    let row_count = shape[0];
    let col_count = shape[1];
    let half_array = runtime
        .astype(source_array, MlxDtype::Float16)
        .expect("cast to fp16");
    if row_count <= 1 {
        let split_col = (col_count / 2).max(1);
        if col_count <= 1 {
            let evaluated = runtime.astype(&half_array, MlxDtype::Float32).expect("f32");
            let single = runtime.astype(&evaluated, MlxDtype::Float16).expect("f16");
            runtime.evaluate_arrays(&[&single]).expect("eval single");
            return single;
        }
        let left = runtime
            .slice(&half_array, &[0, 0], &[row_count, split_col], &[1, 1])
            .expect("slice left");
        let right = runtime
            .slice(
                &half_array,
                &[0, split_col],
                &[row_count, col_count],
                &[1, 1],
            )
            .expect("slice right");
        let contiguous = runtime
            .concatenate_axis(&[&left, &right], 1)
            .expect("concatenate single row");
        runtime
            .evaluate_arrays(&[&contiguous])
            .expect("evaluate single row");
        return contiguous;
    }
    let split_row = row_count / 2;
    let first_half = runtime
        .slice(&half_array, &[0, 0], &[split_row, col_count], &[1, 1])
        .expect("slice first half");
    let second_half = runtime
        .slice(
            &half_array,
            &[split_row, 0],
            &[row_count, col_count],
            &[1, 1],
        )
        .expect("slice second half");
    let contiguous = runtime
        .concatenate_axis(&[&first_half, &second_half], 0)
        .expect("concatenate contiguous fp16");
    runtime
        .evaluate_arrays(&[&contiguous])
        .expect("evaluate contiguous fp16");
    contiguous
}

/// Deterministic pseudo-random values in `[-scale, scale]` for parity fixtures.
pub(super) fn synthetic_values(seed: u64, count: usize, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut values = Vec::with_capacity(count);
    for _ in 0..count {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let centered = ((state >> 40) as f32 / ((1_u32 << 24) as f32)) * 2.0 - 1.0;
        values.push(centered * scale);
    }
    values
}

/// Reads an MLX array as f32 and compares it with `reference`.
pub(super) fn compare_mlx_against_reference(
    runtime: &MlxRuntime,
    reference: &[f32],
    candidate_array: &MlxArray,
) -> (f64, f64) {
    let candidate_values = read_mlx_reference_f32(runtime, candidate_array);
    let comparison = compare_values(reference, &candidate_values).expect("equal vector lengths");
    (
        comparison.cosine_similarity,
        comparison.maximum_absolute_error,
    )
}

/// Evaluates an MLX array and reads it back to host f32 as a reference vector.
pub(super) fn read_mlx_reference_f32(runtime: &MlxRuntime, tensor: &MlxArray) -> Vec<f32> {
    let single_precision = runtime
        .astype(tensor, MlxDtype::Float32)
        .expect("cast reference to f32");
    runtime
        .array_to_vec_f32(&single_precision)
        .expect("read reference to host")
}

/// Transposes a `[1, tokens, channels]` GPU reference tensor into
/// `[channels, tokens]` host f32 so it matches ANE channel-major output directly.
pub(super) fn read_token_major_as_channel_major_ref(
    runtime: &MlxRuntime,
    tensor: &MlxArray,
    channels: usize,
    tokens: usize,
) -> Vec<f32> {
    let transposed = runtime.transpose_axes(tensor, &[0, 2, 1]).expect("t");
    let channel_major = runtime
        .reshape(&transposed, &[channels as i32, tokens as i32])
        .expect("reshape channel major");
    read_mlx_reference_f32(runtime, &channel_major)
}

/// Reads a named output IOSurface into MLX using zero-copy surface hand-off.
pub(super) fn read_surface_channel_major(
    runtime: &MlxRuntime,
    program: &CoreMlGraphProgram,
    output_name: &str,
    output_dtype: MlxDtype,
) -> MlxArray {
    graph_output_as_channel_major(
        runtime,
        program,
        output_name,
        output_dtype,
        OutputHandOff::ZeroCopySurface,
    )
    .expect("read output surface")
}

/// Measures pure ANE `predict()`, end-to-end hand-off round-trip, and placement
/// count for a loaded `CoreMlGraphProgram`.
pub(super) fn measure_ane_graph_roundtrip(
    program: &mut CoreMlGraphProgram,
    program_name: &str,
    mut write_inputs: impl FnMut(&mut CoreMlGraphProgram),
    mut read_output: impl FnMut(&CoreMlGraphProgram) -> MlxArray,
) -> AneRoundtripMeasurement {
    let off_ane_operations = program
        .placement_report()
        .expect("placement")
        .operations_off_neural_engine()
        .len();
    write_inputs(program);
    let compute_milliseconds = time_ane_predict_milliseconds(program, program_name);
    let end_to_end_milliseconds =
        time_repeated_milliseconds(&format!("{program_name}_e2e"), || {
            let started_at = Instant::now();
            write_inputs(program);
            program.predict().expect("predict");
            let _output = read_output(program);
            started_at.elapsed()
        });
    let output = read_output(program);
    AneRoundtripMeasurement::new(
        off_ane_operations,
        compute_milliseconds,
        end_to_end_milliseconds,
        output,
    )
}

/// Measures a single-input (`"x"` -> `"y"`) graph program taking `[1, T, C]`
/// token-major MLX activations and returning `[C_out, T]` channel-major output.
pub(super) fn measure_token_major_ane_roundtrip(
    runtime: &MlxRuntime,
    program: &mut CoreMlGraphProgram,
    token_major_input: &MlxArray,
    program_name: &str,
    output_dtype: MlxDtype,
) -> AneRoundtripMeasurement {
    measure_ane_graph_roundtrip(
        program,
        program_name,
        |graph_program| {
            let prepared = channel_major_fp16(runtime, token_major_input).expect("prep");
            runtime.evaluate_arrays(&[&prepared]).expect("eval prep");
            write_graph_input_fp16(&prepared, graph_program, "x").expect("write x");
        },
        |graph_program| read_surface_channel_major(runtime, graph_program, "y", output_dtype),
    )
}

/// Prints the full comparison scorecard at the end of the journey.
pub(super) fn print_parity_scorecard(rows: &[ParityBenchmarkRow]) {
    eprintln!("\n=== PROMPT-PREFILL MATH PARITY SCORECARD (ANE vs MLX GPU on this Mac) ===");
    eprintln!(
        "{:<14} | {:<40} | {:>3} | {:>7} | {:>7} | {:>6} | {:>7} | {:>6} | {:>8} | {:>3} | Notes",
        "Family",
        "Operation & Shape",
        "W=0",
        "GPU ms",
        "ANE ms",
        "ANE/G",
        "E2E ms",
        "E2E/G",
        "Cosine",
        "Off",
    );
    eprintln!("{}", "-".repeat(134));
    for row in rows {
        let compute_ratio = row.ane_compute_milliseconds / row.gpu_median_milliseconds;
        let end_to_end_ratio = row.ane_end_to_end_milliseconds / row.gpu_median_milliseconds;
        eprintln!(
            "{:<14} | {:<40} | {:>3} | {:>7.2} | {:>7.2} | {:>5.2}x | {:>7.2} | {:>5.2}x | {:>8.6} | {:>3} | max={:.2e} {}",
            row.family,
            row.label,
            if row.is_weightless { "yes" } else { "no" },
            row.gpu_median_milliseconds,
            row.ane_compute_milliseconds,
            compute_ratio,
            row.ane_end_to_end_milliseconds,
            end_to_end_ratio,
            row.cosine_similarity,
            row.off_ane_operations,
            row.max_abs_error,
            row.notes,
        );
    }
    eprintln!("=========================================================================\n");
}
