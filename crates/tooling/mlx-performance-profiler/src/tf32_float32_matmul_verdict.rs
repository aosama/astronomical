//! What forbidding TF32 costs on a float32 matrix product, and whether the
//! product then matches a float64 reference.
//!
//! Baseline leaves TF32 allowed, which is MLX's own default.
//! Candidate calls `mlx_set_tf32_enabled(false)` and runs the same product.
//! Astronomical's runtime forbids TF32 at startup; this comparison sets the
//! switch itself so the two settings can still be timed.
//! The profiler interleaves twelve rounds and flips the order. The accuracy
//! lines are printed before the timed rounds.
//!
//! Run with `cargo measure-tf32-float32-matmul-verdict`. About a minute.

use std::path::PathBuf;

use mlx_bridge::{MlxArray, MlxDtype};
use mlx_c_fork::set_tf32_enabled;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use crate::measurement_tests::skip_without_metal;
use crate::{MeasuredProcedure, ReportLocation, compare_procedures};

const MEMORY_LIMIT_BYTES: usize = 1 << 30;
const ROUTER_ROWS: i32 = 21;
const ROUTER_INNER: i32 = 128;
const ROUTER_COLUMNS: i32 = 16;

/// One float32 product, repeated, under one TF32 setting.
struct Float32Product<'runtime> {
    name: &'static str,
    tf32_allowed: bool,
    runtime: &'runtime MlxRuntime,
    left: &'runtime MlxArray,
    right: &'runtime MlxArray,
    repetition_count: usize,
}

impl MeasuredProcedure for Float32Product<'_> {
    fn name(&self) -> &str {
        self.name
    }

    fn prepare(&mut self) -> Result<(), String> {
        allow_tf32(self.tf32_allowed)?;
        self.evaluate_once()
    }

    fn run(&mut self) -> Result<(), String> {
        allow_tf32(self.tf32_allowed)?;
        for _ in 0..self.repetition_count {
            self.evaluate_once()?;
        }
        Ok(())
    }
}

impl Float32Product<'_> {
    fn evaluate_once(&self) -> Result<(), String> {
        let product = self
            .runtime
            .matmul(self.left, self.right)
            .map_err(|matmul_error| matmul_error.to_string())?;
        self.runtime
            .evaluate_arrays(&[&product])
            .map_err(|evaluation_error| evaluation_error.to_string())
    }
}

fn allow_tf32(tf32_allowed: bool) -> Result<(), String> {
    set_tf32_enabled(tf32_allowed).map_err(|mlx_error| mlx_error.to_string())
}

fn largest_gap(product: &[f32], exact: &[f64]) -> f64 {
    product
        .iter()
        .zip(exact)
        .map(|(element, exact_element)| (f64::from(*element) - exact_element).abs())
        .fold(0.0, f64::max)
}

fn exact_product(
    left_values: &[f32],
    right_values: &[f32],
    row_count: usize,
    inner_width: usize,
    column_count: usize,
) -> Vec<f64> {
    let mut exact = vec![0.0; row_count * column_count];
    for row_index in 0..row_count {
        for column_index in 0..column_count {
            let mut sum = 0.0;
            for inner_index in 0..inner_width {
                sum += f64::from(left_values[row_index * inner_width + inner_index])
                    * f64::from(right_values[inner_index * column_count + column_index]);
            }
            exact[row_index * column_count + column_index] = sum;
        }
    }
    exact
}

fn print_gap(label: &str, row_count: i32, gap: f64) {
    println!("[tf32-float32] accuracy {label} rows={row_count} largest_abs_error={gap:.3e}");
}

fn gap_for_rows(
    runtime: &MlxRuntime,
    left: &MlxArray,
    right: &MlxArray,
    right_values: &[f32],
    left_values: &[f32],
    row_count: i32,
) -> Result<f64, String> {
    let product = if row_count == ROUTER_ROWS {
        runtime
            .matmul(left, right)
            .map_err(|matmul_error| matmul_error.to_string())?
    } else {
        let one_row = runtime
            .slice(left, &[0, 0], &[row_count, ROUTER_INNER], &[1, 1])
            .map_err(|slice_error| slice_error.to_string())?;
        runtime
            .matmul(&one_row, right)
            .map_err(|matmul_error| matmul_error.to_string())?
    };
    let product_values = product
        .to_vec_f32()
        .map_err(|read_error| read_error.to_string())?;
    let used_left = &left_values[..(row_count as usize) * ROUTER_INNER as usize];
    let exact = exact_product(
        used_left,
        right_values,
        row_count as usize,
        ROUTER_INNER as usize,
        ROUTER_COLUMNS as usize,
    );
    Ok(largest_gap(&product_values, &exact))
}

fn print_router_accuracy(
    runtime: &MlxRuntime,
    left: &MlxArray,
    right: &MlxArray,
) -> Result<(), String> {
    let left_values = left
        .to_vec_f32()
        .map_err(|read_error| read_error.to_string())?;
    let right_values = right
        .to_vec_f32()
        .map_err(|read_error| read_error.to_string())?;
    for tf32_allowed in [true, false] {
        allow_tf32(tf32_allowed)?;
        let label = if tf32_allowed { "allowed" } else { "forbidden" };
        for row_count in [1, ROUTER_ROWS] {
            let gap = gap_for_rows(
                runtime,
                left,
                right,
                &right_values,
                &left_values,
                row_count,
            )?;
            print_gap(label, row_count, gap);
        }
    }
    Ok(())
}

struct TimedShape {
    rows: i32,
    inner_width: i32,
    column_count: i32,
    repetition_count: usize,
    file_base: &'static str,
    title: &'static str,
}

fn time_shape(
    runtime: &MlxRuntime,
    shape: &TimedShape,
    report_directory: &PathBuf,
) -> Result<(), String> {
    let left_key = runtime
        .random_key(7)
        .map_err(|key_error| key_error.to_string())?;
    let right_key = runtime
        .random_key(11)
        .map_err(|key_error| key_error.to_string())?;
    let left = runtime
        .random_normal(
            &[shape.rows, shape.inner_width],
            MlxDtype::Float32,
            0.0,
            1.0,
            &left_key,
        )
        .map_err(|sample_error| sample_error.to_string())?;
    let right = runtime
        .random_normal(
            &[shape.inner_width, shape.column_count],
            MlxDtype::Float32,
            0.0,
            0.05,
            &right_key,
        )
        .map_err(|sample_error| sample_error.to_string())?;
    runtime
        .evaluate_arrays(&[&left, &right])
        .map_err(|evaluation_error| evaluation_error.to_string())?;
    if shape.rows == ROUTER_ROWS && shape.column_count == ROUTER_COLUMNS {
        print_router_accuracy(runtime, &left, &right)?;
    }
    let mut allowed = Float32Product {
        name: "tf32_allowed",
        tf32_allowed: true,
        runtime,
        left: &left,
        right: &right,
        repetition_count: shape.repetition_count,
    };
    let mut forbidden = Float32Product {
        name: "tf32_forbidden",
        tf32_allowed: false,
        runtime,
        left: &left,
        right: &right,
        repetition_count: shape.repetition_count,
    };
    let comparison = compare_procedures(
        &mut allowed,
        &mut forbidden,
        ReportLocation {
            title: shape.title,
            directory: report_directory,
            file_base: shape.file_base,
        },
    )
    .map_err(|profiler_error| profiler_error.to_string())?;
    print_verdict(shape, &comparison);
    Ok(())
}

fn print_verdict(shape: &TimedShape, comparison: &crate::ProcedureComparison) {
    println!(
        "[tf32-float32] shape=[{}, {}, {}] repetitions={} duration_allowed_ms={:.3} duration_forbidden_ms={:.3} duration_relative={:+.1}% duration_verdict={:?} gpu_busy_allowed_ms={:.3} gpu_busy_forbidden_ms={:.3} gpu_busy_relative={:+.1}% gpu_busy_verdict={:?} rounds_forbidden_faster={}/{}",
        shape.rows,
        shape.inner_width,
        shape.column_count,
        shape.repetition_count,
        comparison.duration.baseline_median_microseconds / 1_000.0,
        comparison.duration.candidate_median_microseconds / 1_000.0,
        comparison.duration.relative_difference * 100.0,
        comparison.duration.verdict,
        comparison.gpu_busy.baseline_median_microseconds / 1_000.0,
        comparison.gpu_busy.candidate_median_microseconds / 1_000.0,
        comparison.gpu_busy.relative_difference * 100.0,
        comparison.gpu_busy.verdict,
        comparison.gpu_busy.rounds_candidate_faster,
        comparison.gpu_busy.round_count,
    );
}

#[test]
#[file_serial]
#[ignore = "times float32 matmul with TF32 allowed and forbidden on the GPU; cargo measure-tf32-float32-matmul-verdict"]
fn should_report_the_float32_matmul_cost_of_forbidding_tf32() {
    if skip_without_metal("should_report_the_float32_matmul_cost_of_forbidding_tf32") {
        return;
    }
    let runtime = MlxRuntime::initialize(
        MlxMemoryLimits::new(MEMORY_LIMIT_BYTES, MEMORY_LIMIT_BYTES)
            .expect("the memory limits are valid"),
    )
    .expect("the MLX runtime initializes");
    let report_directory = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tmp/tf32-float32-matmul");
    std::fs::create_dir_all(&report_directory).expect("the report folder is created");
    let shapes = [
        TimedShape {
            rows: ROUTER_ROWS,
            inner_width: ROUTER_INNER,
            column_count: ROUTER_COLUMNS,
            repetition_count: 256,
            file_base: "router-21",
            title: "Float32 21x128x16, TF32 forbidden against TF32 allowed",
        },
        TimedShape {
            rows: 4096,
            inner_width: 2048,
            column_count: 128,
            repetition_count: 8,
            file_base: "router-prompt",
            title: "Float32 4096x2048x128, TF32 forbidden against TF32 allowed",
        },
        TimedShape {
            rows: 2048,
            inner_width: 2048,
            column_count: 2048,
            repetition_count: 4,
            file_base: "square-2048",
            title: "Float32 2048 cube, TF32 forbidden against TF32 allowed",
        },
    ];
    for shape in &shapes {
        time_shape(&runtime, shape, &report_directory).expect("the shape is timed");
    }
    allow_tf32(true).expect("TF32 is restored to MLX's default");
}
