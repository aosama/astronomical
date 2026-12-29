use std::path::Path;

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use crate::{
    KernelWorkDeclaration, MeasuredJob, ReportLocation, Verdict, compare_jobs, measure_job,
    measure_job_with_work_declarations,
};

const MEMORY_LIMIT_BYTES: usize = 1 << 30;
const MATRIX_SIDE: i32 = 512;

/// `left` times `right`, a chosen number of times over: a job whose cost the
/// test controls.
struct RepeatedMatmul<'runtime> {
    name: &'static str,
    runtime: &'runtime MlxRuntime,
    left: &'runtime MlxArray,
    right: &'runtime MlxArray,
    repetition_count: usize,
}

impl MeasuredJob for RepeatedMatmul<'_> {
    fn name(&self) -> &str {
        self.name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let mut product = self
            .runtime
            .matmul(self.left, self.right)
            .map_err(|matmul_error| matmul_error.to_string())?;
        for _ in 1..self.repetition_count {
            product = self
                .runtime
                .matmul(&product, self.right)
                .map_err(|matmul_error| matmul_error.to_string())?;
        }
        Ok(vec![product])
    }
}

struct FailingJob;

impl MeasuredJob for FailingJob {
    fn name(&self) -> &str {
        "failing"
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        Err("this job has no graph".to_owned())
    }
}

pub(crate) fn runtime_and_matrices() -> (MlxRuntime, MlxArray, MlxArray) {
    let runtime = MlxRuntime::initialize(
        MlxMemoryLimits::new(MEMORY_LIMIT_BYTES, MEMORY_LIMIT_BYTES)
            .expect("the memory limits are valid"),
    )
    .expect("the MLX runtime initializes");
    let random_key = runtime.random_key(7).expect("a key builds");
    let left = runtime
        .random_normal(
            &[MATRIX_SIDE, MATRIX_SIDE],
            MlxDtype::Float32,
            0.0,
            1.0,
            &random_key,
        )
        .expect("a matrix builds");
    // Multiplying by an identity keeps a chain of products equal to the
    // first matrix, so the two jobs' outputs can be compared.
    let right = runtime
        .identity(MATRIX_SIDE, MlxDtype::Float32)
        .expect("an identity builds");
    runtime
        .evaluate_arrays(&[&left, &right])
        .expect("the matrices evaluate");
    (runtime, left, right)
}

pub(crate) fn report_in(directory: &Path) -> ReportLocation<'_> {
    ReportLocation {
        title: "Profiler contract",
        directory,
        file_base: "contract",
    }
}

fn matmul_job<'runtime>(
    name: &'static str,
    (runtime, left, right): (&'runtime MlxRuntime, &'runtime MlxArray, &'runtime MlxArray),
    repetition_count: usize,
) -> RepeatedMatmul<'runtime> {
    RepeatedMatmul {
        name,
        runtime,
        left,
        right,
        repetition_count,
    }
}

fn assert_invalid_jobs_and_declarations_fail_closed(matrices: (&MlxRuntime, &MlxArray, &MlxArray)) {
    let failing_dir = tempfile::tempdir().expect("failing report directory");
    let graph_failure = measure_job(&mut FailingJob, report_in(failing_dir.path()))
        .expect_err("a job with no graph is not measured");
    assert_eq!(graph_failure.description, "this job has no graph");
    assert!(!failing_dir.path().join("contract.html").exists());

    let validation_dir = tempfile::tempdir().expect("validation report directory");
    let mut first_same = matmul_job("same", matrices, 1);
    let mut second_same = matmul_job("same", matrices, 1);
    assert!(
        compare_jobs(
            &mut first_same,
            &mut second_same,
            report_in(validation_dir.path())
        )
        .is_err()
    );

    let nul_title = ReportLocation {
        title: "a\0b",
        directory: validation_dir.path(),
        file_base: "contract",
    };
    assert!(
        measure_job(&mut first_same, nul_title)
            .expect_err("NUL title must be refused")
            .description
            .contains("NUL")
    );

    let nul_declaration = [KernelWorkDeclaration {
        kernel_name: "bad\0kernel".to_owned(),
        bytes_read: None,
        bytes_written: None,
        arithmetic_operations: Some(1.0),
    }];
    assert!(
        measure_job_with_work_declarations(
            &mut first_same,
            report_in(validation_dir.path()),
            &nul_declaration,
        )
        .expect_err("NUL kernel name must be refused")
        .description
        .contains("NUL")
    );
}

#[test]
#[file_serial]
#[cfg_attr(
    not(astro_mlx_performance_profiler_native),
    ignore = "needs a GPU backend the profiler is compiled for: Metal on macOS or CUDA on Linux"
)]
fn should_measure_compare_and_validate_mlx_jobs_and_work_declarations() {
    let (runtime, left, right) = runtime_and_matrices();
    let matrices = (&runtime, &left, &right);

    let single_dir = tempfile::tempdir().expect("single job directory");
    let mut one_product = matmul_job("one_product", matrices, 1);
    let single_summary =
        measure_job(&mut one_product, report_in(single_dir.path())).expect("job is measured");
    assert!(single_summary.job_wall_median_microseconds > 0.0);
    assert!(single_summary.executed_node_count >= 1);
    assert!(single_dir.path().join("contract.html").is_file());
    assert!(
        std::fs::read_to_string(single_dir.path().join("contract.json"))
            .expect("json written")
            .contains("one_product")
    );

    let declared_dir = tempfile::tempdir().expect("declared job directory");
    let declarations = [KernelWorkDeclaration {
        kernel_name: "astro_primitive_example".to_owned(),
        bytes_read: Some(1_024),
        bytes_written: Some(512),
        arithmetic_operations: Some(65_536.0),
    }];
    let declared_summary = measure_job_with_work_declarations(
        &mut one_product,
        report_in(declared_dir.path()),
        &declarations,
    )
    .expect("job measured with work declarations");
    assert!(declared_summary.job_wall_median_microseconds > 0.0);
    assert!(declared_dir.path().join("contract.json").is_file());

    let compare_dir = tempfile::tempdir().expect("comparison directory");
    let mut eight_products = matmul_job("eight_products", matrices, 8);
    let comparison = compare_jobs(
        &mut one_product,
        &mut eight_products,
        report_in(compare_dir.path()),
    )
    .expect("jobs are compared");
    assert_eq!(comparison.job_wall.verdict, Verdict::CandidateSlower);
    assert!(comparison.job_wall.median_difference_microseconds > 0.0);
    assert_eq!(comparison.job_wall.round_count, 12);
    assert!(comparison.largest_output_difference < 1e-3);
    assert!(compare_dir.path().join("contract.html").is_file());

    assert_invalid_jobs_and_declarations_fail_closed(matrices);
}
