use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;
use serial_test::file_serial;

use crate::measurement_tests::{report_in, runtime_and_matrices};
use crate::{MeasuredProcedure, Verdict, compare_procedures};

const STEP_COUNT: usize = 32;

/// A chain of products, evaluated after every step or once at the end: the
/// same arithmetic with many hand-offs or with one.
struct ProductChain<'runtime> {
    name: &'static str,
    runtime: &'runtime MlxRuntime,
    left: &'runtime MlxArray,
    right: &'runtime MlxArray,
    evaluates_every_step: bool,
    prepare_count: usize,
}

impl MeasuredProcedure for ProductChain<'_> {
    fn name(&self) -> &str {
        self.name
    }

    fn prepare(&mut self) -> Result<(), String> {
        self.prepare_count += 1;
        Ok(())
    }

    fn run(&mut self) -> Result<(), String> {
        let mut product = self
            .runtime
            .matmul(self.left, self.right)
            .map_err(|matmul_error| matmul_error.to_string())?;
        for _ in 1..STEP_COUNT {
            if self.evaluates_every_step {
                self.runtime
                    .evaluate_arrays(&[&product])
                    .map_err(|evaluation_error| evaluation_error.to_string())?;
            }
            product = self
                .runtime
                .matmul(&product, self.right)
                .map_err(|matmul_error| matmul_error.to_string())?;
        }
        self.runtime
            .evaluate_arrays(&[&product])
            .map_err(|evaluation_error| evaluation_error.to_string())
    }
}

struct FailingProcedure {
    fails_in_prepare: bool,
}

impl MeasuredProcedure for FailingProcedure {
    fn name(&self) -> &str {
        "failing"
    }

    fn prepare(&mut self) -> Result<(), String> {
        if self.fails_in_prepare {
            return Err("this procedure cannot be prepared".to_owned());
        }
        Ok(())
    }

    fn run(&mut self) -> Result<(), String> {
        Err("this procedure cannot run".to_owned())
    }
}

fn product_chain<'runtime>(
    name: &'static str,
    (runtime, left, right): (&'runtime MlxRuntime, &'runtime MlxArray, &'runtime MlxArray),
    evaluates_every_step: bool,
) -> ProductChain<'runtime> {
    ProductChain {
        name,
        runtime,
        left,
        right,
        evaluates_every_step,
        prepare_count: 0,
    }
}

#[test]
#[file_serial]
#[cfg_attr(
    not(astro_mlx_performance_profiler_native),
    ignore = "needs a GPU backend the profiler is compiled for: Metal on macOS or CUDA on Linux"
)]
fn should_compare_mlx_procedures_and_reject_failing_or_duplicate_procedures() {
    let (runtime, left, right) = runtime_and_matrices();
    let comparison_directory = tempfile::tempdir().expect("comparison directory");
    let mut every_step = product_chain("every_step", (&runtime, &left, &right), true);
    let mut once = product_chain("once", (&runtime, &left, &right), false);

    let comparison = compare_procedures(
        &mut every_step,
        &mut once,
        report_in(comparison_directory.path()),
    )
    .expect("procedures are compared");

    assert_eq!(comparison.duration.round_count, 12);
    assert!(comparison.baseline.median_blocking_wait_count >= STEP_COUNT as f64);
    assert!(comparison.candidate.median_blocking_wait_count <= 2.0);
    assert!(
        comparison.baseline.median_command_buffer_count
            > comparison.candidate.median_command_buffer_count
    );
    assert_ne!(comparison.duration.verdict, Verdict::CandidateSlower);
    // Warm-up, observed run, and twelve interleaved rounds each call prepare first.
    assert_eq!(every_step.prepare_count, 14);
    assert!(comparison_directory.path().join("contract.html").is_file());
    assert!(comparison_directory.path().join("contract.json").is_file());

    let refusal_directory = tempfile::tempdir().expect("refusal directory");
    for (fails_in_prepare, expected_reason) in [
        (false, "this procedure cannot run"),
        (true, "this procedure cannot be prepared"),
    ] {
        let mut working = product_chain("working", (&runtime, &left, &right), false);
        let failure = compare_procedures(
            &mut working,
            &mut FailingProcedure { fails_in_prepare },
            report_in(refusal_directory.path()),
        )
        .expect_err("failing procedure must not produce a comparison");
        assert_eq!(failure.description, expected_reason);
    }

    let mut first_same = product_chain("same", (&runtime, &left, &right), false);
    let mut second_same = product_chain("same", (&runtime, &left, &right), false);
    assert!(
        compare_procedures(
            &mut first_same,
            &mut second_same,
            report_in(refusal_directory.path())
        )
        .is_err()
    );
    assert!(!refusal_directory.path().join("contract.html").exists());
}
