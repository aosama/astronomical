//! What a multi-token-prediction head's output head costs a draft round,
//! with a verdict for each way of making it cheaper.
//!
//! After each round the head runs over the tokens the round kept (two when
//! its draft was kept, one otherwise) and hands its last row to the model's
//! output head for the next round's draft. The output head is the model's
//! own: Tiel Coder's is 8-bit, 248,320 rows of 2,048, about 500 MB, and a
//! draft step reads all of it. Two cheaper ways, each as two jobs of the
//! MLX performance profiler, twelve rounds with the order flipped every
//! round, "faster" or "slower" only when the interval for the median
//! difference excludes zero:
//!
//! - **Only the last row.** Every kept row through the output head (what
//!   the head did) against the last one alone (all the round uses).
//! - **A drafting vocabulary.** One row against all 248,320 words against
//!   one row against the 32,768 or 16,384 rows a draft would score.
//!
//! Asserts nothing; prints each cell's verdict and writes its comparison
//! page and JSON. Run with `cargo measure-draft-output-head-rows-verdict`.
//! No model; about a minute.

use std::path::Path;

use mlx_bridge::{MlxArray, MlxDtype};
use mlx_performance_profiler::{JobComparison, MeasuredJob, ReportLocation, compare_jobs};
use runtime_integration::MlxRuntime;
use serial_test::serial;

use super::k_row_verify_cost::initialize_runtime;
use super::verdict_text::metric_text;

const HIDDEN_WIDTH: i32 = 2_048;
/// Tiel Coder's vocabulary, the output head's row count.
const FULL_VOCABULARY_ROWS: i32 = 248_320;
const OUTPUT_HEAD_BITS: i32 = 8;
const OUTPUT_HEAD_GROUP_SIZE: i32 = 64;
const REPORT_SUBDIRECTORY: &str = "draft-output-head-rows-verdict";

/// One output head, quantized as the checkpoint stores it.
struct QuantizedOutputHead {
    weights: MlxArray,
    scales: MlxArray,
    biases: MlxArray,
}

/// The output head over `rows` hidden states, as one job. The profiler
/// compares jobs whose outputs share a shape, so a baseline that does more
/// keeps only `kept_output_shape` of its logits: the last row, or the
/// candidate's vocabulary width. MLX still runs the whole multiply first.
struct OutputHeadPass<'fixture> {
    name: String,
    runtime: &'fixture MlxRuntime,
    output_head: &'fixture QuantizedOutputHead,
    hidden_states: &'fixture MlxArray,
    kept_output_shape: [i32; 3],
}

impl MeasuredJob for OutputHeadPass<'_> {
    fn name(&self) -> &str {
        &self.name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let logits = self
            .runtime
            .quantized_matmul_affine_on_platform(
                self.hidden_states,
                &self.output_head.weights,
                &self.output_head.scales,
                &self.output_head.biases,
                true,
                OUTPUT_HEAD_GROUP_SIZE,
                OUTPUT_HEAD_BITS,
            )
            .map_err(|matmul_error| matmul_error.to_string())?;
        let logits_shape = logits.shape();
        let [_, kept_rows, kept_columns] = self.kept_output_shape;
        let first_kept_row = logits_shape[1] - kept_rows;
        let kept_logits = self
            .runtime
            .slice(
                &logits,
                &[0, first_kept_row, 0],
                &[1, logits_shape[1], kept_columns],
                &[1, 1, 1],
            )
            .map_err(|slice_error| slice_error.to_string())?;
        Ok(vec![kept_logits])
    }
}

/// One cell: a baseline pass and a candidate pass, compared.
struct OutputHeadCell<'fixture> {
    file_base: &'static str,
    baseline: OutputHeadPass<'fixture>,
    candidate: OutputHeadPass<'fixture>,
}

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure-draft-output-head-rows-verdict"]
#[serial]
fn should_give_a_verdict_on_a_cheaper_draft_output_head() {
    let runtime = initialize_runtime();
    let random_key = runtime.random_key(2_808).expect("a key builds");
    let full_head = quantized_output_head(&runtime, &random_key, FULL_VOCABULARY_ROWS);
    let head_32k = quantized_output_head(&runtime, &random_key, 32_768);
    let head_16k = quantized_output_head(&runtime, &random_key, 16_384);
    let one_row = hidden_states(&runtime, &random_key, 1);
    let two_rows = hidden_states(&runtime, &random_key, 2);
    let report_directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join(REPORT_SUBDIRECTORY);
    std::fs::create_dir_all(&report_directory).expect("the report directory is made");
    let cells = [
        OutputHeadCell {
            file_base: "last_row_only",
            baseline: pass(
                "two_kept_rows_full",
                (&runtime, &full_head),
                &two_rows,
                FULL_VOCABULARY_ROWS,
            ),
            candidate: pass(
                "last_row_full",
                (&runtime, &full_head),
                &one_row,
                FULL_VOCABULARY_ROWS,
            ),
        },
        OutputHeadCell {
            file_base: "vocabulary_32768",
            baseline: pass("one_row_full", (&runtime, &full_head), &one_row, 32_768),
            candidate: pass("one_row_32768", (&runtime, &head_32k), &one_row, 32_768),
        },
        OutputHeadCell {
            file_base: "vocabulary_16384",
            baseline: pass("one_row_full", (&runtime, &full_head), &one_row, 16_384),
            candidate: pass("one_row_16384", (&runtime, &head_16k), &one_row, 16_384),
        },
    ];
    for (cell_index, cell) in cells.into_iter().enumerate() {
        let comparison = compare_cell(cell, &report_directory, cell_index);
        eprintln!(
            "[draft-output-head-rows-verdict] cell {}/3: job {} | GPU {} | host submission {}",
            cell_index + 1,
            metric_text(&comparison.job_wall, "candidate"),
            metric_text(&comparison.gpu_span, "candidate"),
            metric_text(&comparison.host_submission, "candidate"),
        );
    }
    eprintln!(
        "[draft-output-head-rows-verdict] status=success pages={}",
        report_directory.display()
    );
}

fn compare_cell(
    mut cell: OutputHeadCell<'_>,
    report_directory: &Path,
    cell_index: usize,
) -> JobComparison {
    eprintln!(
        "[draft-output-head-rows-verdict] cell {}/3 {}: {} against {}",
        cell_index + 1,
        cell.file_base,
        cell.baseline.name,
        cell.candidate.name
    );
    compare_jobs(
        &mut cell.baseline,
        &mut cell.candidate,
        ReportLocation {
            title: "A cheaper draft output head",
            directory: report_directory,
            file_base: cell.file_base,
        },
    )
    .expect("the two passes are compared")
}

/// A pass that keeps the last row of its logits, `kept_columns` wide.
fn pass<'fixture>(
    name: &str,
    (runtime, output_head): (&'fixture MlxRuntime, &'fixture QuantizedOutputHead),
    hidden_states: &'fixture MlxArray,
    kept_columns: i32,
) -> OutputHeadPass<'fixture> {
    OutputHeadPass {
        name: name.to_owned(),
        runtime,
        output_head,
        hidden_states,
        kept_output_shape: [1, 1, kept_columns],
    }
}

fn quantized_output_head(
    runtime: &MlxRuntime,
    random_key: &MlxArray,
    vocabulary_rows: i32,
) -> QuantizedOutputHead {
    let weights = runtime
        .random_normal(
            &[vocabulary_rows, HIDDEN_WIDTH],
            MlxDtype::Float32,
            0.0,
            0.02,
            random_key,
        )
        .expect("the weights are drawn");
    let (weights, scales, biases) = runtime
        .quantize_affine(&weights, OUTPUT_HEAD_GROUP_SIZE, OUTPUT_HEAD_BITS)
        .expect("the weights quantize");
    runtime
        .evaluate_arrays(&[&weights, &scales, &biases])
        .expect("the quantized weights evaluate");
    QuantizedOutputHead {
        weights,
        scales,
        biases,
    }
}

fn hidden_states(runtime: &MlxRuntime, random_key: &MlxArray, row_count: i32) -> MlxArray {
    let hidden_states = runtime
        .random_normal(
            &[1, row_count, HIDDEN_WIDTH],
            MlxDtype::BFloat16,
            0.0,
            1.0,
            random_key,
        )
        .expect("the hidden states are drawn");
    runtime
        .evaluate_arrays(&[&hidden_states])
        .expect("the hidden states evaluate");
    hidden_states
}
