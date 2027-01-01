//! Where one Gated DeltaNet layer's backward pass spends its GPU time, kernel
//! by kernel, and its peak memory (issue #2727): the trainable recurrence of
//! a Clef-shaped layer over 512 tokens, differentiated through MLX's custom
//! VJP. That backward pass is the sequential kernel on MLX's CUDA backend and
//! Metal's fused kernel on macOS. Measured by the MLX performance profiler.
//!
//! Run with `cargo measure gated-delta-vjp-profile`.

use std::path::Path;
use std::rc::Rc;

use mlx_bridge::{MlxArray, MlxArrayVector, MlxCError, MlxClosure, vjp_of_closure};
use mlx_performance_profiler::{MeasuredJob, ReportLocation, measure_job};
use model_primitives::synthetic_weights_test_support::shakespeare_values;
use qwen4_hybrid::qwen3_5_core::model_math::differentiable_gated_delta::DifferentiableGatedDelta;
use qwen4_hybrid::qwen3_5_core::model_math::gated_delta_inputs::GatedDeltaInputs;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::serial;

/// Clef's linear-attention geometry: 16 key heads and 32 value heads of 128.
const KEY_HEAD_COUNT: i32 = 16;
const VALUE_HEAD_COUNT: i32 = 32;
const HEAD_DIMENSION: i32 = 128;
/// The token count the Metal figures in `differentiable_gated_delta` were
/// quoted at, so the two backends' numbers describe the same layer.
const LAYER_TOKEN_COUNT: i32 = 512;
/// The recurrence's six inputs, in the order `DifferentiableGatedDelta`
/// takes them: queries, keys, values, decays, update rates, state.
const RECURRENCE_INPUT_COUNT: usize = 6;
/// A 4 GB card must hold the pass, so the active limit is set just below its
/// capacity; a pass that does not fit fails here rather than on the device.
const ACTIVE_MEMORY_LIMIT_BYTES: usize = 3 * 1_073_741_824;
const BYTES_PER_GB: f64 = 1_073_741_824.0;
const REPORT_SUBDIRECTORY: &str = "gated-delta-vjp-profile";
/// The profiler writes `<file_base>.json` for the job named by `file_base`.
const JOB_REPORT_FILE_NAME: &str = "gated_delta_backward.json";

/// The backward pass of one layer: the recurrence's inputs and the
/// cotangents of its outputs are built once, and each measured pass builds
/// the gradient graph afresh over them.
struct LayerBackwardPass {
    recurrence: Rc<DifferentiableGatedDelta>,
    primals: Vec<MlxArray>,
    output_cotangent: MlxArray,
    state_cotangent: MlxArray,
}

impl LayerBackwardPass {
    /// Decays near the model's typical 0.9 and write strengths near 0.5, as
    /// the trainable recurrence tests draw them, from the play's bytes.
    fn new(runtime: &MlxRuntime, recurrence: Rc<DifferentiableGatedDelta>) -> Self {
        let key_shape = [1, LAYER_TOKEN_COUNT, KEY_HEAD_COUNT, HEAD_DIMENSION];
        let value_shape = [1, LAYER_TOKEN_COUNT, VALUE_HEAD_COUNT, HEAD_DIMENSION];
        let rate_shape = [1, LAYER_TOKEN_COUNT, VALUE_HEAD_COUNT];
        let state_shape = [1, VALUE_HEAD_COUNT, HEAD_DIMENSION, HEAD_DIMENSION];
        let primals = vec![
            shakespeare_values(runtime, &key_shape, 0, 0.0),
            shakespeare_values(runtime, &key_shape, 7_000, 0.0),
            shakespeare_values(runtime, &value_shape, 13_000, 0.0),
            shakespeare_values(runtime, &rate_shape, 21_000, 0.9),
            shakespeare_values(runtime, &rate_shape, 23_000, 0.5),
            shakespeare_values(runtime, &state_shape, 29_000, 0.0),
        ];
        Self {
            recurrence,
            primals,
            output_cotangent: shakespeare_values(runtime, &value_shape, 31_000, 0.0),
            state_cotangent: shakespeare_values(runtime, &state_shape, 37_000, 0.0),
        }
    }
}

impl MeasuredJob for LayerBackwardPass {
    fn name(&self) -> &str {
        "gated_delta_backward"
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let layer_closure = recurrence_closure(Rc::clone(&self.recurrence))
            .map_err(|closure_error| closure_error.to_string())?;
        let primal_vector = MlxArrayVector::new(&self.primals.iter().collect::<Vec<_>>())
            .map_err(|vector_error| vector_error.to_string())?;
        let cotangent_vector =
            MlxArrayVector::new(&[&self.output_cotangent, &self.state_cotangent])
                .map_err(|vector_error| vector_error.to_string())?;
        // Only the gradients are returned, so MLX evaluates the backward pass
        // alone: the forward outputs are unused and never enter the measured graph.
        let (_forward_outputs, input_gradients) =
            vjp_of_closure(&layer_closure, &primal_vector, &cotangent_vector)
                .map_err(|vjp_error| vjp_error.to_string())?;
        (0..RECURRENCE_INPUT_COUNT)
            .map(|input_index| {
                input_gradients
                    .array_at(input_index, "read one input's gradient")
                    .map_err(|read_error| read_error.to_string())
            })
            .collect()
    }
}

/// The recurrence as one MLX closure, so MLX's VJP transform can take its
/// gradient through the attached custom backward pass. The closure owns the
/// recurrence, which MLX keeps for as long as the graph lives.
fn recurrence_closure(recurrence: Rc<DifferentiableGatedDelta>) -> Result<MlxClosure, MlxCError> {
    MlxClosure::from_fn(move |primals: &[MlxArray]| {
        // MLX always passes the six inputs `vjp_of_closure` was given, so the
        // indices cannot be out of range.
        let inputs = GatedDeltaInputs {
            queries: &primals[0],
            keys: &primals[1],
            values: &primals[2],
            decays: &primals[3],
            update_rates: &primals[4],
            recurrent_state: &primals[5],
        };
        let (sequence_outputs, next_recurrent_state) = recurrence.sequence(&inputs)?;
        Ok(vec![sequence_outputs, next_recurrent_state])
    })
}

#[test]
#[ignore = "runs one layer's backward pass through the profiler; run through cargo measure gated-delta-vjp-profile"]
#[serial]
fn should_profile_one_layers_gated_delta_backward_kernel_by_kernel() {
    let memory_limits = MlxMemoryLimits::new(ACTIVE_MEMORY_LIMIT_BYTES, ACTIVE_MEMORY_LIMIT_BYTES)
        .expect("the memory limits are valid");
    let runtime = MlxRuntime::initialize(memory_limits).expect("the MLX runtime initializes");
    // Serving's own route per backend: the fused kernel on macOS, and the
    // one-token operations elsewhere, which is what training scores with there.
    let recurrence = DifferentiableGatedDelta::new(cfg!(target_os = "macos"))
        .expect("the trainable recurrence is built");
    let mut layer_backward_pass = LayerBackwardPass::new(&runtime, Rc::new(recurrence));
    let report_directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join(REPORT_SUBDIRECTORY);
    std::fs::create_dir_all(&report_directory).expect("the report directory is made");
    let summary = measure_job(
        &mut layer_backward_pass,
        ReportLocation {
            title: "One layer's Gated DeltaNet backward pass",
            directory: &report_directory,
            file_base: "gated_delta_backward",
        },
    )
    .expect("the layer's backward pass is profiled");
    let peak_bytes = profiled_job_peak_bytes(&report_directory.join(JOB_REPORT_FILE_NAME));
    eprintln!(
        "[gated-delta-vjp-profile] tokens={LAYER_TOKEN_COUNT} job median {:.2} ms (lowest {:.2}, highest {:.2}) gpu {:.2} ms nodes {} peak_gb {:.2} pages={}",
        summary.job_wall_median_microseconds / 1_000.0,
        summary.job_wall_lowest_microseconds / 1_000.0,
        summary.job_wall_highest_microseconds / 1_000.0,
        summary.gpu_execution_microseconds / 1_000.0,
        summary.executed_node_count,
        peak_bytes as f64 / BYTES_PER_GB,
        report_directory.display()
    );
}

/// The peak MLX memory of the profiler's measured pass, which the profiler
/// writes into the job's JSON page. Read from there rather than from MLX's
/// process-wide peak, which would also count the warm-up passes.
fn profiled_job_peak_bytes(job_report_path: &Path) -> u64 {
    let job_report_text =
        std::fs::read_to_string(job_report_path).expect("the job's JSON page is written");
    let job_report: serde_json::Value =
        serde_json::from_str(&job_report_text).expect("the job's JSON page parses");
    job_report["job"]["peak_memory_bytes"]
        .as_u64()
        .expect("the job's JSON page holds its peak memory")
}
