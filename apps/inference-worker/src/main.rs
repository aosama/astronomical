#![forbid(unsafe_code)]

use std::path::Path;
use std::process::ExitCode;

use astronomical_inference_worker::{
    worker_arguments::WorkerExecutionMode, worker_process_runtime, worker_startup,
};

fn main() -> ExitCode {
    let execution_mode = match WorkerExecutionMode::parse(std::env::args_os()) {
        Ok(execution_mode) => execution_mode,
        Err(argument_error) => {
            eprintln!("astronomical-inference-worker: {argument_error}");
            return ExitCode::from(2);
        }
    };
    match execution_mode {
        WorkerExecutionMode::ServeIpc => run_ipc_serving_worker(),
        WorkerExecutionMode::PrewarmNeuralEngine { model_directory } => {
            run_neural_engine_prewarm(&model_directory)
        }
    }
}

fn run_ipc_serving_worker() -> ExitCode {
    let worker_outcome =
        match worker_process_runtime::run_worker_future_with_bounded_runtime_shutdown(|| {
            worker_startup::run_bootstrapped_worker(tokio::io::stdin(), tokio::io::stdout())
        }) {
            Ok(worker_outcome) => worker_outcome,
            Err(runtime_initialization_error) => {
                eprintln!("failed to initialize worker runtime: {runtime_initialization_error}");
                return ExitCode::FAILURE;
            }
        };

    match worker_outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(worker_error) => {
            eprintln!("model worker stopped with an error: {worker_error}");
            ExitCode::FAILURE
        }
    }
}

fn run_neural_engine_prewarm(model_directory: &Path) -> ExitCode {
    match model_serving::prewarm_bonsai_ane_bundle(model_directory) {
        Ok(prewarm_summary) if prewarm_summary.skipped_over_budget => {
            println!(
                "skipped on-disk Neural Engine prewarm (exceeds aned disk-cache budget) in {}ms",
                prewarm_summary.elapsed_millis
            );
            // Exit status 3 tells the daemon prewarm coordinator that no on-disk
            // programs were specialized so it does not write a false completion stamp.
            ExitCode::from(3)
        }
        Ok(prewarm_summary) => {
            println!(
                "prewarmed {} Neural Engine programs in {}ms",
                prewarm_summary.compiled_program_count, prewarm_summary.elapsed_millis
            );
            ExitCode::SUCCESS
        }
        Err(prewarm_error) => {
            eprintln!("failed to prewarm Neural Engine bundle: {prewarm_error}");
            ExitCode::FAILURE
        }
    }
}
