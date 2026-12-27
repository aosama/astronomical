//! Entry point called by `astronomical-inference-worker` to execute GPU-backed Qwen4 N-gram jobs.

use ngram_database_contract::{NgramWorkerJob, NgramWorkerOutcome};

use crate::error::Qwen4NgramCompilerError;

/// Runs a single GPU-backed [`NgramWorkerJob`] inside the inference worker process, streaming
/// human-readable progress messages and deterministically releasing MLX Unified Memory on exit.
#[cfg(feature = "direct-mlx")]
pub fn execute_ngram_worker_job(
    job: NgramWorkerJob,
    mut on_progress: impl FnMut(&str),
) -> Result<NgramWorkerOutcome, Qwen4NgramCompilerError> {
    use std::path::Path;

    use ngram_database_contract::{NgramWorkerOperation, SqlExecutionOutput};

    use crate::coordinator::Qwen4NgramCompilerSession;

    let writable = job.operation.requires_writable_checkpoint();
    let mut session = Qwen4NgramCompilerSession::open_with_mode(
        &job.model_id,
        Path::new(&job.checkpoint_directory),
        Path::new(&job.catalog_path),
        job.compiler_settings,
        writable,
    )?;
    let (output, mutated_disk_rows) = match job.operation {
        NgramWorkerOperation::ExecuteCommand {
            command,
            budget_mode,
        } => session.execute_command_with_mode(command, budget_mode, &mut on_progress)?,
        NgramWorkerOperation::ContinueRefinements => {
            let (refined_phrase_groups, mutated) =
                session.continue_pending_refinements(&mut on_progress)?;
            (
                SqlExecutionOutput::Refined {
                    refined_phrase_groups,
                },
                mutated,
            )
        }
        NgramWorkerOperation::ProbePhrase { phrase } => (
            SqlExecutionOutput::PhraseProbe(session.probe_phrase(&phrase, &mut on_progress)?),
            false,
        ),
        NgramWorkerOperation::Ablate {
            question,
            max_new_tokens,
        } => (
            SqlExecutionOutput::Ablation(Box::new(session.run_ablation_probe(
                &question,
                max_new_tokens,
                &mut on_progress,
            )?)),
            false,
        ),
        NgramWorkerOperation::Ask {
            question,
            max_new_tokens,
            enable_thinking,
        } => (
            SqlExecutionOutput::InferenceReply(Box::new(session.ask_model(
                &question,
                max_new_tokens,
                enable_thinking,
                &mut on_progress,
            )?)),
            false,
        ),
    };
    session.unload_gpu();
    Ok(NgramWorkerOutcome {
        output,
        mutated_disk_rows,
    })
}

/// Fallback stub when `qwen4-ngram-compiler` is built without `direct-mlx`.
#[cfg(not(feature = "direct-mlx"))]
pub fn execute_ngram_worker_job(
    _job: NgramWorkerJob,
    _on_progress: impl FnMut(&str),
) -> Result<NgramWorkerOutcome, Qwen4NgramCompilerError> {
    Err(Qwen4NgramCompilerError::DirectMlxDisabled)
}
