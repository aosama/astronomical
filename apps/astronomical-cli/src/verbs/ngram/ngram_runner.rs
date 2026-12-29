//! Unix-socket IPC runner for `astronomical ngram` with TTY-aware 5-step progress bar,
//! live spinner, and smoothed overall ETA reporting on `stderr`.

use std::{
    io::Write,
    path::PathBuf,
    time::{Duration, Instant},
};

use config::AstronomicalRuntimeInstance;
use ipc_protocol::{DaemonRequest, DaemonResponse};
use thiserror::Error;
use tokio::time::{interval, timeout};

use crate::DaemonProbe;
use crate::transport::ipc::DaemonProbeError;
use crate::verbs::ngram::ngram_arguments::NgramArguments;
use crate::verbs::ngram::ngram_formatting::format_ngram_output;
use crate::verbs::ngram::ngram_progress::{NgramCliProgressTracker, NgramProgressMode};

const TTY_SPINNER_TICK_INTERVAL: Duration = Duration::from_millis(250);

/// Collaborators injected into [`run_ngram`] so tests can supply stub sockets and buffers.
pub struct NgramDependencies<'a> {
    pub candidate_socket_paths: Vec<PathBuf>,
    pub runtime_instance: AstronomicalRuntimeInstance,
    pub stdout: &'a mut dyn Write,
    pub stderr: &'a mut dyn Write,
    pub stderr_is_tty: bool,
    pub connect_timeout: Duration,
    pub stage_timeout: Duration,
}

/// Operational failures reported by `astronomical ngram`.
#[derive(Debug, Error)]
pub enum NgramError {
    #[error("{disclosure}")]
    DaemonNotRunning { disclosure: String },
    #[error("The daemon stopped responding during the N-gram request.")]
    DaemonStoppedResponding,
    #[error("{reason}")]
    Failed { reason: String },
    #[error("Could not write output: {cause}")]
    OutputIo { cause: String },
}

impl From<DaemonProbeError> for NgramError {
    fn from(probe_error: DaemonProbeError) -> Self {
        match probe_error {
            DaemonProbeError::DaemonNotRunning { disclosure } => {
                Self::DaemonNotRunning { disclosure }
            }
            DaemonProbeError::DaemonStoppedResponding => Self::DaemonStoppedResponding,
            DaemonProbeError::DaemonRejected { reason } => Self::Failed { reason },
        }
    }
}

/// Executes an `astronomical ngram` command over the instance Unix socket, streaming
/// formatted progress bars and ETA updates to `stderr` and final results to `stdout`.
pub async fn run_ngram(
    arguments: &NgramArguments,
    dependencies: &mut NgramDependencies<'_>,
) -> Result<(), NgramError> {
    let probe = DaemonProbe {
        candidate_socket_paths: dependencies.candidate_socket_paths.clone(),
        request_timeout: dependencies.connect_timeout,
        runtime_instance: dependencies.runtime_instance,
    };
    let mut client = probe.connect().await?;
    let request = DaemonRequest::NgramDatabase {
        model: arguments.model_id.clone(),
        action: arguments.action.clone(),
    };
    timeout(dependencies.connect_timeout, client.send_request(&request))
        .await
        .map_err(|_| NgramError::DaemonStoppedResponding)?
        .map_err(|_| NgramError::DaemonStoppedResponding)?;

    let started_at = Instant::now();
    let mode = NgramProgressMode::for_action(&arguments.action);
    let mut tracker = NgramCliProgressTracker::new(mode, dependencies.stderr_is_tty);
    if let Some(initial_line) = tracker.render_initial(&arguments.action) {
        write_progress_chunk(dependencies.stderr, &initial_line)?;
    }
    receive_ngram_responses(
        &mut client,
        arguments,
        dependencies,
        &mut tracker,
        started_at,
    )
    .await
}

async fn receive_ngram_responses(
    client: &mut ipc_protocol::DaemonIpcClient,
    arguments: &NgramArguments,
    dependencies: &mut NgramDependencies<'_>,
    tracker: &mut NgramCliProgressTracker,
    started_at: Instant,
) -> Result<(), NgramError> {
    let mut last_frame_at = Instant::now();
    let mut spinner = interval(TTY_SPINNER_TICK_INTERVAL);
    spinner.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    loop {
        let next_response = read_next_frame_with_spinner(
            client,
            dependencies,
            tracker,
            started_at,
            &mut last_frame_at,
            &mut spinner,
        )
        .await?;
        match next_response {
            DaemonResponse::NgramDatabaseProgress { message } => {
                if let Some(rendered) = tracker.on_progress_message(&message, started_at.elapsed())
                {
                    write_progress_chunk(dependencies.stderr, &rendered)?;
                }
            }
            DaemonResponse::NgramDatabaseCompleted { model, output, .. } => {
                if let Some(done_line) = tracker.render_completed(&output, started_at.elapsed()) {
                    write_progress_chunk(dependencies.stderr, &done_line)?;
                }
                format_ngram_output(&model, &output, &arguments.display, dependencies.stdout)
                    .map_err(|err| NgramError::OutputIo {
                        cause: err.to_string(),
                    })?;
                return Ok(());
            }
            DaemonResponse::NgramDatabaseFailed { reason }
            | DaemonResponse::GenerationRejected { reason }
            | DaemonResponse::RequestRejected { reason } => {
                if let Some(fail_line) = tracker.render_failed(started_at.elapsed()) {
                    write_progress_chunk(dependencies.stderr, &fail_line)?;
                }
                return Err(NgramError::Failed { reason });
            }
            _ => return Err(NgramError::DaemonStoppedResponding),
        }
    }
}

async fn read_next_frame_with_spinner(
    client: &mut ipc_protocol::DaemonIpcClient,
    dependencies: &mut NgramDependencies<'_>,
    tracker: &mut NgramCliProgressTracker,
    started_at: Instant,
    last_frame_at: &mut Instant,
    spinner: &mut tokio::time::Interval,
) -> Result<DaemonResponse, NgramError> {
    if !dependencies.stderr_is_tty {
        let frame = timeout(dependencies.stage_timeout, client.next_response())
            .await
            .map_err(|_| NgramError::DaemonStoppedResponding)?
            .map_err(|_| NgramError::DaemonStoppedResponding)?;
        *last_frame_at = Instant::now();
        return frame.ok_or(NgramError::DaemonStoppedResponding);
    }
    loop {
        let remaining = dependencies
            .stage_timeout
            .saturating_sub(last_frame_at.elapsed());
        if remaining.is_zero() {
            return Err(NgramError::DaemonStoppedResponding);
        }
        tokio::select! {
            frame_result = timeout(remaining, client.next_response()) => {
                let frame = frame_result
                    .map_err(|_| NgramError::DaemonStoppedResponding)?
                    .map_err(|_| NgramError::DaemonStoppedResponding)?;
                *last_frame_at = Instant::now();
                return frame.ok_or(NgramError::DaemonStoppedResponding);
            }
            _ = spinner.tick() => {
                if let Some(tick_line) = tracker.on_spinner_tick(started_at.elapsed()) {
                    write_progress_chunk(dependencies.stderr, &tick_line)?;
                }
            }
        }
    }
}

fn write_progress_chunk(stderr: &mut dyn Write, text: &str) -> Result<(), NgramError> {
    stderr
        .write_all(text.as_bytes())
        .map_err(|err| NgramError::OutputIo {
            cause: err.to_string(),
        })?;
    stderr.flush().map_err(|err| NgramError::OutputIo {
        cause: err.to_string(),
    })
}
