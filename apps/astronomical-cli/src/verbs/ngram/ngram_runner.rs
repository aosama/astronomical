//! Unix-socket IPC runner for `astronomical ngram`.

use std::{io::Write, path::PathBuf, time::Duration};

use config::AstronomicalRuntimeInstance;
use ipc_protocol::{DaemonRequest, DaemonResponse};
use thiserror::Error;
use tokio::time::timeout;

use crate::DaemonProbe;
use crate::transport::ipc::DaemonProbeError;
use crate::verbs::ngram::ngram_arguments::NgramArguments;
use crate::verbs::ngram::ngram_formatting::format_ngram_output;

/// Collaborators injected into [`run_ngram`] so tests can supply stub sockets and buffers.
pub struct NgramDependencies<'a> {
    pub candidate_socket_paths: Vec<PathBuf>,
    pub runtime_instance: AstronomicalRuntimeInstance,
    pub stdout: &'a mut dyn Write,
    pub stderr: &'a mut dyn Write,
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
/// compilation/verification progress lines to `stderr` and formatting the result on `stdout`.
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

    loop {
        let next_frame = timeout(dependencies.stage_timeout, client.next_response())
            .await
            .map_err(|_| NgramError::DaemonStoppedResponding)?
            .map_err(|_| NgramError::DaemonStoppedResponding)?;
        let Some(response) = next_frame else {
            return Err(NgramError::DaemonStoppedResponding);
        };
        match response {
            DaemonResponse::NgramDatabaseProgress { message } => {
                writeln!(dependencies.stderr, "{message}").map_err(|err| NgramError::OutputIo {
                    cause: err.to_string(),
                })?;
            }
            DaemonResponse::NgramDatabaseCompleted { model, output, .. } => {
                format_ngram_output(&model, &output, arguments.output_json, dependencies.stdout)
                    .map_err(|err| NgramError::OutputIo {
                        cause: err.to_string(),
                    })?;
                return Ok(());
            }
            DaemonResponse::NgramDatabaseFailed { reason }
            | DaemonResponse::GenerationRejected { reason }
            | DaemonResponse::RequestRejected { reason } => {
                return Err(NgramError::Failed { reason });
            }
            _ => return Err(NgramError::DaemonStoppedResponding),
        }
    }
}
