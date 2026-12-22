//! Shared single-shot daemon IPC exchange, stdout helpers, and lifecycle error
//! conversions used across `decide`, `embed`, `respond`, `image`, `speak`,
//! `quantize`, and `vision`.

use std::io::{self, Write};
use std::path::Path;

use ipc_protocol::{DaemonRequest, DaemonResponse};
use tokio::time::timeout;

use crate::DaemonProbe;
use crate::daemon_frame_wait::{
    DaemonWaitBounds, DaemonWentSilent, DaemonWorkWatch, await_frame_watching_daemon_work,
};
use crate::transport::ipc::DaemonProbeError;

/// Failure while connecting, sending a single request, or awaiting its terminal
/// response frame from the daemon.
pub(crate) enum SingleFrameExchangeFailure {
    Probe(DaemonProbeError),
    DaemonStoppedResponding,
}

impl From<DaemonProbeError> for SingleFrameExchangeFailure {
    fn from(probe_error: DaemonProbeError) -> Self {
        Self::Probe(probe_error)
    }
}

impl From<DaemonWentSilent> for SingleFrameExchangeFailure {
    fn from(_daemon_went_silent: DaemonWentSilent) -> Self {
        Self::DaemonStoppedResponding
    }
}

/// Connects to the resident daemon, transmits `daemon_request` within
/// `wait_bounds.silence_bound`, and waits for the single terminal frame while
/// watching daemon load/work progress on `stderr`.
pub(crate) async fn send_request_and_await_terminal_frame(
    daemon_probe: &DaemonProbe,
    daemon_request: &DaemonRequest,
    wait_bounds: DaemonWaitBounds,
    stderr: &mut dyn Write,
) -> Result<DaemonResponse, SingleFrameExchangeFailure> {
    let mut daemon_client = daemon_probe.connect().await?;
    match timeout(
        wait_bounds.silence_bound,
        daemon_client.send_request(daemon_request),
    )
    .await
    {
        Ok(Ok(())) => {}
        Ok(Err(_)) | Err(_) => return Err(SingleFrameExchangeFailure::DaemonStoppedResponding),
    }
    let frame_outcome = await_frame_watching_daemon_work(
        daemon_client.next_response(),
        daemon_probe,
        wait_bounds,
        &mut DaemonWorkWatch::default(),
        stderr,
    )
    .await?;
    match frame_outcome {
        Ok(Some(terminal_response)) => Ok(terminal_response),
        Ok(None) | Err(_) => Err(SingleFrameExchangeFailure::DaemonStoppedResponding),
    }
}

/// Serializes `document` as pretty-printed JSON followed by a trailing newline.
pub(crate) fn write_pretty_json_line<Document: serde::Serialize>(
    document: &Document,
    output: &mut dyn Write,
) -> io::Result<()> {
    serde_json::to_writer_pretty(&mut *output, document)?;
    writeln!(output)
}

/// Prints a saved file path on `stdout` and flushes it for scripting pipelines.
pub(crate) fn write_saved_output_path(
    stdout: &mut dyn Write,
    saved_path: &Path,
) -> Result<(), String> {
    writeln!(stdout, "{}", saved_path.display())
        .and_then(|()| stdout.flush())
        .map_err(|output_error| output_error.to_string())
}

/// Implements `From<DaemonProbeError>`, `From<ModelLifecycleError>`, and
/// guidance-preserving `Debug` for one-shot daemon verb error enums that share
/// `DaemonNotRunning`, `WorkerNotReady`, `DaemonStoppedResponding`,
/// `ModelUnavailable`, and `DownloadFailed` variants.
macro_rules! impl_daemon_journey_error_conversions {
    ($error_type:ident) => {
        $crate::verbs::single_frame_exchange::impl_daemon_journey_error_conversions!(
            $error_type,
            probe_rejected = DownloadFailed
        );
    };
    ($error_type:ident, with_silent) => {
        $crate::verbs::single_frame_exchange::impl_daemon_journey_error_conversions!(
            $error_type,
            probe_rejected = DownloadFailed
        );
        $crate::verbs::single_frame_exchange::impl_daemon_silent_conversion!(
            $error_type,
            with_silent
        );
    };
    ($error_type:ident, probe_rejected = $probe_rejected_variant:ident) => {
        impl From<$crate::transport::ipc::DaemonProbeError> for $error_type {
            fn from(probe_error: $crate::transport::ipc::DaemonProbeError) -> Self {
                match probe_error {
                    $crate::transport::ipc::DaemonProbeError::DaemonNotRunning { disclosure } => {
                        Self::DaemonNotRunning { disclosure }
                    }
                    $crate::transport::ipc::DaemonProbeError::DaemonStoppedResponding => {
                        Self::DaemonStoppedResponding
                    }
                    $crate::transport::ipc::DaemonProbeError::DaemonRejected { reason } => {
                        Self::$probe_rejected_variant { reason }
                    }
                }
            }
        }

        impl From<$crate::model_lifecycle::ModelLifecycleError> for $error_type {
            fn from(lifecycle_error: $crate::model_lifecycle::ModelLifecycleError) -> Self {
                match lifecycle_error {
                    $crate::model_lifecycle::ModelLifecycleError::DaemonNotRunning {
                        disclosure,
                    } => Self::DaemonNotRunning { disclosure },
                    $crate::model_lifecycle::ModelLifecycleError::WorkerNotReady => {
                        Self::WorkerNotReady
                    }
                    $crate::model_lifecycle::ModelLifecycleError::DaemonStoppedResponding => {
                        Self::DaemonStoppedResponding
                    }
                    $crate::model_lifecycle::ModelLifecycleError::ModelUnavailable { reason } => {
                        Self::ModelUnavailable { reason }
                    }
                    $crate::model_lifecycle::ModelLifecycleError::DownloadFailed { reason } => {
                        Self::DownloadFailed { reason }
                    }
                }
            }
        }

        impl std::fmt::Debug for $error_type {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str(&self.to_string())
            }
        }
    };
}

macro_rules! impl_daemon_silent_conversion {
    ($error_type:ident, with_silent) => {
        impl From<$crate::daemon_frame_wait::DaemonWentSilent> for $error_type {
            fn from(_daemon_went_silent: $crate::daemon_frame_wait::DaemonWentSilent) -> Self {
                Self::DaemonStoppedResponding
            }
        }

        impl From<$crate::verbs::single_frame_exchange::SingleFrameExchangeFailure>
            for $error_type
        {
            fn from(
                exchange_failure: $crate::verbs::single_frame_exchange::SingleFrameExchangeFailure,
            ) -> Self {
                match exchange_failure {
                    $crate::verbs::single_frame_exchange::SingleFrameExchangeFailure::Probe(
                        probe_error,
                    ) => Self::from(probe_error),
                    $crate::verbs::single_frame_exchange::SingleFrameExchangeFailure::DaemonStoppedResponding => {
                        Self::DaemonStoppedResponding
                    }
                }
            }
        }
    };
}

pub(crate) use {impl_daemon_journey_error_conversions, impl_daemon_silent_conversion};
