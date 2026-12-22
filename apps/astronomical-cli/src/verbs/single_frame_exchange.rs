//! Shared one-shot daemon IPC exchange, lifecycle construction, download
//! progress, stdout formatting helpers, and shared daemon-journey error
//! declarations/conversions used across `decide`, `embed`, `respond`, `image`,
//! `speak`, `models`, `quantize`, and `vision`.

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use config::AstronomicalRuntimeInstance;
use ipc_protocol::{DaemonRequest, DaemonResponse};
use tokio::time::timeout;

use crate::DaemonProbe;
use crate::daemon_frame_wait::{
    DaemonWaitBounds, DaemonWentSilent, DaemonWorkWatch, await_frame_watching_daemon_work,
};
use crate::model_lifecycle::{ModelLifecycle, ModelLifecycleError};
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

/// Builds the shared daemon probe and model lifecycle from a verb's
/// connection and download-wait parameters.
pub(crate) fn build_model_lifecycle(
    candidate_socket_paths: &[PathBuf],
    request_timeout: Duration,
    runtime_instance: AstronomicalRuntimeInstance,
    download_stall_bound: Duration,
    download_poll_interval: Duration,
) -> ModelLifecycle {
    ModelLifecycle {
        daemon_probe: DaemonProbe {
            candidate_socket_paths: candidate_socket_paths.to_vec(),
            request_timeout,
            runtime_instance,
        },
        download_stall_bound,
        download_poll_interval,
    }
}

/// Ensures `model_id` is downloaded locally while overwriting a single progress
/// status line on `stderr`.
pub(crate) async fn ensure_downloaded_with_stderr_progress(
    model_lifecycle: &ModelLifecycle,
    model_id: &str,
    stderr: &mut dyn Write,
) -> Result<String, ModelLifecycleError> {
    model_lifecycle
        .ensure_downloaded(model_id, &mut |progress_line: &str| {
            let _ = write!(stderr, "\r{progress_line}");
            let _ = stderr.flush();
        })
        .await
}

/// Serializes `document` as compact JSON followed by a trailing newline and
/// flushes `stdout` for line-oriented pipelines.
pub(crate) fn write_compact_json_line<Document: serde::Serialize>(
    stdout: &mut dyn Write,
    document: &Document,
    serialization_failure_message: &str,
) -> Result<(), String> {
    let serialized_document = serde_json::to_string(document)
        .map_err(|_serialization_error| serialization_failure_message.to_owned())?;
    stdout
        .write_all(serialized_document.as_bytes())
        .and_then(|()| stdout.write_all(b"\n"))
        .and_then(|()| stdout.flush())
        .map_err(|output_error| output_error.to_string())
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

/// Declares a one-shot daemon verb error enum with the six daemon/lifecycle
/// variants shared by `decide`, `embed`, `image`, `speak`, `respond`, and
/// `models`, plus any verb-specific variants.
macro_rules! define_daemon_journey_error {
    (
        $(#[$enum_meta:meta])*
        pub enum $error_type:ident (rejected = $rejected_variant:ident) {
            $(
                $(#[$variant_meta:meta])*
                $variant_name:ident $( { $($field_name:ident : $field_type:ty),* $(,)? } )?
            ),* $(,)?
        }
    ) => {
        $(#[$enum_meta])*
        #[derive(::thiserror::Error)]
        pub enum $error_type {
            #[error("{disclosure}")]
            DaemonNotRunning { disclosure: String },
            #[error("The Astronomical worker is not ready yet — retry in a moment.")]
            WorkerNotReady,
            #[error("{reason}")]
            ModelUnavailable { reason: String },
            #[error("the model download failed: {reason}")]
            DownloadFailed { reason: String },
            #[error("The daemon declined the request: {reason}")]
            $rejected_variant { reason: String },
            #[error("The daemon stopped responding.")]
            DaemonStoppedResponding,
            $(
                $(#[$variant_meta])*
                $variant_name $( { $($field_name : $field_type),* } )?,
            )*
        }
    };
}

pub(crate) use {
    define_daemon_journey_error, impl_daemon_journey_error_conversions,
    impl_daemon_silent_conversion,
};
