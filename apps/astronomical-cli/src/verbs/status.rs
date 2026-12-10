//! The `astronomical status` verb: worker state, resident model and whether it
//! drafts, effective default model, and the active download job, if any.

use std::{fmt::Write as _, io::Write, path::PathBuf, time::Duration};

use config::AstronomicalRuntimeInstance;

use ipc_protocol::{DaemonDownloadJob, DaemonWorkerStatus};

use crate::transport::ipc::DaemonProbeError;
use crate::{
    DaemonProbe,
    formatting::{
        MODEL_LOAD_LINE, format_gigabytes, render_draft_model, render_neural_engine_prefill,
        render_reply_drafting,
    },
    transport::ipc::DaemonStatusSnapshot,
};
use thiserror::Error;

/// Collaborators the status verb needs, injected so tests can stub them.
pub struct StatusDependencies<'a> {
    /// Instance sockets to try, most preferred first.
    pub candidate_socket_paths: Vec<PathBuf>,
    /// Channel these sockets belong to: carried into the not-running
    /// disclosure so the failure names whose daemon is down.
    pub runtime_instance: AstronomicalRuntimeInstance,
    /// Where the status report goes.
    pub stdout: &'a mut dyn Write,
    /// Bound for each protocol exchange.
    pub request_timeout: Duration,
}

/// Runs the status journey against the resident daemon.
pub async fn run_status(
    status_dependencies: &mut StatusDependencies<'_>,
) -> Result<(), StatusError> {
    let daemon_probe = DaemonProbe {
        candidate_socket_paths: status_dependencies.candidate_socket_paths.clone(),
        request_timeout: status_dependencies.request_timeout,
        runtime_instance: status_dependencies.runtime_instance,
    };
    let status_snapshot = daemon_probe.status_snapshot().await?;
    let active_download_job = daemon_probe.download_status().await?;
    let mut report = String::new();
    let _ = writeln!(
        report,
        "worker:   {}",
        render_worker_status(&status_snapshot)
    );
    write_model_load_line(&mut report, &status_snapshot);
    write_unloading_line(&mut report, &status_snapshot);
    write_neural_engine_line(&mut report, &status_snapshot);
    write_drafter_line(&mut report, &status_snapshot);
    let _ = writeln!(
        report,
        "default:  {}",
        status_snapshot
            .default_model_id
            .as_deref()
            .unwrap_or("none")
    );
    let _ = writeln!(
        report,
        "download: {}",
        render_download_line(active_download_job.as_ref())
    );
    status_dependencies
        .stdout
        .write_all(report.as_bytes())
        .map_err(|output_error| StatusError::StdoutUnwritable {
            cause: output_error.to_string(),
        })
}

fn render_worker_status(status_snapshot: &DaemonStatusSnapshot) -> String {
    let worker_state = match status_snapshot.worker_status {
        DaemonWorkerStatus::Ready => "ready",
        DaemonWorkerStatus::Loading => "loading",
        DaemonWorkerStatus::Unloading => "unloading",
        DaemonWorkerStatus::Unavailable => "unavailable",
    };
    match resident_model_id(status_snapshot) {
        Some(ready_model_id) => format!("{worker_state} (resident: {ready_model_id})"),
        None => worker_state.to_owned(),
    }
}

/// The worker drops the previous model before loading the next, while the daemon
/// still names it until the swap ends, so naming it during a load would be false.
/// While unloading, the model being freed is not resident either.
fn resident_model_id(status_snapshot: &DaemonStatusSnapshot) -> Option<&str> {
    if status_snapshot.model_load_in_flight.is_some()
        || status_snapshot.worker_status == DaemonWorkerStatus::Unloading
    {
        return None;
    }
    status_snapshot.ready_model_id.as_deref()
}

/// Only while an unload runs, so an idle status keeps its usual lines.
fn write_unloading_line(report: &mut String, status_snapshot: &DaemonStatusSnapshot) {
    if status_snapshot.worker_status != DaemonWorkerStatus::Unloading {
        return;
    }
    match &status_snapshot.unloading_model_id {
        Some(unloading_model_id) => {
            let _ = writeln!(report, "unloading: {unloading_model_id}");
        }
        None => {
            let _ = writeln!(report, "unloading: the model");
        }
    }
}

/// Only while a load runs, so an idle status keeps its usual three lines.
fn write_model_load_line(report: &mut String, status_snapshot: &DaemonStatusSnapshot) {
    let Some(model_load_in_flight) = &status_snapshot.model_load_in_flight else {
        return;
    };
    match &model_load_in_flight.model_id {
        Some(loading_model_id) => {
            let _ = writeln!(report, "loading:  {loading_model_id}: {MODEL_LOAD_LINE}");
        }
        None => {
            let _ = writeln!(report, "loading:  {MODEL_LOAD_LINE}");
        }
    }
}

/// Only for a user who enabled the setting, so everyone else keeps the usual lines.
fn write_neural_engine_line(report: &mut String, status_snapshot: &DaemonStatusSnapshot) {
    let Some(neural_engine_prefill) = &status_snapshot.neural_engine_prefill else {
        return;
    };
    if let Some(neural_engine_line) = render_neural_engine_prefill(neural_engine_prefill) {
        let _ = writeln!(report, "neural engine:  {neural_engine_line}");
    }
}

/// Only once a loaded model has reported, and not mid-load, when the
/// previous model's report no longer describes anything.
fn write_drafter_line(report: &mut String, status_snapshot: &DaemonStatusSnapshot) {
    if status_snapshot.model_load_in_flight.is_some() {
        return;
    }
    if let Some(draft_model) = &status_snapshot.draft_model {
        let _ = writeln!(report, "drafter:  {}", render_draft_model(draft_model));
    }
    if let Some(reply_drafting) = &status_snapshot.last_reply_drafting {
        let _ = writeln!(
            report,
            "          {}",
            render_reply_drafting(reply_drafting)
        );
    }
}

fn render_download_line(active_download_job: Option<&DaemonDownloadJob>) -> String {
    match active_download_job {
        None => "none".to_owned(),
        Some(active_download_job) => {
            if let Some(download_error) = &active_download_job.error {
                return format!(
                    "{} (failed: {download_error})",
                    active_download_job.huggingface_id
                );
            }
            if active_download_job.bytes_total == 0 {
                return format!(
                    "{} ({})",
                    active_download_job.huggingface_id, active_download_job.state
                );
            }
            format!(
                "{} — {} {} GB / {} GB",
                active_download_job.huggingface_id,
                active_download_job.state,
                format_gigabytes(active_download_job.bytes_completed),
                format_gigabytes(active_download_job.bytes_total),
            )
        }
    }
}

/// Failures of the `status` verb after arguments have parsed. These exit 1.
#[derive(Error)]
pub enum StatusError {
    #[error("{disclosure}")]
    DaemonNotRunning { disclosure: String },
    #[error("The daemon stopped responding.")]
    DaemonStoppedResponding,
    #[error("Could not write the status report to standard output: {cause}")]
    StdoutUnwritable { cause: String },
}

impl From<DaemonProbeError> for StatusError {
    fn from(probe_error: DaemonProbeError) -> Self {
        match probe_error {
            DaemonProbeError::DaemonNotRunning { disclosure } => {
                StatusError::DaemonNotRunning { disclosure }
            }
            DaemonProbeError::DaemonStoppedResponding | DaemonProbeError::DaemonRejected { .. } => {
                StatusError::DaemonStoppedResponding
            }
        }
    }
}

impl std::fmt::Debug for StatusError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.to_string())
    }
}
