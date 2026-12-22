//! The `astronomical models` verb: list installed models, show the release
//! catalog, show or persist the effective default model, and drive a
//! download with live progress. Report data goes to stdout; download
//! progress goes to stderr. `models programs` needs no daemon, so it is its own
//! command in `model_programs`.

use std::{fmt::Write as _, io::Write, path::PathBuf, time::Duration};

use config::AstronomicalRuntimeInstance;

use ipc_protocol::{DaemonCatalogEntry, DaemonListedModel};

use crate::formatting::format_gigabytes;
use crate::verbs::single_frame_exchange::{
    build_model_lifecycle, define_daemon_journey_error, ensure_downloaded_with_stderr_progress,
    impl_daemon_journey_error_conversions,
};

/// Collaborators the models verb needs, injected so tests can stub them.
pub struct ModelsDependencies<'a> {
    /// Instance sockets to try, most preferred first.
    pub candidate_socket_paths: Vec<PathBuf>,
    /// Channel these sockets belong to: carried into the not-running
    /// disclosure so the failure names whose daemon is down.
    pub runtime_instance: AstronomicalRuntimeInstance,
    /// Where the report data goes.
    pub stdout: &'a mut dyn Write,
    /// Where download progress goes.
    pub stderr: &'a mut dyn Write,
    /// Bound for each protocol exchange.
    pub request_timeout: Duration,
    /// How long a download may go without any change before the wait gives up.
    pub download_stall_bound: Duration,
    /// Wait between download status polls.
    pub download_poll_interval: Duration,
}

/// Runs one models subcommand against the resident daemon.
pub async fn run_models(
    models_command: &ModelsCommand,
    models_dependencies: &mut ModelsDependencies<'_>,
) -> Result<(), ModelsError> {
    let model_lifecycle = build_model_lifecycle(
        &models_dependencies.candidate_socket_paths,
        models_dependencies.request_timeout,
        models_dependencies.runtime_instance,
        models_dependencies.download_stall_bound,
        models_dependencies.download_poll_interval,
    );
    match models_command {
        ModelsCommand::List => {
            let installed_models = model_lifecycle.daemon_probe.models_list().await?;
            write_installed_models(models_dependencies.stdout, &installed_models)
        }
        ModelsCommand::Supported => {
            let catalog_entries = model_lifecycle.daemon_probe.catalog().await?;
            write_catalog(models_dependencies.stdout, &catalog_entries)
        }
        ModelsCommand::Default { model_id } => match model_id {
            Some(model_id) => {
                // Persist the choice only once the model can actually serve:
                // a default pointing at a model this Mac lacks is fetched
                // first, and an id outside the catalog is rejected here.
                let resolved_model_id = ensure_downloaded_with_stderr_progress(
                    &model_lifecycle,
                    model_id,
                    models_dependencies.stderr,
                )
                .await?;
                let persisted_model_id = model_lifecycle
                    .daemon_probe
                    .default_model_set(&resolved_model_id)
                    .await?;
                writeln!(
                    &mut *models_dependencies.stdout,
                    "default model: {persisted_model_id}"
                )
                .map_err(stdout_unwritable)
            }
            None => {
                let status_snapshot = model_lifecycle.daemon_probe.status_snapshot().await?;
                writeln!(
                    &mut *models_dependencies.stdout,
                    "default model: {}",
                    status_snapshot
                        .default_model_id
                        .as_deref()
                        .unwrap_or("none")
                )
                .map_err(stdout_unwritable)
            }
        },
        ModelsCommand::Download { model_id } => {
            let resolved_model_id = ensure_downloaded_with_stderr_progress(
                &model_lifecycle,
                model_id,
                models_dependencies.stderr,
            )
            .await?;
            let _ = writeln!(
                models_dependencies.stderr,
                "\n{resolved_model_id} is available"
            );
            Ok(())
        }
    }
}

fn stdout_unwritable(output_error: std::io::Error) -> ModelsError {
    ModelsError::StdoutUnwritable {
        cause: output_error.to_string(),
    }
}

/// One aligned line per installed model; `*` marks the resident one.
fn write_installed_models(
    stdout: &mut dyn Write,
    installed_models: &[DaemonListedModel],
) -> Result<(), ModelsError> {
    let model_width = installed_models
        .iter()
        .map(|listed_model| listed_model.model_id.len())
        .max()
        .unwrap_or("MODEL".len());
    let mut report = String::new();
    let _ = writeln!(
        report,
        "{:<8} {model:<model_width$} {family_header:<10} {context_header:<10} SIZE",
        "",
        model = "MODEL",
        family_header = "FAMILY",
        context_header = "CONTEXT",
        model_width = model_width,
    );
    for listed_model in installed_models {
        let _ = writeln!(
            report,
            "{marker:<8} {model_id:<model_width$} {family:<10} {context:<10} {size}",
            marker = if listed_model.is_resident { "*" } else { "" },
            model_id = listed_model.model_id,
            family = listed_model.family,
            context = listed_model
                .context_window
                .map(|context_window| context_window.to_string())
                .unwrap_or_default(),
            size = format_gigabytes(listed_model.size_bytes),
            model_width = model_width,
        );
    }
    stdout
        .write_all(report.as_bytes())
        .map_err(|output_error| ModelsError::StdoutUnwritable {
            cause: output_error.to_string(),
        })
}

/// The name the listing prints: the one discovery gave a downloaded copy, and
/// otherwise the model ID the catalog declares, which `models download`
/// accepts. Both are the same leaf name for a catalog model; a copy found under
/// another folder name keeps the name requests must use.
fn catalog_entry_name(catalog_entry: &DaemonCatalogEntry) -> &str {
    catalog_entry
        .requestable_model_id
        .as_deref()
        .unwrap_or(&catalog_entry.model_id)
}

/// One aligned line per catalog entry; STATE is `ready`, the active download
/// state, or `not on this Mac`.
fn write_catalog(
    stdout: &mut dyn Write,
    catalog_entries: &[DaemonCatalogEntry],
) -> Result<(), ModelsError> {
    let model_width = catalog_entries
        .iter()
        .map(|catalog_entry| catalog_entry_name(catalog_entry).len())
        .max()
        .unwrap_or("MODEL".len());
    let mut report = String::new();
    let _ = writeln!(
        report,
        "{model_header:<model_width$} {family_header:<10} {size_header:<8} STATE",
        model_header = "MODEL",
        family_header = "FAMILY",
        size_header = "SIZE",
        model_width = model_width,
    );
    for catalog_entry in catalog_entries {
        let model_id = catalog_entry_name(catalog_entry);
        let entry_state = if catalog_entry.ready_on_this_mac {
            "ready".to_owned()
        } else if let Some(download_state) = &catalog_entry.download_state {
            download_state.clone()
        } else {
            "not on this Mac".to_owned()
        };
        let _ = writeln!(
            report,
            "{model_id:<model_width$} {family:<10} {size:<8} {entry_state}",
            model_id = model_id,
            family = catalog_entry.family,
            size = format_gigabytes(catalog_entry.approximate_size_bytes),
            model_width = model_width,
        );
    }
    stdout
        .write_all(report.as_bytes())
        .map_err(|output_error| ModelsError::StdoutUnwritable {
            cause: output_error.to_string(),
        })
}

define_daemon_journey_error! {
    /// Failures of the `models` verb after arguments have parsed. These exit 1,
    /// except `ModelUnavailable`, which exits 2 as a usage error.
    pub enum ModelsError(rejected = DaemonRejected) {
        #[error("Could not write the model report to standard output: {cause}")]
        StdoutUnwritable { cause: String },
    }
}

impl_daemon_journey_error_conversions!(ModelsError, probe_rejected = DaemonRejected);

// Parsed `astronomical models` invocation.

/// One `astronomical models` subcommand.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ModelsCommand {
    /// Models installed on this Mac.
    List,
    /// The release catalog: what can be downloaded and its local state.
    Supported,
    /// Show the effective default model; with a MODEL_ID, persist it.
    Default { model_id: Option<String> },
    /// Start (or resume) a download and wait, with live progress.
    Download { model_id: String },
}
