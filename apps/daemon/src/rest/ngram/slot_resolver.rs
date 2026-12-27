//! Discovers installed Qwen4 N-gram models, resolves isolated [`WritableCloneSlot`] paths,
//! and synchronizes Astronomical's serving catalog and `astro_ssd_prompt_cache` on mutations.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, RwLock};

use config::DiscoveredModel;
use ipc_protocol::RequestId;
use ngram_database_contract::{
    FactCompilerSettings, NgramModelSlotSummary, NgramWorkerJob, NgramWorkerOperation,
    NgramWorkerOutcome,
};
use qwen4_ngram_store::config::is_qwen4_ngram_model_directory;
use qwen4_ngram_store::writable_clone::WritableCloneSlot;

use crate::WorkerHandle;
use crate::application::{ApplicationState, allocate_chat_request_id};
use crate::config::config_reload::ResolvedRuntimeConfig;
use crate::worker::ngram_database::NgramJobStreamItem;

/// Error classifying why an N-gram model slot or worker job could not run.
#[derive(Clone, Debug)]
pub(crate) enum NgramServiceError {
    BadRequest(String),
    NotFound(String),
    Unavailable(String),
    Internal(String),
}

/// Shared execution handles used by both REST and Unix IPC N-gram handlers.
#[derive(Clone)]
pub(crate) struct NgramExecutionHandles {
    pub state_directory: PathBuf,
    pub discovered_models: Vec<DiscoveredModel>,
    pub reloadable_config: Option<Arc<RwLock<ResolvedRuntimeConfig>>>,
    pub configured_config_snapshot: Option<Arc<RwLock<ResolvedRuntimeConfig>>>,
    pub worker_control: Option<WorkerHandle>,
    pub next_request_id: Arc<AtomicU64>,
}

impl NgramExecutionHandles {
    pub(crate) fn from_application_state(app_state: &ApplicationState) -> Self {
        let state_directory = app_state
            .ngram_state_directory_override
            .clone()
            .or_else(|| {
                app_state
                    .runtime_config_resolver
                    .as_ref()
                    .map(|resolver| resolver.state_directory().to_path_buf())
            })
            .unwrap_or_else(|| {
                std::env::temp_dir().join(format!(
                    "astronomical-ngram-{}",
                    app_state.completion_id_namespace
                ))
            });
        Self {
            state_directory,
            discovered_models: app_state.discovered_models_snapshot(),
            reloadable_config: app_state.reloadable_config.clone(),
            configured_config_snapshot: app_state.configured_config_snapshot.clone(),
            worker_control: app_state.worker_control.clone(),
            next_request_id: Arc::clone(&app_state.next_chat_request_id),
        }
    }
}

/// Lists all installed Qwen4 N-gram-capable models and their writable clone summaries.
pub(crate) fn list_ngram_model_slots(
    state_directory: &Path,
    discovered_models: &[DiscoveredModel],
) -> Result<Vec<NgramModelSlotSummary>, NgramServiceError> {
    let mut summaries = Vec::new();
    for model in discovered_models {
        if is_qwen4_ngram_model_directory(&model.model_directory) {
            let slot = WritableCloneSlot::resolve(
                state_directory,
                &model.model_id,
                &model.model_directory,
            );
            let summary = slot
                .summarize()
                .map_err(|err| NgramServiceError::Internal(err.to_string()))?;
            summaries.push(summary);
        }
    }
    Ok(summaries)
}

/// Resolves a requested or default installed Qwen4 N-gram model to its [`WritableCloneSlot`].
pub(crate) fn resolve_ngram_slot(
    state_directory: &Path,
    discovered_models: &[DiscoveredModel],
    requested_model: Option<&str>,
) -> Result<WritableCloneSlot, NgramServiceError> {
    let qwen4_models: Vec<&DiscoveredModel> = discovered_models
        .iter()
        .filter(|model| is_qwen4_ngram_model_directory(&model.model_directory))
        .collect();
    if qwen4_models.is_empty() {
        return Err(NgramServiceError::NotFound(
            "no Qwen4 Layer-1 PLE N-gram model is currently installed".to_owned(),
        ));
    }
    let trimmed_request = requested_model.map(str::trim).filter(|id| !id.is_empty());
    let chosen = match trimmed_request {
        None => qwen4_models[0],
        Some(requested_id) => {
            let known_ids: Vec<&str> = discovered_models
                .iter()
                .map(|m| m.model_id.as_str())
                .collect();
            let resolved_id = config::resolve_model_id(requested_id, &known_ids);
            let Some(discovered) = discovered_models
                .iter()
                .find(|m| m.model_id.eq_ignore_ascii_case(resolved_id))
            else {
                return Err(NgramServiceError::NotFound(format!(
                    "model `{requested_id}` is not installed"
                )));
            };
            if !is_qwen4_ngram_model_directory(&discovered.model_directory) {
                return Err(NgramServiceError::BadRequest(format!(
                    "model `{}` does not have a Qwen4 Layer-1 PLE N-gram table",
                    discovered.model_id
                )));
            }
            discovered
        }
    };
    Ok(WritableCloneSlot::resolve(
        state_directory,
        &chosen.model_id,
        &chosen.model_directory,
    ))
}

/// Runs a GPU-backed [`NgramWorkerOperation`] against `slot`, materializing the copy-on-write
/// writable clone first and synchronizing serving state whenever disk rows change.
pub(crate) async fn execute_gpu_ngram_operation(
    handles: &NgramExecutionHandles,
    slot: &WritableCloneSlot,
    operation: NgramWorkerOperation,
    mut on_progress: impl FnMut(String),
) -> Result<(NgramWorkerOutcome, u64), NgramServiceError> {
    let Some(worker_handle) = handles.worker_control.as_ref() else {
        return Err(NgramServiceError::Unavailable(
            "inference worker is unavailable for GPU-backed Qwen4 N-gram execution".to_owned(),
        ));
    };
    let writable_dir = slot
        .ensure_writable_clone()
        .map_err(|err| NgramServiceError::Internal(err.to_string()))?;
    let raw_id = allocate_chat_request_id(&handles.next_request_id).unwrap_or(1);
    let job = NgramWorkerJob {
        model_id: slot.model_id.clone(),
        writable_checkpoint_directory: writable_dir.display().to_string(),
        catalog_path: slot.catalog_path.display().to_string(),
        compiler_settings: FactCompilerSettings::default(),
        operation,
    };
    let mut stream = worker_handle
        .run_ngram_worker_job(RequestId::new(raw_id), job)
        .await
        .map_err(|start_err| {
            NgramServiceError::Unavailable(crate::ipc::service::generation_start_rejection_reason(
                start_err,
            ))
        })?;
    while let Some(item) = stream.recv().await {
        match item {
            NgramJobStreamItem::Progress(line) => on_progress(line),
            NgramJobStreamItem::Completed {
                outcome,
                elapsed_millis,
            } => {
                if outcome.mutated_disk_rows {
                    sync_serving_after_ngram_mutation(handles, &slot.model_id).await;
                }
                return Ok((outcome, elapsed_millis));
            }
            NgramJobStreamItem::Failed(reason) => {
                return Err(NgramServiceError::BadRequest(reason));
            }
            NgramJobStreamItem::Rejected(start_err) => {
                return Err(NgramServiceError::Unavailable(
                    crate::ipc::service::generation_start_rejection_reason(start_err),
                ));
            }
        }
    }
    Err(NgramServiceError::Unavailable(
        "worker stream closed before completing N-gram operation".to_owned(),
    ))
}

/// Refreshes `RuntimeModelPolicy.model_directory`, unloads any resident copy of `model_id`,
/// and clears `astro_ssd_prompt_cache` for `model_id` so chat immediately reflects edited rows.
pub(crate) async fn sync_serving_after_ngram_mutation(
    handles: &NgramExecutionHandles,
    model_id: &str,
) {
    let mut updated_catalog = None;
    if let Some(reloadable) = handles.reloadable_config.as_ref()
        && let Ok(mut guard) = reloadable.write()
    {
        updated_catalog = guard.refresh_ngram_serving_directory(&handles.state_directory, model_id);
    }
    if let Some(configured) = handles.configured_config_snapshot.as_ref()
        && let Ok(mut guard) = configured.write()
    {
        let _ = guard.refresh_ngram_serving_directory(&handles.state_directory, model_id);
    }
    let Some(worker_handle) = handles.worker_control.as_ref() else {
        return;
    };
    if let Some(catalog) = updated_catalog {
        let _ = worker_handle.update_model_policy_catalog(catalog).await;
    }
    let is_target_loaded = crate::ChatGenerationExecutor::worker_health_snapshot(worker_handle)
        .ready_model_id
        .as_deref()
        == Some(model_id);
    if is_target_loaded {
        let _ = worker_handle.unload_model().await;
    }
    let _ = worker_handle
        .clear_astro_ssd_prompt_cache(Some(model_id.to_owned()))
        .await;
}

/// Spawns asynchronous background refinement when a foreground-budgeted SQL compile returns `Refining`.
pub(crate) fn spawn_background_refinement(handles: NgramExecutionHandles, slot: WritableCloneSlot) {
    tokio::spawn(async move {
        let result = execute_gpu_ngram_operation(
            &handles,
            &slot,
            NgramWorkerOperation::ContinueRefinements,
            |progress| tracing::info!(model_id = %slot.model_id, "{progress}"),
        )
        .await;
        if let Err(err) = result {
            tracing::warn!(model_id = %slot.model_id, error = ?err, "background N-gram refinement stopped");
        }
    });
}
