//! Discovers installed Qwen4 N-gram models, creates explicit user-named customized N-gram
//! models under `<models_directory>/local/<custom_model_id>`, and refreshes live discovery
//! and `astro_ssd_prompt_cache` state without any implicit background folder redirection.

use std::path::PathBuf;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, RwLock};

use config::DiscoveredModel;
use ipc_protocol::RequestId;
use ngram_database_contract::{
    FactCompilerSettings, NgramModelSlotSummary, NgramWorkerJob, NgramWorkerOperation,
    NgramWorkerOutcome, SqlCommand, SqlExecutionOutput,
};
use qwen4_ngram_store::config::is_qwen4_ngram_model_directory;
use qwen4_ngram_store::disk_inspector::{
    DiskDeleteOutcome, Qwen4DiskNgramInspector, try_delete_facts_on_disk,
};
use qwen4_ngram_store::error::Qwen4NgramStoreError;
use qwen4_ngram_store::writable_clone::{WritableCloneSlot, create_custom_ngram_model};

use crate::WorkerHandle;
use crate::application::{ApplicationState, allocate_chat_request_id};
use crate::config::config_reload::{ResolvedRuntimeConfig, ResolvedRuntimeConfigResolver};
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
    pub models_directory: PathBuf,
    pub discovered_models: Vec<DiscoveredModel>,
    pub runtime_config_resolver: Option<ResolvedRuntimeConfigResolver>,
    pub reloadable_config: Option<Arc<RwLock<ResolvedRuntimeConfig>>>,
    pub configured_config_snapshot: Option<Arc<RwLock<ResolvedRuntimeConfig>>>,
    pub worker_control: Option<WorkerHandle>,
    pub next_request_id: Arc<AtomicU64>,
}

impl NgramExecutionHandles {
    pub(crate) fn from_application_state(app_state: &ApplicationState) -> Self {
        let models_directory = app_state
            .ngram_models_directory_override
            .clone()
            .or_else(|| {
                app_state
                    .runtime_config_resolver
                    .as_ref()
                    .map(|resolver| resolver.instance_paths().models_directory())
            })
            .or_else(|| {
                app_state
                    .library_download_coordinator
                    .as_ref()
                    .map(|coord| coord.models_directory().to_path_buf())
            })
            .unwrap_or_else(|| {
                std::env::temp_dir().join(format!(
                    "astronomical-ngram-models-{}",
                    app_state.completion_id_namespace
                ))
            });
        Self {
            models_directory,
            discovered_models: app_state.discovered_models_snapshot(),
            runtime_config_resolver: app_state.runtime_config_resolver.clone(),
            reloadable_config: app_state.reloadable_config.clone(),
            configured_config_snapshot: app_state.configured_config_snapshot.clone(),
            worker_control: app_state.worker_control.clone(),
            next_request_id: Arc::clone(&app_state.next_chat_request_id),
        }
    }
}

/// Lists all installed Qwen4 N-gram-capable models (both read-only base checkpoints and
/// explicit user-named custom N-gram models), ordering custom N-gram models first.
pub(crate) fn list_ngram_model_slots(
    discovered_models: &[DiscoveredModel],
) -> Result<Vec<NgramModelSlotSummary>, NgramServiceError> {
    let mut summaries = Vec::new();
    for model in discovered_models {
        if is_qwen4_ngram_model_directory(&model.model_directory) {
            let slot = WritableCloneSlot::inspect_model(&model.model_id, &model.model_directory);
            let summary = slot
                .summarize()
                .map_err(|err| NgramServiceError::Internal(err.to_string()))?;
            summaries.push(summary);
        }
    }
    summaries.sort_by(|left, right| {
        right
            .is_custom_ngram_model
            .cmp(&left.is_custom_ngram_model)
            .then_with(|| left.model_id.cmp(&right.model_id))
    });
    Ok(summaries)
}

/// Resolves a requested or default installed Qwen4 N-gram model to its [`WritableCloneSlot`].
pub(crate) fn resolve_ngram_slot(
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
        None => qwen4_models
            .iter()
            .copied()
            .find(|m| {
                WritableCloneSlot::inspect_model(&m.model_id, &m.model_directory)
                    .is_custom_ngram_model
            })
            .unwrap_or(qwen4_models[0]),
        Some(requested_id) => resolve_named_qwen4_model(discovered_models, requested_id)?,
    };
    Ok(WritableCloneSlot::inspect_model(
        &chosen.model_id,
        &chosen.model_directory,
    ))
}

fn resolve_named_qwen4_model<'a>(
    discovered_models: &'a [DiscoveredModel],
    requested_id: &str,
) -> Result<&'a DiscoveredModel, NgramServiceError> {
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
    Ok(discovered)
}

/// Creates a distinct user-named custom N-gram model under `<models_directory>/local/<custom_model_id>`
/// and publishes it immediately to live model discovery and the worker policy catalog.
pub(crate) async fn create_and_publish_custom_ngram_model(
    handles: &NgramExecutionHandles,
    source_model: Option<&str>,
    custom_model_id: &str,
) -> Result<NgramModelSlotSummary, NgramServiceError> {
    let source_slot = resolve_ngram_slot(&handles.discovered_models, source_model)?;
    let trimmed_target = custom_model_id.trim();
    if handles
        .discovered_models
        .iter()
        .any(|model| model.model_id.eq_ignore_ascii_case(trimmed_target))
    {
        return Err(NgramServiceError::BadRequest(format!(
            "a model named `{trimmed_target}` is already installed; choose a distinct name"
        )));
    }
    let created_slot = create_custom_ngram_model(
        &handles.models_directory,
        &source_slot.model_id,
        &source_slot.checkpoint_directory,
        trimmed_target,
    )
    .map_err(|err| NgramServiceError::BadRequest(err.to_string()))?;
    publish_newly_created_model_to_live_discovery(handles).await;
    created_slot
        .summarize()
        .map_err(|err| NgramServiceError::Internal(err.to_string()))
}

async fn publish_newly_created_model_to_live_discovery(handles: &NgramExecutionHandles) {
    let Some(resolver) = handles.runtime_config_resolver.as_ref() else {
        return;
    };
    let Ok(candidate_config) = resolver.load() else {
        return;
    };
    if let Some(worker_handle) = handles.worker_control.as_ref() {
        let _ = worker_handle
            .update_model_policy_catalog(Arc::clone(&candidate_config.model_policy_catalog))
            .await;
    }
    if let Some(reloadable) = handles.reloadable_config.as_ref()
        && let Ok(mut live) = reloadable.write()
    {
        live.discovered_models = candidate_config.discovered_models.clone();
        live.model_policy_catalog = Arc::clone(&candidate_config.model_policy_catalog);
        live.unmatched_model_config_ids = candidate_config.unmatched_model_config_ids.clone();
    }
    if let Some(configured) = handles.configured_config_snapshot.as_ref()
        && let Ok(mut saved) = configured.write()
    {
        saved.discovered_models = candidate_config.discovered_models;
        saved.model_policy_catalog = candidate_config.model_policy_catalog;
        saved.unmatched_model_config_ids = candidate_config.unmatched_model_config_ids;
    }
}

/// Attempts zero-GPU disk execution for `DescribeNgram`, `Select`, and orphan-only `Delete`,
/// returning `Ok(None)` when GPU execution is required.
pub(crate) async fn try_execute_disk_sql_output(
    handles: &NgramExecutionHandles,
    slot: &WritableCloneSlot,
    command: &SqlCommand,
    is_resident: bool,
) -> Result<Option<SqlExecutionOutput>, Qwen4NgramStoreError> {
    try_execute_disk_sql_output_with_progress(handles, slot, command, is_resident, |_| {}).await
}

/// Same as [`try_execute_disk_sql_output`] while emitting human-readable step updates before
/// disk sync or serving-worker `astro_ssd_prompt_cache` invalidation.
pub(crate) async fn try_execute_disk_sql_output_with_progress(
    handles: &NgramExecutionHandles,
    slot: &WritableCloneSlot,
    command: &SqlCommand,
    is_resident: bool,
    mut on_progress: impl FnMut(String),
) -> Result<Option<SqlExecutionOutput>, Qwen4NgramStoreError> {
    match command {
        SqlCommand::DescribeNgram => {
            on_progress("Reading Layer-1 N-gram table metadata from disk…".to_owned());
            let inspector = Qwen4DiskNgramInspector::open_readonly(slot.clone())?;
            Ok(Some(SqlExecutionOutput::Overview(Box::new(
                inspector.overview(is_resident),
            ))))
        }
        SqlCommand::Select { filter } => {
            on_progress("Verifying stored facts against 72-byte shard rows on disk…".to_owned());
            let inspector = Qwen4DiskNgramInspector::open_readonly(slot.clone())?;
            let facts = inspector.select_verified_facts(filter)?;
            Ok(Some(SqlExecutionOutput::Selected { facts }))
        }
        SqlCommand::Delete { filter } => {
            on_progress("Restoring original 72-byte Layer-1 N-gram rows on disk…".to_owned());
            match try_delete_facts_on_disk(slot, filter)? {
                DiskDeleteOutcome::CompletedOnDisk(output) => {
                    on_progress(
                        "[sync 100%] Original shard bytes restored; refreshing serving engine and astro_ssd_prompt_cache…"
                            .to_owned(),
                    );
                    sync_serving_after_ngram_mutation(handles, &slot.model_id).await;
                    Ok(Some(output))
                }
                DiskDeleteOutcome::RequiresGpuRecompile => {
                    on_progress(
                        "Sibling facts share these rows; recompiling remaining facts on GPU…"
                            .to_owned(),
                    );
                    Ok(None)
                }
            }
        }
        _ => Ok(None),
    }
}

/// Runs a GPU-backed [`NgramWorkerOperation`] against `slot`, enforcing custom-model write
/// protection whenever the operation mutates rows on disk.
pub(crate) async fn execute_gpu_ngram_operation(
    handles: &NgramExecutionHandles,
    slot: &WritableCloneSlot,
    operation: NgramWorkerOperation,
    on_progress: impl FnMut(String),
) -> Result<(NgramWorkerOutcome, u64), NgramServiceError> {
    execute_gpu_ngram_operation_with_cancel(
        handles,
        slot,
        operation,
        std::future::pending::<()>(),
        on_progress,
    )
    .await
}

/// Same as [`execute_gpu_ngram_operation`] while cancelling the worker job promptly if
/// `disconnect_signal` resolves (for example when an HTTP NDJSON client closes its connection).
pub(crate) async fn execute_gpu_ngram_operation_with_cancel(
    handles: &NgramExecutionHandles,
    slot: &WritableCloneSlot,
    operation: NgramWorkerOperation,
    disconnect_signal: impl std::future::Future<Output = ()>,
    mut on_progress: impl FnMut(String),
) -> Result<(NgramWorkerOutcome, u64), NgramServiceError> {
    if operation.requires_writable_checkpoint() {
        slot.require_writable_custom_model()
            .map_err(|err| NgramServiceError::BadRequest(err.to_string()))?;
    }
    let Some(worker_handle) = handles.worker_control.as_ref() else {
        return Err(NgramServiceError::Unavailable(
            "inference worker is unavailable for GPU-backed Qwen4 N-gram execution".to_owned(),
        ));
    };
    let raw_id = allocate_chat_request_id(&handles.next_request_id).unwrap_or(1);
    let job = NgramWorkerJob {
        model_id: slot.model_id.clone(),
        checkpoint_directory: slot.checkpoint_directory.display().to_string(),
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
    tokio::pin!(disconnect_signal);
    loop {
        let next_item = tokio::select! {
            biased;
            () = &mut disconnect_signal => {
                // Dropping `stream` notifies `handle_ngram_database_command` to send
                // `WorkerCommand::Cancel` to the inference worker immediately.
                return Err(NgramServiceError::Unavailable(
                    "client disconnected during N-gram operation".to_owned(),
                ));
            }
            item = stream.recv() => item,
        };
        let Some(item) = next_item else {
            break;
        };
        match item {
            NgramJobStreamItem::Progress(line) => on_progress(line),
            NgramJobStreamItem::Completed {
                outcome,
                elapsed_millis,
            } => {
                if outcome.mutated_disk_rows {
                    on_progress(
                        "[sync 100%] Compiled rows saved to disk; refreshing serving engine and astro_ssd_prompt_cache…"
                            .to_owned(),
                    );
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

/// Unloads `model_id` if resident and clears only language decoder-state `blocks/`
/// from `astro_ssd_prompt_cache` for `model_id` so subsequent chats against the
/// custom model immediately see its edited Layer-1 N-gram rows without discarding
/// invariant `visual_embeddings/` computed by the untouched vision tower.
pub(crate) async fn sync_serving_after_ngram_mutation(
    handles: &NgramExecutionHandles,
    model_id: &str,
) {
    let Some(worker_handle) = handles.worker_control.as_ref() else {
        return;
    };
    let is_target_loaded = crate::ChatGenerationExecutor::worker_health_snapshot(worker_handle)
        .ready_model_id
        .as_deref()
        == Some(model_id);
    if is_target_loaded {
        let _ = worker_handle.unload_model().await;
    }
    let _ = worker_handle
        .clear_astro_ssd_prompt_cache_with_scope(
            Some(model_id.to_owned()),
            ipc_protocol::AstroSsdPromptCacheClearScope::LanguageBlocksOnly,
        )
        .await;
}

/// Spawns bounded background refinement (at most 1 pending phrase group) when a
/// foreground-budgeted SQL compile yields `Refining`.
pub(crate) fn spawn_background_refinement(handles: NgramExecutionHandles, slot: WritableCloneSlot) {
    tokio::spawn(async move {
        let result = execute_gpu_ngram_operation(
            &handles,
            &slot,
            NgramWorkerOperation::ContinueRefinements {
                fact_id: None,
                max_phrase_groups: Some(1),
            },
            |progress| tracing::info!(model_id = %slot.model_id, "{progress}"),
        )
        .await;
        if let Err(err) = result {
            tracing::warn!(model_id = %slot.model_id, error = ?err, "background N-gram refinement stopped");
        }
    });
}
