//! Unix-socket IPC handler for `astronomical ngram` CLI commands.

use std::path::PathBuf;
use std::time::Instant;

use config::{AstronomicalConfig, DiscoveredModel};
use ipc_protocol::{DaemonResponse, DaemonTransportError, StreamingResponseWriter};
use ngram_database_contract::{
    CompileBudgetMode, NgramDaemonAction, NgramWorkerOperation, SqlCommand, SqlExecutionOutput,
    WhereClause,
};
use qwen4_ngram_store::disk_inspector::Qwen4DiskNgramInspector;
use qwen4_ngram_store::sql::parse_sql_statement;
use qwen4_ngram_store::writable_clone::WritableCloneSlot;

use crate::DaemonIpcGenerationContext;
use crate::config::config_reload::ResolvedRuntimeConfigResolver;
use crate::rest::ngram::slot_resolver::{
    NgramExecutionHandles, NgramServiceError, create_and_publish_custom_ngram_model,
    resolve_ngram_slot, sync_serving_after_ngram_mutation, try_execute_disk_sql_output,
};

const DEFAULT_CLI_ASK_MAX_NEW_TOKENS: usize = 96;

pub(crate) async fn handle_ngram_ipc_request(
    generation_context: &DaemonIpcGenerationContext,
    requested_model: Option<String>,
    action: NgramDaemonAction,
    mut writer: StreamingResponseWriter,
) -> Result<(), DaemonTransportError> {
    let handles = build_ipc_ngram_handles(generation_context);
    let started_at = Instant::now();
    if let NgramDaemonAction::CreateCustomModel { custom_model_id } = action {
        return handle_create_custom_model_ipc(
            &handles,
            requested_model.as_deref(),
            &custom_model_id,
            started_at,
            writer,
        )
        .await;
    }
    let slot = match resolve_ngram_slot(&handles.discovered_models, requested_model.as_deref()) {
        Ok(slot) => slot,
        Err(err) => return send_ipc_ngram_error(writer, err).await,
    };
    let is_resident = generation_context
        .executor
        .worker_health_snapshot()
        .ready_model_id
        .as_deref()
        == Some(slot.model_id.as_str());
    match dispatch_action_or_prepare_gpu(&handles, &slot, action, is_resident).await {
        Ok(IpcActionPlan::Immediate(output)) => {
            let elapsed_millis = u64::try_from(started_at.elapsed().as_millis()).unwrap_or(0);
            send_completed(writer, slot.model_id, output, elapsed_millis).await
        }
        Ok(IpcActionPlan::Gpu(operation)) => {
            stream_gpu_ipc_operation(&handles, &slot, operation, &mut writer).await?;
            writer.close().await
        }
        Err(reason) => send_failed(writer, reason).await,
    }
}

async fn handle_create_custom_model_ipc(
    handles: &NgramExecutionHandles,
    source_model: Option<&str>,
    custom_model_id: &str,
    started_at: Instant,
    writer: StreamingResponseWriter,
) -> Result<(), DaemonTransportError> {
    match create_and_publish_custom_ngram_model(handles, source_model, custom_model_id).await {
        Ok(summary) => {
            let created_id = summary.model_id.clone();
            let elapsed_millis = u64::try_from(started_at.elapsed().as_millis()).unwrap_or(0);
            send_completed(
                writer,
                created_id,
                SqlExecutionOutput::CustomModelCreated(Box::new(summary)),
                elapsed_millis,
            )
            .await
        }
        Err(err) => send_ipc_ngram_error(writer, err).await,
    }
}

enum IpcActionPlan {
    Immediate(SqlExecutionOutput),
    Gpu(NgramWorkerOperation),
}

async fn dispatch_action_or_prepare_gpu(
    handles: &NgramExecutionHandles,
    slot: &WritableCloneSlot,
    action: NgramDaemonAction,
    is_resident: bool,
) -> Result<IpcActionPlan, String> {
    match action {
        NgramDaemonAction::CreateCustomModel { .. } => {
            Err("CreateCustomModel is handled before slot dispatch".to_owned())
        }
        NgramDaemonAction::Describe => {
            let inspector =
                Qwen4DiskNgramInspector::open_readonly(slot.clone()).map_err(|e| e.to_string())?;
            Ok(IpcActionPlan::Immediate(SqlExecutionOutput::Overview(
                Box::new(inspector.overview(is_resident)),
            )))
        }
        NgramDaemonAction::SelectAll => {
            let inspector =
                Qwen4DiskNgramInspector::open_readonly(slot.clone()).map_err(|e| e.to_string())?;
            let facts = inspector
                .select_verified_facts(&WhereClause::default())
                .map_err(|e| e.to_string())?;
            Ok(IpcActionPlan::Immediate(SqlExecutionOutput::Selected {
                facts,
            }))
        }
        NgramDaemonAction::ExecuteSql {
            statement,
            budget_mode,
        } => plan_sql_action(handles, slot, &statement, budget_mode, is_resident).await,
        NgramDaemonAction::ProbePhrase { phrase } => {
            Ok(IpcActionPlan::Gpu(NgramWorkerOperation::ProbePhrase {
                phrase,
            }))
        }
        NgramDaemonAction::Ablate {
            question,
            max_new_tokens,
        } => Ok(IpcActionPlan::Gpu(NgramWorkerOperation::Ablate {
            question,
            max_new_tokens: max_new_tokens.unwrap_or(DEFAULT_CLI_ASK_MAX_NEW_TOKENS),
        })),
        NgramDaemonAction::Ask {
            question,
            max_new_tokens,
            enable_thinking,
        } => Ok(IpcActionPlan::Gpu(NgramWorkerOperation::Ask {
            question,
            max_new_tokens: max_new_tokens.unwrap_or(DEFAULT_CLI_ASK_MAX_NEW_TOKENS),
            enable_thinking: enable_thinking.unwrap_or(false),
        })),
        NgramDaemonAction::ContinueRefinements => {
            slot.require_writable_custom_model()
                .map_err(|e| e.to_string())?;
            Ok(IpcActionPlan::Gpu(
                NgramWorkerOperation::ContinueRefinements,
            ))
        }
    }
}

async fn plan_sql_action(
    handles: &NgramExecutionHandles,
    slot: &WritableCloneSlot,
    statement: &str,
    budget_mode: CompileBudgetMode,
    is_resident: bool,
) -> Result<IpcActionPlan, String> {
    let command = parse_sql_statement(statement).map_err(|e| e.to_string())?;
    if let Some(output) = try_execute_disk_sql_output(handles, slot, &command, is_resident)
        .await
        .map_err(|e| e.to_string())?
    {
        return Ok(IpcActionPlan::Immediate(output));
    }
    if matches!(
        command,
        SqlCommand::Insert { .. } | SqlCommand::Update { .. } | SqlCommand::Delete { .. }
    ) {
        slot.require_writable_custom_model()
            .map_err(|e| e.to_string())?;
    }
    Ok(IpcActionPlan::Gpu(NgramWorkerOperation::ExecuteCommand {
        command,
        budget_mode,
    }))
}

async fn stream_gpu_ipc_operation(
    handles: &NgramExecutionHandles,
    slot: &WritableCloneSlot,
    operation: NgramWorkerOperation,
    writer: &mut StreamingResponseWriter,
) -> Result<(), DaemonTransportError> {
    let Some(worker_handle) = handles.worker_control.as_ref() else {
        writer
            .send_response(&DaemonResponse::NgramDatabaseFailed {
                reason: "inference worker is unavailable".to_owned(),
            })
            .await?;
        return Ok(());
    };
    let raw_id =
        crate::application::allocate_chat_request_id(&handles.next_request_id).unwrap_or(1);
    let job = ngram_database_contract::NgramWorkerJob {
        model_id: slot.model_id.clone(),
        checkpoint_directory: slot.checkpoint_directory.display().to_string(),
        catalog_path: slot.catalog_path.display().to_string(),
        compiler_settings: ngram_database_contract::FactCompilerSettings::default(),
        operation,
    };
    let mut stream = match worker_handle
        .run_ngram_worker_job(ipc_protocol::RequestId::new(raw_id), job)
        .await
    {
        Ok(stream) => stream,
        Err(start_err) => {
            writer
                .send_response(&DaemonResponse::GenerationRejected {
                    reason: crate::ipc::service::generation_start_rejection_reason(start_err),
                })
                .await?;
            return Ok(());
        }
    };
    forward_ngram_stream_items(handles, &slot.model_id, &mut stream, writer).await
}

async fn forward_ngram_stream_items(
    handles: &NgramExecutionHandles,
    model_id: &str,
    stream: &mut tokio::sync::mpsc::Receiver<crate::worker::ngram_database::NgramJobStreamItem>,
    writer: &mut StreamingResponseWriter,
) -> Result<(), DaemonTransportError> {
    while let Some(item) = stream.recv().await {
        match item {
            crate::worker::ngram_database::NgramJobStreamItem::Progress(message) => {
                writer
                    .send_response(&DaemonResponse::NgramDatabaseProgress { message })
                    .await?;
            }
            crate::worker::ngram_database::NgramJobStreamItem::Completed {
                outcome,
                elapsed_millis,
            } => {
                if outcome.mutated_disk_rows {
                    sync_serving_after_ngram_mutation(handles, model_id).await;
                }
                writer
                    .send_response(&DaemonResponse::NgramDatabaseCompleted {
                        model: model_id.to_owned(),
                        output: Box::new(outcome.output),
                        elapsed_millis,
                    })
                    .await?;
                return Ok(());
            }
            crate::worker::ngram_database::NgramJobStreamItem::Failed(reason) => {
                writer
                    .send_response(&DaemonResponse::NgramDatabaseFailed { reason })
                    .await?;
                return Ok(());
            }
            crate::worker::ngram_database::NgramJobStreamItem::Rejected(start_err) => {
                writer
                    .send_response(&DaemonResponse::GenerationRejected {
                        reason: crate::ipc::service::generation_start_rejection_reason(start_err),
                    })
                    .await?;
                return Ok(());
            }
        }
    }
    Ok(())
}

fn build_ipc_ngram_handles(ctx: &DaemonIpcGenerationContext) -> NgramExecutionHandles {
    let discovered_models: Vec<DiscoveredModel> = ctx
        .reloadable_config
        .as_ref()
        .and_then(|cfg| {
            cfg.read()
                .ok()
                .map(|resolved| resolved.discovered_models.clone())
        })
        .unwrap_or_else(|| discover_ipc_models_from_instance(&ctx.instance_paths));
    let worker_exe = ctx
        .reloadable_config
        .as_ref()
        .and_then(|cfg| {
            cfg.read()
                .ok()
                .map(|resolved| resolved.worker_executable_path.clone())
        })
        .unwrap_or_else(|| PathBuf::from("astronomical-inference-worker"));
    NgramExecutionHandles {
        models_directory: ctx.instance_paths.models_directory(),
        discovered_models,
        runtime_config_resolver: Some(ResolvedRuntimeConfigResolver::for_instance(
            ctx.instance_paths.clone(),
            worker_exe,
        )),
        reloadable_config: ctx.reloadable_config.clone(),
        configured_config_snapshot: None,
        worker_control: ctx.worker_control.clone(),
        next_request_id: std::sync::Arc::clone(&ctx.next_chat_request_id),
    }
}

fn discover_ipc_models_from_instance(
    instance_paths: &config::AstronomicalInstancePaths,
) -> Vec<DiscoveredModel> {
    let configured_dirs = AstronomicalConfig::load_from_instance_paths(instance_paths.clone())
        .map(|cfg| cfg.model_directories().to_vec())
        .unwrap_or_default();
    config::discover_effective_models(&instance_paths.models_directory(), &configured_dirs)
        .map(|result| result.discovered_models)
        .unwrap_or_default()
}

async fn send_ipc_ngram_error(
    writer: StreamingResponseWriter,
    error: NgramServiceError,
) -> Result<(), DaemonTransportError> {
    let message = match error {
        NgramServiceError::BadRequest(msg)
        | NgramServiceError::NotFound(msg)
        | NgramServiceError::Unavailable(msg)
        | NgramServiceError::Internal(msg) => msg,
    };
    send_failed(writer, message).await
}

async fn send_completed(
    mut writer: StreamingResponseWriter,
    model: String,
    output: SqlExecutionOutput,
    elapsed_millis: u64,
) -> Result<(), DaemonTransportError> {
    writer
        .send_response(&DaemonResponse::NgramDatabaseCompleted {
            model,
            output: Box::new(output),
            elapsed_millis,
        })
        .await?;
    writer.close().await
}

async fn send_failed(
    mut writer: StreamingResponseWriter,
    reason: String,
) -> Result<(), DaemonTransportError> {
    writer
        .send_response(&DaemonResponse::NgramDatabaseFailed { reason })
        .await?;
    writer.close().await
}
