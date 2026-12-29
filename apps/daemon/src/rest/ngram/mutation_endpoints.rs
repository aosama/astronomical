//! Loopback-guarded SQL mutation, 360-degree X-ray probe, causal ablation, and ask endpoints,
//! supporting both plain JSON responses and opt-in NDJSON (`stream: true`) live progress streams.

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State},
    response::{IntoResponse, Response},
    routing::post,
};
use ngram_database_contract::{
    CompileBudgetMode, DEFAULT_MAX_REFINE_PHRASE_GROUPS, FactCompileStatus, NgramWorkerOperation,
    SqlCommand, SqlExecutionOutput,
};
use qwen4_ngram_store::sql::parse_sql_statement;
use qwen4_ngram_store::writable_clone::WritableCloneSlot;
use serde::Deserialize;

use crate::application::ApplicationState;
use crate::rest::ngram::read_endpoints::{
    is_slot_model_resident, resolve_request_slot, service_error_parts, service_error_response,
    store_error_parts, store_error_response,
};
use crate::rest::ngram::slot_resolver::{
    NgramExecutionHandles, create_and_publish_custom_ngram_model, execute_gpu_ngram_operation,
    execute_gpu_ngram_operation_with_cancel, resolve_ngram_slot, spawn_background_refinement,
    try_execute_disk_sql_output, try_execute_disk_sql_output_with_progress,
};
use crate::rest::ngram::streaming::{NgramStreamEmitter, spawn_ndjson_response};

const MAXIMUM_NGRAM_CONTROL_BODY_BYTES: usize = 256 * 1024;
const DEFAULT_REST_ASK_MAX_NEW_TOKENS: usize = 96;

#[derive(Debug, Deserialize)]
pub(crate) struct CreateCustomNgramModelBody {
    pub base_model: Option<String>,
    pub custom_model_id: String,
}

#[derive(Debug, Deserialize)]
pub(crate) struct SqlRequestBody {
    pub model: Option<String>,
    pub sql: String,
    #[serde(default)]
    pub wait_for_completion: bool,
    #[serde(default)]
    pub stream: bool,
}

#[derive(Debug, Deserialize)]
pub(crate) struct ProbeRequestBody {
    pub model: Option<String>,
    pub phrase: String,
    #[serde(default)]
    pub stream: bool,
}

#[derive(Debug, Deserialize)]
pub(crate) struct AblateRequestBody {
    pub model: Option<String>,
    pub question: String,
    pub max_new_tokens: Option<usize>,
    #[serde(default)]
    pub stream: bool,
}

#[derive(Debug, Deserialize)]
pub(crate) struct AskRequestBody {
    pub model: Option<String>,
    pub question: String,
    pub max_new_tokens: Option<usize>,
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub stream: bool,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct RefineRequestBody {
    pub model: Option<String>,
    #[serde(default)]
    pub fact_id: Option<u64>,
    #[serde(default)]
    pub limit: Option<usize>,
    #[serde(default)]
    pub all: bool,
    #[serde(default)]
    pub stream: bool,
}

pub(crate) fn ngram_control_routes() -> Router<ApplicationState> {
    Router::new()
        .route("/v1/ngram/models", post(post_create_custom_ngram_model))
        .route("/v1/ngram/sql", post(post_ngram_sql))
        .route("/v1/ngram/probe", post(post_ngram_probe))
        .route("/v1/ngram/ablate", post(post_ngram_ablate))
        .route("/v1/ngram/ask", post(post_ngram_ask))
        .route("/v1/ngram/refine", post(post_ngram_refine))
        .layer(DefaultBodyLimit::max(MAXIMUM_NGRAM_CONTROL_BODY_BYTES))
}

async fn post_create_custom_ngram_model(
    State(app_state): State<ApplicationState>,
    Json(body): Json<CreateCustomNgramModelBody>,
) -> Response {
    let handles = NgramExecutionHandles::from_application_state(&app_state);
    match create_and_publish_custom_ngram_model(
        &handles,
        body.base_model.as_deref(),
        &body.custom_model_id,
    )
    .await
    {
        Ok(summary) => Json(summary).into_response(),
        Err(error) => service_error_response(error),
    }
}

async fn post_ngram_sql(
    State(app_state): State<ApplicationState>,
    Json(body): Json<SqlRequestBody>,
) -> Response {
    if body.stream {
        return spawn_ndjson_response(move |emitter| async move {
            run_streaming_sql(app_state, body, emitter).await;
        });
    }
    let command = match parse_sql_statement(&body.sql) {
        Ok(parsed) => parsed,
        Err(parse_err) => return store_error_response(parse_err),
    };
    let (handles, slot) = match resolve_request_slot(&app_state, body.model.as_deref()) {
        Ok(resolved) => resolved,
        Err(err_resp) => return *err_resp,
    };
    let is_resident = is_slot_model_resident(&app_state, &slot.model_id);
    match try_execute_disk_sql_output(&handles, &slot, &command, is_resident).await {
        Ok(Some(output)) => return Json(output).into_response(),
        Ok(None) => {}
        Err(err) => return store_error_response(err),
    }
    if requires_writable_slot(&command)
        && let Err(validation_err) = slot.require_writable_custom_model()
    {
        return store_error_response(validation_err);
    }
    execute_gpu_sql_command(handles, slot, command, body.wait_for_completion).await
}

async fn run_streaming_sql(
    app_state: ApplicationState,
    body: SqlRequestBody,
    emitter: NgramStreamEmitter,
) {
    let command = match parse_sql_statement(&body.sql) {
        Ok(parsed) => parsed,
        Err(parse_err) => {
            let (status, msg) = store_error_parts(parse_err);
            emitter.emit_error(status, msg).await;
            return;
        }
    };
    let handles = NgramExecutionHandles::from_application_state(&app_state);
    let slot = match resolve_ngram_slot(&handles.discovered_models, body.model.as_deref()) {
        Ok(resolved) => resolved,
        Err(err) => {
            let (status, msg) = service_error_parts(err);
            emitter.emit_error(status, msg).await;
            return;
        }
    };
    let is_resident = is_slot_model_resident(&app_state, &slot.model_id);
    let disk_emitter = emitter.clone();
    match try_execute_disk_sql_output_with_progress(
        &handles,
        &slot,
        &command,
        is_resident,
        move |line| disk_emitter.emit_progress(line),
    )
    .await
    {
        Ok(Some(output)) => {
            emitter.emit_result(&output).await;
            return;
        }
        Ok(None) => {}
        Err(err) => {
            let (status, msg) = store_error_parts(err);
            emitter.emit_error(status, msg).await;
            return;
        }
    }
    if requires_writable_slot(&command)
        && let Err(validation_err) = slot.require_writable_custom_model()
    {
        let (status, msg) = store_error_parts(validation_err);
        emitter.emit_error(status, msg).await;
        return;
    }
    stream_gpu_sql_command(handles, slot, command, body.wait_for_completion, emitter).await;
}

fn requires_writable_slot(command: &SqlCommand) -> bool {
    matches!(
        command,
        SqlCommand::Insert { .. } | SqlCommand::Update { .. } | SqlCommand::Delete { .. }
    )
}

async fn stream_gpu_sql_command(
    handles: NgramExecutionHandles,
    slot: WritableCloneSlot,
    command: SqlCommand,
    wait_for_completion: bool,
    emitter: NgramStreamEmitter,
) {
    emitter.emit_progress("Preparing Qwen 4 GPU worker for Layer-1 N-gram compilation…");
    let budget_mode = if wait_for_completion {
        CompileBudgetMode::RunUntilComplete
    } else {
        CompileBudgetMode::ForegroundBudgeted
    };
    let progress_emitter = emitter.clone();
    let disconnect_emitter = emitter.clone();
    let result = execute_gpu_ngram_operation_with_cancel(
        &handles,
        &slot,
        NgramWorkerOperation::ExecuteCommand {
            command,
            budget_mode,
        },
        async move { disconnect_emitter.closed().await },
        move |line| progress_emitter.emit_progress(line),
    )
    .await;
    match result {
        Ok((outcome, _)) => {
            if budget_mode == CompileBudgetMode::ForegroundBudgeted
                && matches!(
                    outcome.output,
                    SqlExecutionOutput::Mutated {
                        compile_status: FactCompileStatus::Refining,
                        ..
                    }
                )
            {
                spawn_background_refinement(handles, slot);
            }
            emitter.emit_result(&outcome.output).await;
        }
        Err(error) => {
            let (status, msg) = service_error_parts(error);
            emitter.emit_error(status, msg).await;
        }
    }
}

async fn execute_gpu_sql_command(
    handles: NgramExecutionHandles,
    slot: WritableCloneSlot,
    command: SqlCommand,
    wait_for_completion: bool,
) -> Response {
    let budget_mode = if wait_for_completion {
        CompileBudgetMode::RunUntilComplete
    } else {
        CompileBudgetMode::ForegroundBudgeted
    };
    let result = execute_gpu_ngram_operation(
        &handles,
        &slot,
        NgramWorkerOperation::ExecuteCommand {
            command,
            budget_mode,
        },
        |_| {},
    )
    .await;
    match result {
        Ok((outcome, _)) => {
            let needs_background_refinement = budget_mode == CompileBudgetMode::ForegroundBudgeted
                && matches!(
                    outcome.output,
                    SqlExecutionOutput::Mutated {
                        compile_status: FactCompileStatus::Refining,
                        ..
                    }
                );
            if needs_background_refinement {
                spawn_background_refinement(handles, slot);
            }
            Json(outcome.output).into_response()
        }
        Err(error) => service_error_response(error),
    }
}

async fn post_ngram_probe(
    State(app_state): State<ApplicationState>,
    Json(body): Json<ProbeRequestBody>,
) -> Response {
    let operation = NgramWorkerOperation::ProbePhrase {
        phrase: body.phrase,
    };
    run_gpu_endpoint_with_optional_stream(
        app_state,
        body.model,
        body.stream,
        "Loading Qwen 4 weights for 360° Phrase X-Ray…",
        operation,
    )
    .await
}

async fn post_ngram_ablate(
    State(app_state): State<ApplicationState>,
    Json(body): Json<AblateRequestBody>,
) -> Response {
    let operation = NgramWorkerOperation::Ablate {
        question: body.question,
        max_new_tokens: body
            .max_new_tokens
            .unwrap_or(DEFAULT_REST_ASK_MAX_NEW_TOKENS),
    };
    run_gpu_endpoint_with_optional_stream(
        app_state,
        body.model,
        body.stream,
        "Loading Qwen 4 weights for side-by-side causal ablation…",
        operation,
    )
    .await
}

async fn post_ngram_ask(
    State(app_state): State<ApplicationState>,
    Json(body): Json<AskRequestBody>,
) -> Response {
    let operation = NgramWorkerOperation::Ask {
        question: body.question,
        max_new_tokens: body
            .max_new_tokens
            .unwrap_or(DEFAULT_REST_ASK_MAX_NEW_TOKENS),
        enable_thinking: body.enable_thinking.unwrap_or(false),
    };
    run_gpu_endpoint_with_optional_stream(
        app_state,
        body.model,
        body.stream,
        "Loading Qwen 4 weights for zero-hint recall verification…",
        operation,
    )
    .await
}

async fn post_ngram_refine(
    State(app_state): State<ApplicationState>,
    Json(body): Json<RefineRequestBody>,
) -> Response {
    if body.limit == Some(0) {
        return service_error_response(
            crate::rest::ngram::slot_resolver::NgramServiceError::BadRequest(
                "limit must be at least 1".to_owned(),
            ),
        );
    }
    let max_phrase_groups = if body.all || body.fact_id.is_some() {
        None
    } else {
        Some(body.limit.unwrap_or(DEFAULT_MAX_REFINE_PHRASE_GROUPS))
    };
    run_gpu_endpoint_with_optional_stream(
        app_state,
        body.model,
        body.stream,
        "Continuing staged paraphrase refinements on GPU…",
        NgramWorkerOperation::ContinueRefinements {
            fact_id: body.fact_id,
            max_phrase_groups,
        },
    )
    .await
}

async fn run_gpu_endpoint_with_optional_stream(
    app_state: ApplicationState,
    requested_model: Option<String>,
    stream: bool,
    initial_progress: &'static str,
    operation: NgramWorkerOperation,
) -> Response {
    if stream {
        return spawn_ndjson_response(move |emitter| async move {
            let handles = NgramExecutionHandles::from_application_state(&app_state);
            let slot =
                match resolve_ngram_slot(&handles.discovered_models, requested_model.as_deref()) {
                    Ok(resolved) => resolved,
                    Err(err) => {
                        let (status, msg) = service_error_parts(err);
                        emitter.emit_error(status, msg).await;
                        return;
                    }
                };
            emitter.emit_progress(initial_progress);
            let progress_emitter = emitter.clone();
            let disconnect_emitter = emitter.clone();
            match execute_gpu_ngram_operation_with_cancel(
                &handles,
                &slot,
                operation,
                async move { disconnect_emitter.closed().await },
                move |line| {
                    progress_emitter.emit_progress(line);
                },
            )
            .await
            {
                Ok((outcome, _)) => emit_unwrapped_operation_result(&emitter, outcome.output).await,
                Err(error) => {
                    let (status, msg) = service_error_parts(error);
                    emitter.emit_error(status, msg).await;
                }
            }
        });
    }
    let (handles, slot) = match resolve_request_slot(&app_state, requested_model.as_deref()) {
        Ok(resolved) => resolved,
        Err(err_resp) => return *err_resp,
    };
    match execute_gpu_ngram_operation(&handles, &slot, operation, |_| {}).await {
        Ok((outcome, _)) => unwrap_operation_json_response(outcome.output),
        Err(error) => service_error_response(error),
    }
}

async fn emit_unwrapped_operation_result(emitter: &NgramStreamEmitter, output: SqlExecutionOutput) {
    match output {
        SqlExecutionOutput::PhraseProbe(report) => emitter.emit_result(&report).await,
        SqlExecutionOutput::Ablation(report) => emitter.emit_result(&*report).await,
        SqlExecutionOutput::InferenceReply(report) => emitter.emit_result(&*report).await,
        other => emitter.emit_result(&other).await,
    }
}

fn unwrap_operation_json_response(output: SqlExecutionOutput) -> Response {
    match output {
        SqlExecutionOutput::PhraseProbe(report) => Json(report).into_response(),
        SqlExecutionOutput::Ablation(report) => Json(*report).into_response(),
        SqlExecutionOutput::InferenceReply(report) => Json(*report).into_response(),
        other => Json(other).into_response(),
    }
}
