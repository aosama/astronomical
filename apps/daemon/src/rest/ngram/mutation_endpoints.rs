//! Loopback-guarded SQL mutation, 360-degree X-ray probe, causal ablation, and ask endpoints.

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State},
    response::{IntoResponse, Response},
    routing::post,
};
use ngram_database_contract::{
    CompileBudgetMode, FactCompileStatus, NgramWorkerOperation, SqlCommand, SqlExecutionOutput,
};
use qwen4_ngram_store::sql::parse_sql_statement;
use qwen4_ngram_store::writable_clone::WritableCloneSlot;
use serde::Deserialize;

use crate::application::ApplicationState;
use crate::rest::ngram::read_endpoints::{
    is_slot_model_resident, resolve_request_slot, service_error_response, store_error_response,
};
use crate::rest::ngram::slot_resolver::{
    NgramExecutionHandles, create_and_publish_custom_ngram_model, execute_gpu_ngram_operation,
    spawn_background_refinement, try_execute_disk_sql_output,
};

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
}

#[derive(Debug, Deserialize)]
pub(crate) struct ProbeRequestBody {
    pub model: Option<String>,
    pub phrase: String,
}

#[derive(Debug, Deserialize)]
pub(crate) struct AblateRequestBody {
    pub model: Option<String>,
    pub question: String,
    pub max_new_tokens: Option<usize>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct AskRequestBody {
    pub model: Option<String>,
    pub question: String,
    pub max_new_tokens: Option<usize>,
    pub enable_thinking: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct RefineRequestBody {
    pub model: Option<String>,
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
    if matches!(
        command,
        SqlCommand::Insert { .. } | SqlCommand::Update { .. } | SqlCommand::Delete { .. }
    ) && let Err(validation_err) = slot.require_writable_custom_model()
    {
        return store_error_response(validation_err);
    }
    execute_gpu_sql_command(handles, slot, command, body.wait_for_completion).await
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
    let (handles, slot) = match resolve_request_slot(&app_state, body.model.as_deref()) {
        Ok(resolved) => resolved,
        Err(err_resp) => return *err_resp,
    };
    match execute_gpu_ngram_operation(
        &handles,
        &slot,
        NgramWorkerOperation::ProbePhrase {
            phrase: body.phrase,
        },
        |_| {},
    )
    .await
    {
        Ok((outcome, _)) => match outcome.output {
            SqlExecutionOutput::PhraseProbe(report) => Json(report).into_response(),
            other => Json(other).into_response(),
        },
        Err(error) => service_error_response(error),
    }
}

async fn post_ngram_ablate(
    State(app_state): State<ApplicationState>,
    Json(body): Json<AblateRequestBody>,
) -> Response {
    let (handles, slot) = match resolve_request_slot(&app_state, body.model.as_deref()) {
        Ok(resolved) => resolved,
        Err(err_resp) => return *err_resp,
    };
    match execute_gpu_ngram_operation(
        &handles,
        &slot,
        NgramWorkerOperation::Ablate {
            question: body.question,
            max_new_tokens: body
                .max_new_tokens
                .unwrap_or(DEFAULT_REST_ASK_MAX_NEW_TOKENS),
        },
        |_| {},
    )
    .await
    {
        Ok((outcome, _)) => match outcome.output {
            SqlExecutionOutput::Ablation(report) => Json(*report).into_response(),
            other => Json(other).into_response(),
        },
        Err(error) => service_error_response(error),
    }
}

async fn post_ngram_ask(
    State(app_state): State<ApplicationState>,
    Json(body): Json<AskRequestBody>,
) -> Response {
    let (handles, slot) = match resolve_request_slot(&app_state, body.model.as_deref()) {
        Ok(resolved) => resolved,
        Err(err_resp) => return *err_resp,
    };
    match execute_gpu_ngram_operation(
        &handles,
        &slot,
        NgramWorkerOperation::Ask {
            question: body.question,
            max_new_tokens: body
                .max_new_tokens
                .unwrap_or(DEFAULT_REST_ASK_MAX_NEW_TOKENS),
            enable_thinking: body.enable_thinking.unwrap_or(false),
        },
        |_| {},
    )
    .await
    {
        Ok((outcome, _)) => match outcome.output {
            SqlExecutionOutput::InferenceReply(report) => Json(*report).into_response(),
            other => Json(other).into_response(),
        },
        Err(error) => service_error_response(error),
    }
}

async fn post_ngram_refine(
    State(app_state): State<ApplicationState>,
    Json(body): Json<RefineRequestBody>,
) -> Response {
    let (handles, slot) = match resolve_request_slot(&app_state, body.model.as_deref()) {
        Ok(resolved) => resolved,
        Err(err_resp) => return *err_resp,
    };
    match execute_gpu_ngram_operation(
        &handles,
        &slot,
        NgramWorkerOperation::ContinueRefinements,
        |_| {},
    )
    .await
    {
        Ok((outcome, _)) => Json(outcome.output).into_response(),
        Err(error) => service_error_response(error),
    }
}
