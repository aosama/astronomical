//! Live worker execution handlers for `POST /v1/model-database/query` (`Ask &
//! Inspect`) and `POST /v1/model-database/verify` (`4-Check Verification
//! Scorecard`) (`#3519`).

use axum::{
    Json,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use config::ModelCapabilities;
use ipc_protocol::{
    ChatGenerationCommand, ChatGenerationSettings, ChatMessage, ChatToolChoice, RequestId,
};
use model_sql_contract::dml::{AnswerProvenance, AnswerProvenanceKind};
use model_sql_contract::patch::{KnowledgeEntryKind, ModelPatchStore};
use model_sql_contract::verification::{
    KnowledgeVerificationReport, VerificationCheckResult, VerificationRequest,
    assemble_verification_report, build_verification_plan, evaluate_verification_check,
};
use rest_contract::ReasoningEffort;
use serde::{Deserialize, Serialize};

use super::endpoint::{database_error_response, map_pack_error_response};
use super::serving_attachment::apply_explicit_knowledge_pack_overlay;
use crate::ChatGenerationStreamEvent;
use crate::application::{ApplicationState, allocate_chat_request_id};
use crate::config::request_generation_defaults::{
    RequestGenerationSettingsPresence, apply_generation_defaults,
};
use crate::rest::openai::chat_generation_admission::{
    resolve_chat_target_model, start_chat_generation_after_admission,
};
use crate::rest::worker_replacement_wait::lock_configuration_transition_for_generation;

const DEFAULT_ASK_MAX_TOKENS: u16 = 256;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ModelDatabaseQueryRequest {
    pub(super) model: Option<String>,
    pub(super) prompt: String,
    #[serde(default = "default_true")]
    pub(super) use_knowledge_pack: bool,
    pub(super) max_output_tokens: Option<u16>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ModelDatabaseVerifyRequest {
    pub(super) model: Option<String>,
    pub(super) record_id: Option<u64>,
    pub(super) max_output_tokens: Option<u16>,
}

const fn default_true() -> bool {
    true
}

#[derive(Debug, Serialize)]
struct ModelDatabaseQueryResponse {
    model_id: String,
    answer: String,
    reasoning: String,
    knowledge_pack_applied: bool,
    provenance: AnswerProvenance,
    prompt_tokens: u32,
    generated_tokens: u32,
    astro_ssd_prompt_cache_restored_tokens: u32,
}

#[derive(Debug)]
struct CollectedProbeOutput {
    answer: String,
    reasoning: String,
    prompt_tokens: u32,
    generated_tokens: u32,
    restored_tokens: u32,
}

pub(super) async fn execute_live_query(
    State(application_state): State<ApplicationState>,
    Json(request): Json<ModelDatabaseQueryRequest>,
) -> Response {
    if request.prompt.trim().is_empty() {
        return database_error_response(
            StatusCode::BAD_REQUEST,
            "empty_prompt",
            "Enter a question to inspect.",
        );
    }
    let resolved_model_id =
        match resolve_ready_chat_model(&application_state, request.model.as_deref()) {
            Ok(id) => id,
            Err(rejection) => return rejection,
        };
    let model_family = lookup_model_family(&application_state, &resolved_model_id);
    let pack_view = match application_state
        .knowledge_pack_registry
        .load_pack_view(&resolved_model_id, &model_family)
    {
        Ok(view) => view,
        Err(err) => return map_pack_error_response(err),
    };
    let active_store = (request.use_knowledge_pack && !pack_view.store.records.is_empty())
        .then_some(&pack_view.store);
    let max_tokens = request
        .max_output_tokens
        .unwrap_or(DEFAULT_ASK_MAX_TOKENS)
        .max(16);
    let probe = match run_single_worker_probe(
        &application_state,
        &resolved_model_id,
        request.prompt.trim(),
        active_store,
        max_tokens,
    )
    .await
    {
        Ok(output) => output,
        Err(rejection) => return rejection,
    };
    let provenance = classify_live_provenance(request.prompt.trim(), &probe.answer, active_store);
    Json(ModelDatabaseQueryResponse {
        model_id: resolved_model_id,
        answer: probe.answer,
        reasoning: probe.reasoning,
        knowledge_pack_applied: active_store.is_some(),
        provenance,
        prompt_tokens: probe.prompt_tokens,
        generated_tokens: probe.generated_tokens,
        astro_ssd_prompt_cache_restored_tokens: probe.restored_tokens,
    })
    .into_response()
}

pub(super) async fn execute_live_verification(
    State(application_state): State<ApplicationState>,
    Json(request): Json<ModelDatabaseVerifyRequest>,
) -> Response {
    let resolved_model_id =
        match resolve_ready_chat_model(&application_state, request.model.as_deref()) {
            Ok(id) => id,
            Err(rejection) => return rejection,
        };
    let model_family = lookup_model_family(&application_state, &resolved_model_id);
    let pack_view = match application_state
        .knowledge_pack_registry
        .load_pack_view(&resolved_model_id, &model_family)
    {
        Ok(view) => view,
        Err(err) => return map_pack_error_response(err),
    };
    if pack_view.store.records.is_empty() {
        return database_error_response(
            StatusCode::BAD_REQUEST,
            "empty_knowledge_pack",
            "Add at least one entry to the Knowledge Pack before running 4-Check Verification.",
        );
    }
    let cases = build_verification_plan(&pack_view.store, request.record_id);
    let default_verify_tokens = VerificationRequest::default().generate_tokens as u16;
    let max_tokens = request
        .max_output_tokens
        .unwrap_or(default_verify_tokens)
        .max(24);
    let mut results: Vec<VerificationCheckResult> = Vec::with_capacity(cases.len());
    for case in cases {
        let baseline_answer = if case.collect_unpatched_baseline {
            match run_single_worker_probe(
                &application_state,
                &resolved_model_id,
                &case.prompt,
                None,
                max_tokens,
            )
            .await
            {
                Ok(base) => Some(base.answer),
                Err(rejection) => return rejection,
            }
        } else {
            None
        };
        let patched = match run_single_worker_probe(
            &application_state,
            &resolved_model_id,
            &case.prompt,
            Some(&pack_view.store),
            max_tokens,
        )
        .await
        {
            Ok(out) => out,
            Err(rejection) => return rejection,
        };
        results.push(evaluate_verification_check(
            case,
            baseline_answer,
            patched.answer,
            1.0,
            0.0,
        ));
    }
    let report: KnowledgeVerificationReport =
        assemble_verification_report(&resolved_model_id, results);
    let _ = application_state
        .knowledge_pack_registry
        .save_verification_report(&resolved_model_id, &model_family, report.clone());
    Json(report).into_response()
}

#[allow(clippy::result_large_err)]
fn resolve_ready_chat_model(
    application_state: &ApplicationState,
    requested: Option<&str>,
) -> Result<String, Response> {
    let health = application_state
        .generation_executor
        .worker_health_snapshot();
    let candidate = requested
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or(health.ready_model_id.as_deref())
        .ok_or_else(|| {
            database_error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "no_loaded_model",
                "Load a chat model first so Observatory can run live queries and verification.",
            )
        })?;
    resolve_chat_target_model(application_state, candidate, "Model Database")
}

#[allow(clippy::result_large_err)]
async fn run_single_worker_probe(
    application_state: &ApplicationState,
    resolved_model_id: &str,
    user_prompt: &str,
    overlay_store: Option<&ModelPatchStore>,
    max_output_tokens: u16,
) -> Result<CollectedProbeOutput, Response> {
    let Some(request_id) = allocate_chat_request_id(&application_state.next_chat_request_id) else {
        return Err(database_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "request_id_exhausted",
            "Request identifier counter exhausted.",
        ));
    };
    let mut messages = vec![
        ChatMessage::System {
            content: "Answer concisely and accurately. If a fact is unknown or retracted, state clearly that it is unknown.".to_owned(),
        },
        ChatMessage::User {
            content: user_prompt.to_owned(),
            images: Vec::new(),
        },
    ];
    let mut settings =
        build_concise_probe_settings(application_state, resolved_model_id, max_output_tokens);
    if let Some(store) = overlay_store {
        apply_explicit_knowledge_pack_overlay(
            store,
            &mut messages,
            &mut settings.pinned_prefix_breakpoints,
        );
    }
    let command = ChatGenerationCommand {
        request_id: RequestId::new(request_id),
        model: resolved_model_id.to_owned(),
        messages,
        tools: Vec::new(),
        tool_choice: ChatToolChoice::Auto,
        settings,
        structured_generation: None,
    };
    let guard = lock_configuration_transition_for_generation(application_state).await;
    let mut receiver =
        match start_chat_generation_after_admission(application_state, command, guard).await {
            Ok(rx) => rx,
            Err(_) => {
                return Err(database_error_response(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "worker_generation_failed",
                    "The local inference worker could not start the query.",
                ));
            }
        };
    collect_probe_stream(&mut receiver).await
}

fn build_concise_probe_settings(
    application_state: &ApplicationState,
    resolved_model_id: &str,
    max_output_tokens: u16,
) -> ChatGenerationSettings {
    let mut settings = ChatGenerationSettings::with_max_output_tokens(max_output_tokens);
    settings.thinking_budget = Some(0);
    if supports_off_reasoning_effort(application_state, resolved_model_id) {
        settings.reasoning_effort = Some(ReasoningEffort::Off);
    }
    apply_generation_defaults(
        application_state.reloadable_config.as_ref(),
        resolved_model_id,
        RequestGenerationSettingsPresence {
            maximum_output_tokens: true,
            temperature: false,
            top_p: false,
            repetition_penalty: false,
        },
        &mut settings,
    );
    settings
}

fn supports_off_reasoning_effort(application_state: &ApplicationState, model_id: &str) -> bool {
    application_state
        .discovered_models_snapshot()
        .iter()
        .find(|m| m.model_id == model_id)
        .is_some_and(|m| match &m.capabilities {
            ModelCapabilities::Chat(chat) => chat.reasoning_efforts.contains(&ReasoningEffort::Off),
            _ => false,
        })
}

#[allow(clippy::result_large_err)]
async fn collect_probe_stream(
    receiver: &mut tokio::sync::mpsc::Receiver<ChatGenerationStreamEvent>,
) -> Result<CollectedProbeOutput, Response> {
    let mut answer = String::new();
    let mut reasoning = String::new();
    while let Some(event) = receiver.recv().await {
        match event {
            ChatGenerationStreamEvent::TextFragment(text) => answer.push_str(&text),
            ChatGenerationStreamEvent::ReasoningFragment(text) => reasoning.push_str(&text),
            ChatGenerationStreamEvent::Completed {
                prompt_token_count,
                generated_token_count,
                astro_ssd_prompt_cache_restored_token_count,
                ..
            } => {
                return Ok(CollectedProbeOutput {
                    answer,
                    reasoning,
                    prompt_tokens: prompt_token_count,
                    generated_tokens: u32::from(generated_token_count),
                    restored_tokens: astro_ssd_prompt_cache_restored_token_count,
                });
            }
            ChatGenerationStreamEvent::Failed { .. } | ChatGenerationStreamEvent::Error(_) => {
                return Err(database_error_response(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "probe_failed",
                    "The local worker reported an error while answering the probe.",
                ));
            }
            _ => {}
        }
    }
    Err(database_error_response(
        StatusCode::SERVICE_UNAVAILABLE,
        "worker_disconnected",
        "The local worker closed the stream before finishing the reply.",
    ))
}

fn classify_live_provenance(
    prompt: &str,
    answer: &str,
    active_store: Option<&ModelPatchStore>,
) -> AnswerProvenance {
    if let Some(store) = active_store {
        let lower_prompt = prompt.to_ascii_lowercase();
        let lower_answer = answer.to_ascii_lowercase();
        let matched_ids: Vec<u64> = store
            .records
            .iter()
            .filter(|rec| {
                let subj = rec.subject.trim().to_ascii_lowercase();
                let obj = rec.object_text.trim().to_ascii_lowercase();
                (!subj.is_empty() && lower_prompt.contains(&subj))
                    || (!obj.is_empty() && lower_answer.contains(&obj))
                    || rec.resolved_kind() == KnowledgeEntryKind::Rule
            })
            .map(|rec| rec.record_id)
            .collect();
        if !matched_ids.is_empty() {
            return AnswerProvenance {
                kind: AnswerProvenanceKind::KnowledgePackActive,
                top1_probability: 1.0,
                summary: format!(
                    "Answered with Knowledge Pack active (entries {:?})",
                    matched_ids
                ),
                matched_record_ids: matched_ids,
            };
        }
    }
    let lower_answer = answer.to_ascii_lowercase();
    let expresses_uncertainty = [
        "i don't have",
        "i do not have",
        "unknown",
        "no information",
        "not aware",
    ]
    .iter()
    .any(|phrase| lower_answer.contains(phrase));
    if expresses_uncertainty {
        AnswerProvenance {
            kind: AnswerProvenanceKind::UncertainLowConfidence,
            top1_probability: 0.2,
            matched_record_ids: Vec::new(),
            summary: "Model abstained or indicated the fact is unknown — good candidate for a Knowledge Pack entry".to_owned(),
        }
    } else {
        AnswerProvenance {
            kind: AnswerProvenanceKind::ConfidentBaseKnowledge,
            top1_probability: 0.85,
            matched_record_ids: Vec::new(),
            summary: "Answered from frozen base model weights".to_owned(),
        }
    }
}

fn lookup_model_family(application_state: &ApplicationState, model_id: &str) -> String {
    application_state
        .discovered_models_snapshot()
        .into_iter()
        .find(|m| m.model_id == model_id)
        .map_or_else(
            || "qwen4".to_owned(),
            |m| m.model_family.as_str().to_owned(),
        )
}
