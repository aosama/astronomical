use crate::{
    ActiveRequestProgress, ApplicationBuildIdentity, WorkerHandle, application::ApplicationState,
};
use axum::{
    Json,
    extract::State,
    response::{IntoResponse, Response},
};

pub async fn status_check(State(application_state): State<ApplicationState>) -> Response {
    let build_identity = ApplicationBuildIdentity::current();
    let (runtime_instance, state_directory_label) = reported_instance_identity(&application_state);
    // Activity is daemon-derived so the worker protocol stays focused on
    // generation data instead of duplicating phase-state events.
    let worker_health_snapshot = application_state
        .generation_executor
        .worker_health_snapshot();
    let mut status_json = serde_json::json!({
        "application": {
            "version": build_identity.version,
            "build_number": build_identity.build_number,
            "commit": build_identity.commit,
            "is_dirty": build_identity.is_dirty,
            "channel": runtime_instance.as_str(),
            "channel_display_name": runtime_instance.display_name(),
            "state_directory": state_directory_label,
        },
        "status": worker_health_snapshot.status.as_str(),
        "activity": worker_health_snapshot.activity.as_str(),
        "worker_runtime_feature_configuration_applied": worker_health_snapshot.worker_runtime_feature_configuration.is_some(),
        // Keep the exact worker acknowledgement available beside the derived convenience fields.
        // The menu compares this complete value with the reload response before declaring a
        // replacement applied, so a stale Ready status cannot masquerade as the new policy.
        "worker_runtime_feature_configuration": worker_health_snapshot.worker_runtime_feature_configuration.clone(),
    });
    status_json["configuration"] = serde_json::to_value(
        crate::config::configuration_status::ConfigurationStatusSummary::from_application(
            &application_state,
            &worker_health_snapshot,
        ),
    )
    .unwrap_or(serde_json::json!(null));
    status_json["configured_generation"] =
        status_json["configuration"]["configured_generation"].clone();
    status_json["resolved_generation"] =
        status_json["configuration"]["resolved_generation"].clone();
    status_json["effective_generation"] =
        status_json["configuration"]["effective_generation"].clone();
    if let Some(ready_model_id) = &worker_health_snapshot.ready_model_id {
        attach_ready_model_facts(&mut status_json, &application_state, ready_model_id);
    }
    if let Some(unloading_model_id) = &worker_health_snapshot.unloading_model_id {
        status_json["unloading_model_id"] = serde_json::json!(unloading_model_id);
    }
    attach_worker_memory_and_session_facts(
        &mut status_json,
        &worker_health_snapshot,
        &application_state,
    );
    attach_serving_and_astro_ssd_prompt_cache_facts(&mut status_json, &worker_health_snapshot);
    attach_progress_or_idle_unload(
        &mut status_json,
        &worker_health_snapshot,
        &application_state,
    );
    attach_client_activity_facts(
        &mut status_json,
        &worker_health_snapshot,
        &application_state,
    );
    attach_available_model_updates(&mut status_json, &application_state).await;
    Json(status_json).into_response()
}

/// Projects the live OS-verified caller summary and the external-API pause
/// switch onto `/v1/status` so Observatory Home and the macOS Menu Bar see
/// active callers on the existing 1-second status poll (#3319).
fn attach_client_activity_facts(
    status_json: &mut serde_json::Value,
    worker_health_snapshot: &crate::WorkerHealthSnapshot,
    application_state: &ApplicationState,
) {
    let active_client = application_state
        .client_activity_monitor
        .active_client_summary(worker_health_snapshot);
    status_json["active_client"] = serde_json::json!(active_client);
    status_json["external_api_paused"] = serde_json::json!(
        application_state
            .client_activity_monitor
            .is_external_api_paused()
    );
}

/// The instance and state-directory label status reports. The label comes
/// from the instance paths, which know where the state really is; a daemon
/// without a resolver (a test harness) reports a Development instance in a
/// custom directory, which no installed application accepts as its own.
fn reported_instance_identity(
    application_state: &ApplicationState,
) -> (config::AstronomicalRuntimeInstance, String) {
    let Some(runtime_config_resolver) = application_state.runtime_config_resolver.as_ref() else {
        return (
            config::AstronomicalRuntimeInstance::Development,
            config::CUSTOM_STATE_DIRECTORY_LABEL.to_owned(),
        );
    };
    let instance_paths = runtime_config_resolver.instance_paths();
    (
        instance_paths
            .runtime_instance()
            .unwrap_or(config::AstronomicalRuntimeInstance::Development),
        instance_paths.state_directory_label().to_owned(),
    )
}

/// Pure: the client-facing expert-memory mode labels.
fn expert_memory_mode_label(expert_memory_mode: ipc_protocol::ExpertMemoryMode) -> &'static str {
    match expert_memory_mode {
        ipc_protocol::ExpertMemoryMode::Resident => "resident",
        ipc_protocol::ExpertMemoryMode::Hybrid => "hybrid",
        ipc_protocol::ExpertMemoryMode::Paged => "paged",
    }
}

/// Attaches the ready model's identifier and its resolved size, preferring
/// the reloadable configuration's discovery over the daemon-side snapshot.
fn attach_ready_model_facts(
    status_json: &mut serde_json::Value,
    application_state: &ApplicationState,
    ready_model_id: &str,
) {
    status_json["ready_model_id"] = serde_json::json!(ready_model_id);
    let ready_model_size_bytes = application_state
        .reloadable_config
        .as_ref()
        .and_then(|reloadable_config| reloadable_config.read().ok())
        .and_then(|resolved_runtime_config| {
            resolved_runtime_config
                .discovered_models
                .iter()
                .find(|discovered_model| discovered_model.model_id == *ready_model_id)
                .map(|discovered_model| discovered_model.model_size_bytes)
        })
        .or_else(|| {
            application_state
                .discovered_models
                .iter()
                .find(|discovered_model| discovered_model.model_id == *ready_model_id)
                .map(|discovered_model| discovered_model.model_size_bytes)
        });
    status_json["ready_model_size_bytes"] = serde_json::json!(ready_model_size_bytes);
}

/// Attaches the worker's expert-memory mode, expert residency, memory
/// ceilings, the configured user-facing gigabyte budget, and the live
/// serving session facts.
fn attach_worker_memory_and_session_facts(
    status_json: &mut serde_json::Value,
    worker_health_snapshot: &crate::WorkerHealthSnapshot,
    application_state: &ApplicationState,
) {
    status_json["expert_memory_mode"] = serde_json::json!(
        worker_health_snapshot
            .expert_memory_mode
            .map(expert_memory_mode_label)
    );
    status_json["neural_engine_prefill"] =
        serde_json::json!(worker_health_snapshot.neural_engine_prefill);
    status_json["neural_engine_vision"] =
        serde_json::json!(worker_health_snapshot.neural_engine_vision);
    status_json["draft_model"] = serde_json::json!(worker_health_snapshot.draft_model);
    status_json["custom_metal_kernels"] =
        serde_json::json!(worker_health_snapshot.custom_metal_kernels);
    status_json["prompt_processing_chunk"] =
        serde_json::json!(worker_health_snapshot.prompt_processing_chunk);
    status_json["parallel_slots"] = serde_json::json!(worker_health_snapshot.parallel_slots);
    status_json["drafting"] = serde_json::json!({
        "last_reply": worker_health_snapshot.last_reply_drafting,
        "since_model_loaded": worker_health_snapshot.session_drafting,
    });
    status_json["last_reply_peak_mlx_memory_bytes"] =
        serde_json::json!(worker_health_snapshot.last_reply_peak_mlx_memory_bytes);
    status_json["last_reply_generation_tok_per_second"] =
        serde_json::json!(worker_health_snapshot.last_reply_generation_tok_per_second);
    status_json["model_load_in_flight"] =
        serde_json::json!(worker_health_snapshot.model_load_in_flight);
    super::expert_placement::attach_expert_placement_and_residency(
        status_json,
        worker_health_snapshot,
    );
    status_json["mlx_memory_snapshot"] =
        serde_json::json!(worker_health_snapshot.latest_mlx_memory_snapshot);
    status_json["mlx_memory_ceiling_bytes"] =
        serde_json::json!(worker_health_snapshot.mlx_memory_ceiling_bytes);
    status_json["machine_mlx_memory_ceiling_bytes"] =
        serde_json::json!(worker_health_snapshot.machine_mlx_memory_ceiling_bytes);
    status_json["wired_residency_budget_bytes"] =
        serde_json::json!(worker_health_snapshot.wired_residency_budget_bytes);
    status_json["minimum_mlx_memory_ceiling_bytes"] =
        serde_json::json!(worker_health_snapshot.minimum_mlx_memory_ceiling_bytes);
    status_json["mlx_memory_limit_error"] =
        serde_json::json!(worker_health_snapshot.mlx_memory_limit_error);
    status_json["configured_maximum_mlx_memory_gb"] = serde_json::json!(
        application_state
            .configured_config_snapshot
            .as_ref()
            .and_then(|configured_config| configured_config.read().ok())
            .and_then(|resolved_config| resolved_config.maximum_mlx_memory_bytes)
            .map(|maximum_mlx_memory_bytes| {
                // The user-facing gigabyte is the one Apple prints on the box
                // (AGENTS.md): 2³⁰ bytes.
                maximum_mlx_memory_bytes / 1_073_741_824
            })
    );
    attach_menu_bar_settings(status_json, application_state);
    attach_neural_engine_prefill_control_facts(
        status_json,
        worker_health_snapshot,
        application_state,
    );
    attach_skill_settings(status_json, application_state);
    status_json["serving_session"] = serde_json::json!({
        "completed_request_count": worker_health_snapshot.serving_session.completed_request_count,
        "total_prompt_token_count": worker_health_snapshot.serving_session.total_prompt_token_count,
        "total_reused_prompt_token_count": worker_health_snapshot.serving_session.total_reused_prompt_token_count,
        "target_prompt_work_token_count": worker_health_snapshot.serving_session.target_prompt_work_token_count,
        "target_reused_prompt_work_token_count": worker_health_snapshot.serving_session.target_reused_prompt_work_token_count,
        "average_prefill_tok_per_second": worker_health_snapshot.serving_session.average_prefill_tok_per_second,
        "average_generation_tok_per_second": worker_health_snapshot.serving_session.average_generation_tok_per_second,
        "neural_engine": neural_engine_session_facts(&worker_health_snapshot.serving_session.neural_engine),
    });
}

/// The menu-bar agent draws its item and popover from these on every poll, so a
/// change saved on Observatory's Settings page reaches the menu bar within a second.
fn attach_menu_bar_settings(
    status_json: &mut serde_json::Value,
    application_state: &ApplicationState,
) {
    let mut shows_progress_and_speed = false;
    let mut shows_technical_details = false;
    if let Some(reloadable_config) = application_state.reloadable_config.as_ref()
        && let Ok(resolved_config) = reloadable_config.read()
    {
        shows_progress_and_speed = resolved_config.menu_bar_shows_progress_and_speed;
        shows_technical_details = resolved_config.menu_bar_shows_technical_details;
    }
    status_json["menu_bar_shows_progress_and_speed"] = serde_json::json!(shows_progress_and_speed);
    status_json["menu_bar_shows_technical_details"] = serde_json::json!(shows_technical_details);
}

/// Reports the effective `chunking.neural_engine_prefill_mode` (`"on"` or
/// `"off"`) and whether the currently loaded model ships pre-baked ANE
/// text-prefill slices, so Observatory can render a single on/off switch even
/// while ANE prefill is switched off.
fn attach_neural_engine_prefill_control_facts(
    status_json: &mut serde_json::Value,
    worker_health_snapshot: &crate::WorkerHealthSnapshot,
    application_state: &ApplicationState,
) {
    let mut configured_mode = config::DEFAULT_NEURAL_ENGINE_PREFILL_MODE.to_owned();
    let mut supports_ane_prefill = matches!(
        worker_health_snapshot.neural_engine_prefill,
        Some(
            ipc_protocol::NeuralEnginePrefillStatus::ThermalOffload { .. }
                | ipc_protocol::NeuralEnginePrefillStatus::ConcurrentOverlap { .. }
        )
    );
    if let Some(reloadable_config) = application_state.reloadable_config.as_ref()
        && let Ok(resolved_config) = reloadable_config.read()
    {
        configured_mode = resolved_config.global_neural_engine_prefill_mode.clone();
        if let Some(ready_model_id) = worker_health_snapshot.ready_model_id.as_deref() {
            if let Some(policy) = resolved_config.model_policy_catalog.get(ready_model_id)
                && let ipc_protocol::WorkerModelConfiguration::Autoregressive(autoregressive) =
                    &policy.worker_model_configuration
            {
                configured_mode = autoregressive
                    .chunking
                    .resolved_neural_engine_prefill_mode()
                    .to_owned();
            }
            if let Some(discovered) = resolved_config
                .discovered_models
                .iter()
                .find(|model| model.model_id == ready_model_id)
                && discovered.revision.contains("-aneprefill-")
            {
                supports_ane_prefill = true;
            }
        }
    }
    status_json["neural_engine_prefill_mode"] = serde_json::json!(configured_mode);
    status_json["loaded_model_supports_neural_engine_thermal_offload"] =
        serde_json::json!(supports_ane_prefill);
}

/// Whether models are being told about the Astronomical skill, and the exact
/// note they are given, so Observatory and a curious person can see what the
/// engine adds to a prompt.
fn attach_skill_settings(
    status_json: &mut serde_json::Value,
    application_state: &ApplicationState,
) {
    let Some(reloadable_config) = application_state.reloadable_config.as_ref() else {
        return;
    };
    let Ok(resolved_config) = reloadable_config.read() else {
        return;
    };
    let skill_settings = &resolved_config.skill_settings;
    status_json["skill"] = serde_json::json!({
        "declared_to_models": skill_settings.declared_to_models,
        "updates_from_web": skill_settings.updates_from_web,
        "index_path": skill_settings.index_path,
        "declaration": crate::serving::skill_declaration::skill_declaration_text(
            &skill_settings.index_path
        ),
    });
}

fn neural_engine_session_facts(
    totals: &crate::serving::neural_engine_session_totals::NeuralEngineSessionTotals,
) -> serde_json::Value {
    serde_json::json!({
        "prompt_token_count": totals.prompt_token_count,
        "neural_engine_token_count": totals.neural_engine_token_count,
        "estimated_saved_ms": totals.estimated_saved_millis,
        "last_chunk_placement": totals.last_chunk_placement,
    })
}

/// Verified Hugging Face model updates waiting for user permission, projected
/// onto `/v1/status` so the Menu Bar, Chat app, and Observatory learn about
/// them through the existing status poll.
async fn attach_available_model_updates(
    status_json: &mut serde_json::Value,
    application_state: &ApplicationState,
) {
    let available_updates =
        crate::library::model_updates::collect_available_model_updates(application_state).await;
    let pending_summaries: Vec<crate::library::model_updates::StatusModelUpdateSummary> =
        available_updates
            .iter()
            .map(crate::library::model_updates::StatusModelUpdateSummary::from)
            .collect();
    status_json["available_model_updates"] = serde_json::json!(pending_summaries);
}

/// Attaches the astro SSD prompt cache hit summary derived from the worker's stats
/// event.
fn attach_serving_and_astro_ssd_prompt_cache_facts(
    status_json: &mut serde_json::Value,
    worker_health_snapshot: &crate::WorkerHealthSnapshot,
) {
    let astro_ssd_prompt_cache_summary = crate::AstroSsdPromptCacheSummary::from_worker_event(
        worker_health_snapshot.astro_ssd_prompt_cache_stats.as_ref(),
    );
    status_json["astro_ssd_prompt_cache"] = serde_json::json!({
        "hits": astro_ssd_prompt_cache_summary.hits,
        "misses": astro_ssd_prompt_cache_summary.misses,
        "tokens_saved": astro_ssd_prompt_cache_summary.tokens_saved,
        "hit_rate": astro_ssd_prompt_cache_summary.hit_rate(),
        "active": worker_health_snapshot.astro_ssd_prompt_cache_stats.is_some(),
    });
}

/// Running work reports its progress; a loaded model with nothing running and
/// no load in flight reports when it will unload instead.
fn attach_progress_or_idle_unload(
    status_json: &mut serde_json::Value,
    worker_health_snapshot: &crate::WorkerHealthSnapshot,
    application_state: &ApplicationState,
) {
    if let Some(progress) = worker_health_snapshot.active_request_progress.clone() {
        let vision_compile_pause_millis =
            worker_health_snapshot.effective_prefill_vision_compile_pause_millis();
        attach_active_request_progress(status_json, progress, vision_compile_pause_millis);
        return;
    }
    if let Some(ready_model_id) = worker_health_snapshot.ready_model_id.as_deref()
        && worker_health_snapshot.model_load_in_flight.is_none()
        && let Some(worker_handle) = application_state.worker_control.as_ref()
    {
        let exempt_from_idle_unload =
            is_ready_model_pure_neural_engine(application_state, ready_model_id);
        attach_idle_model_unload(status_json, worker_handle, exempt_from_idle_unload);
    }
}

fn is_ready_model_pure_neural_engine(
    application_state: &ApplicationState,
    ready_model_id: &str,
) -> bool {
    application_state
        .reloadable_config
        .as_ref()
        .and_then(|reloadable_config| reloadable_config.read().ok())
        .and_then(|resolved_runtime_config| {
            resolved_runtime_config
                .discovered_models
                .iter()
                .find(|model| model.model_id == ready_model_id)
                .map(|model| model.model_family == config::BONSAI_ANE_MODEL_FAMILY)
        })
        .or_else(|| {
            application_state
                .discovered_models
                .iter()
                .find(|model| model.model_id == ready_model_id)
                .map(|model| model.model_family == config::BONSAI_ANE_MODEL_FAMILY)
        })
        .unwrap_or(false)
}

/// Says when an idle loaded model unloads, so Overview can show it. Present
/// only while a model is loaded and nothing runs; `remaining_seconds` is null
/// when the span is 0 or when the loaded model is a 0-GPU pure-ANE bundle kept
/// resident across idle pauses.
fn attach_idle_model_unload(
    status_json: &mut serde_json::Value,
    worker_handle: &WorkerHandle,
    exempt_from_idle_unload: bool,
) {
    let countdown = worker_handle.idle_model_unload_countdown();
    let remaining_seconds = if exempt_from_idle_unload {
        None
    } else {
        countdown.remaining_seconds
    };
    status_json["idle_model_unload"] = serde_json::json!({
        "after_seconds": countdown.after_seconds,
        "remaining_seconds": remaining_seconds,
    });
}

/// The preparation progress: no token progress to invent, the elapsed
/// times, and the residency counts only when the announcement carried them.
fn generation_preparation_progress(
    request_started_at: tokio::time::Instant,
    preparation_started_at: tokio::time::Instant,
    preparation_residency_counts: Option<crate::PreparationResidencyCounts>,
) -> serde_json::Value {
    let mut preparation_progress = serde_json::json!({
        "phase": "generation_preparation",
        "processed_tokens": 0,
        "total_tokens": 1,
        "elapsed_ms": u64::try_from(preparation_started_at.elapsed().as_millis()).unwrap_or(u64::MAX),
        "request_elapsed_ms": u64::try_from(request_started_at.elapsed().as_millis()).unwrap_or(u64::MAX),
    });
    if let Some(preparation_residency_counts) = preparation_residency_counts {
        preparation_progress["total_layer_count"] =
            serde_json::json!(preparation_residency_counts.total_layer_count);
        preparation_progress["resident_expert_count"] =
            serde_json::json!(preparation_residency_counts.resident_expert_count);
        preparation_progress["resident_expert_payload_bytes"] =
            serde_json::json!(preparation_residency_counts.resident_expert_payload_bytes);
    }
    preparation_progress
}

/// The prompt clock the status reports. While prompt tokens remain it runs
/// live from the start of the active text-prefill phase (excluding prior model
/// load, cold ANE vision compile, image encoding, and cache restore, #3785),
/// so a long chunk still shows time passing. Once every prompt token is
/// processed it stops at the worker's measured prompt time: whatever runs after
/// that (decode residency, the first forward) is not prompt work, and letting
/// the clock run made a finished 20-token prompt read "100% · 2 avg tok/s".
fn prompt_progress_elapsed_millis(
    processed_tokens: u32,
    total_tokens: u32,
    measured_prompt_elapsed_millis: u64,
    prefill_phase_elapsed: std::time::Duration,
) -> u64 {
    if processed_tokens >= total_tokens {
        return measured_prompt_elapsed_millis;
    }
    measured_prompt_elapsed_millis
        .max(u64::try_from(prefill_phase_elapsed.as_millis()).unwrap_or(u64::MAX))
}

/// Whether `prompt_layer_progress` spans the entire prompt in one layer-major
/// pass so `completed_layers / total_layers` equals whole-prompt completion.
/// Multi-group prefills publish interpolated `processed_tokens` instead so
/// progress bars and ETA advance monotonically across groups without looping
/// back to 0% on every group boundary.
const fn is_whole_prompt_layer_progress(
    processed_tokens: u32,
    total_tokens: u32,
    prompt_layer_progress: ipc_protocol::WorkerPromptLayerProgress,
) -> bool {
    processed_tokens == 0
        && (prompt_layer_progress.group_token_count == 0
            || prompt_layer_progress.group_token_count >= total_tokens)
}

/// Says how many layers have read the prompt, while it is read one layer at
/// a time as a single whole-prompt pass: no token is finished until the last
/// layer, so the token counts alone would show no progress.
fn attach_prompt_layer_progress(
    status_json: &mut serde_json::Value,
    prompt_layer_progress: Option<ipc_protocol::WorkerPromptLayerProgress>,
) {
    let Some(prompt_layer_progress) = prompt_layer_progress else {
        return;
    };
    status_json["progress"]["completed_layers"] =
        serde_json::json!(prompt_layer_progress.completed_layer_count);
    status_json["progress"]["total_layers"] = serde_json::json!(prompt_layer_progress.layer_count);
}

/// Attaches the live active-request progress, keeping the worker protocol's
/// phase state out of the daemon's JSON contract one arm at a time.
fn attach_active_request_progress(
    status_json: &mut serde_json::Value,
    progress: ActiveRequestProgress,
    prefill_vision_compile_pause_millis: u64,
) {
    match progress {
        ActiveRequestProgress::PromptPreparation {
            stage,
            completed_units,
            total_units,
            phase_started_at,
            elapsed_millis,
        } => {
            status_json["progress"] = prompt_preparation_progress_json(
                stage,
                completed_units,
                total_units,
                phase_started_at,
                elapsed_millis,
            );
        }
        prefill @ ActiveRequestProgress::Prefill { .. } => {
            attach_prefill_progress(status_json, prefill, prefill_vision_compile_pause_millis);
        }
        ActiveRequestProgress::Generation {
            generated_token_count,
            maximum_output_tokens,
            elapsed_millis,
        } => {
            status_json["progress"] = serde_json::json!({
                "phase": "generation",
                "processed_tokens": generated_token_count,
                // Zero encodes an unbounded request so existing UI/menu decoders
                // keep a uniform UInt32 `total_tokens` contract.
                "total_tokens": maximum_output_tokens.unwrap_or(0),
                "elapsed_ms": elapsed_millis,
            });
        }
        ActiveRequestProgress::GenerationPreparation {
            request_started_at,
            preparation_started_at,
            preparation_residency_counts,
        } => {
            status_json["progress"] = generation_preparation_progress(
                request_started_at,
                preparation_started_at,
                preparation_residency_counts,
            );
        }
        ActiveRequestProgress::ImageGeneration {
            phase,
            completed_steps,
            total_steps,
            elapsed_millis,
        } => {
            status_json["progress"] = serde_json::json!({
                "phase": phase,
                "completed_steps": completed_steps,
                "total_steps": total_steps,
                "elapsed_ms": elapsed_millis,
            });
        }
        ActiveRequestProgress::NgramDatabase {
            model_id,
            operation_label,
            detail,
            started_at,
            completed_percent,
        } => {
            status_json["progress"] = ngram_database_progress_json(
                model_id,
                operation_label,
                detail,
                started_at,
                completed_percent,
            );
        }
    }
}

fn attach_prefill_progress(
    status_json: &mut serde_json::Value,
    progress: ActiveRequestProgress,
    prefill_vision_compile_pause_millis: u64,
) {
    let ActiveRequestProgress::Prefill {
        prompt_processing_phase,
        processed_tokens,
        total_tokens,
        elapsed_millis,
        phase_started_at,
        completed_prefill_chunk_tokens,
        prompt_layer_progress,
    } = progress
    else {
        return;
    };
    let publishes_whole_prompt_layers = prompt_layer_progress.is_some_and(|layer_progress| {
        is_whole_prompt_layer_progress(processed_tokens, total_tokens, layer_progress)
    });
    let reported_processed_tokens = if publishes_whole_prompt_layers {
        processed_tokens
    } else {
        crate::worker::generation::prefill_progress::running_prefill_token_count(
            processed_tokens,
            total_tokens,
            prompt_layer_progress,
        )
    };
    // Subtract mid-prefill cold ANE vision bucket compilation time so a
    // one-time Core ML compile never drags reported reading tok/s down (#3799).
    let adjusted_phase_elapsed =
        phase_started_at
            .elapsed()
            .saturating_sub(std::time::Duration::from_millis(
                prefill_vision_compile_pause_millis,
            ));
    let live_elapsed_millis = prompt_progress_elapsed_millis(
        reported_processed_tokens,
        total_tokens,
        elapsed_millis,
        adjusted_phase_elapsed,
    );
    status_json["progress"] = serde_json::json!({
        "phase": prompt_processing_phase,
        "processed_tokens": reported_processed_tokens,
        "total_tokens": total_tokens,
        "elapsed_ms": live_elapsed_millis,
    });
    if let Some(completed_prefill_chunk_tokens) = completed_prefill_chunk_tokens {
        status_json["progress"]["completed_prefill_chunk_tokens"] =
            serde_json::json!(completed_prefill_chunk_tokens);
    }
    if publishes_whole_prompt_layers {
        attach_prompt_layer_progress(status_json, prompt_layer_progress);
    }
}

fn prompt_preparation_progress_json(
    stage: ipc_protocol::PromptPreparationStage,
    completed_units: u32,
    total_units: u32,
    phase_started_at: tokio::time::Instant,
    elapsed_millis: u64,
) -> serde_json::Value {
    let live_elapsed_millis = if total_units > 0 && completed_units >= total_units {
        elapsed_millis
    } else {
        elapsed_millis
            .max(u64::try_from(phase_started_at.elapsed().as_millis()).unwrap_or(u64::MAX))
    };
    serde_json::json!({
        "phase": stage.status_phase_label(),
        "completed_steps": completed_units,
        "total_steps": total_units,
        "elapsed_ms": live_elapsed_millis,
    })
}

fn ngram_database_progress_json(
    model_id: String,
    operation_label: &'static str,
    detail: String,
    started_at: tokio::time::Instant,
    completed_percent: Option<u8>,
) -> serde_json::Value {
    let (completed_steps, total_steps) = match completed_percent {
        Some(pct) => (u32::from(pct.min(100)), 100_u32),
        None => (0_u32, 0_u32),
    };
    serde_json::json!({
        "phase": "ngram_database",
        "completed_steps": completed_steps,
        "total_steps": total_steps,
        "elapsed_ms": u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX),
        "model_id": model_id,
        "operation": operation_label,
        "detail": detail,
    })
}

#[cfg(test)]
#[path = "status_tests.rs"]
mod status_tests;
