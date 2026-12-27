//! Config-reload diff logic for `POST /v1/config/reload`.
//!
//! This module classifies the difference between the currently resolved
//! runtime config and a candidate config into one of three decisions:
//! no worker restart, worker restart, or full REST API restart.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use config::{
    AstroSsdPromptCacheConfig, AstronomicalConfig, AstronomicalConfigError,
    AstronomicalInstancePaths, AstronomicalRuntimeInstance, DiscoveredModel, DiscoveredModelError,
    EffectiveModelDiscoveryError, LogLevel, LoggingConfig, ModelCapabilities,
    ModelDiscoveryDiagnostic, ModelDiscoveryDiagnosticCode, ResolvedModelConfig,
};
use ipc_protocol::{
    WorkerDecodeAstroExpertCachePolicy, WorkerLogLevel, WorkerStartupConfiguration,
};
use thiserror::Error;

use crate::RuntimeModelPolicy;
use crate::config::model_request_default_changes::{
    model_policies_differ_beyond_request_defaults, model_request_defaults_differ,
};
use crate::config::resolved_model_policy_catalog::ResolvedModelPolicyCatalog;

/// Immutable snapshot of every resolved runtime value the daemon needs
/// to decide whether a config reload requires a worker restart, a full REST
/// API restart, or only an in-place update.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResolvedRuntimeConfig {
    /// Privacy-safe identity of the accepted semantic configuration document.
    pub configuration_generation: String,
    /// Resolved worker executable path used to spawn or replace the worker.
    pub worker_executable_path: PathBuf,
    /// The declared home of compiled Neural Engine programs.
    pub neural_engine_program_directory: PathBuf,
    /// All Qwen3.5-MoE-family models discovered from the resolved directories.
    pub discovered_models: Vec<DiscoveredModel>,
    /// Path-safe authored-root conflicts excluded from executable discovery.
    pub model_discovery_diagnostics: Vec<ModelDiscoveryDiagnostic>,
    /// Configured discovery roots, including roots that currently contain no model.
    pub configured_model_directories: Vec<PathBuf>,
    /// Canonical requestable identity to resolved directory and execution policy.
    pub model_policy_catalog: Arc<HashMap<String, RuntimeModelPolicy>>,
    /// Configured preferences retained while their canonical target is absent.
    pub unmatched_model_config_ids: Vec<String>,
    /// Optional user-configured MLX memory ceiling in exact bytes.
    pub maximum_mlx_memory_bytes: Option<u64>,
    /// Optional user-configured parallel chat request slots (`1..=8`); `None` lets the engine choose automatically.
    pub parallel_slots: Option<u8>,
    /// Whether workers renew Metal residency; fixed for each worker's lifetime.
    pub metal_residency_refresh_enabled: bool,
    /// Seconds an unused model stays loaded; zero keeps it. Applied live.
    pub idle_model_unload_seconds: u64,
    /// Whether the menu bar item writes progress and speed beside its icon. Applied live;
    /// the daemon only reports it, because the menu-bar agent is what draws the item.
    pub menu_bar_shows_progress_and_speed: bool,
    /// Whether the menu bar popover shows its technical rows. Applied live, like the above.
    pub menu_bar_shows_technical_details: bool,
    /// Whether models are told about the Astronomical skill, where it is, and
    /// whether it is kept current from the web. Applied live.
    pub skill_settings: crate::SkillSettings,
    /// Performance attribution preference captured by the worker at startup.
    pub performance_attribution_enabled: bool,
    /// Whether the worker may read and write the `astro_ssd_prompt_cache`.
    pub astro_ssd_prompt_cache_enabled: bool,
    /// Authored `astro_ssd_prompt_cache` toggle before the enabled-by-default policy is applied.
    pub configured_astro_ssd_prompt_cache_enabled: Option<bool>,
    /// Authored `astro_ssd_prompt_cache` capacity before the 50 GB default is applied.
    pub configured_astro_ssd_prompt_cache_maximum_size_bytes: Option<u64>,
    /// Resolved SSD-backed astro SSD prompt cache policy (worker-startup field).
    pub astro_ssd_prompt_cache_config: AstroSsdPromptCacheConfig,
    /// Resolved daemon bind address (REST API restart required to change).
    pub bind_address: String,
    /// Resolved logging policy (REST API restart required to change).
    pub logging_config: LoggingConfig,
}

/// Resolves startup and reload config from one user configuration directory.
#[derive(Clone, Debug)]
pub struct ResolvedRuntimeConfigResolver {
    instance_paths: AstronomicalInstancePaths,
    fallback_worker_executable_path: PathBuf,
}

impl ResolvedRuntimeConfigResolver {
    #[must_use]
    /// Resolves temporary or user-selected Development-shaped test state.
    pub fn for_development_home_directory(
        development_home_directory: PathBuf,
        fallback_worker_executable_path: PathBuf,
    ) -> Self {
        Self {
            instance_paths: AstronomicalInstancePaths::for_home_directory(
                development_home_directory,
                AstronomicalRuntimeInstance::Development,
            ),
            fallback_worker_executable_path,
        }
    }

    #[must_use]
    pub const fn for_instance(
        instance_paths: AstronomicalInstancePaths,
        fallback_worker_executable_path: PathBuf,
    ) -> Self {
        Self {
            instance_paths,
            fallback_worker_executable_path,
        }
    }

    #[must_use]
    pub fn state_directory(&self) -> &std::path::Path {
        self.instance_paths.state_directory()
    }

    #[must_use]
    pub const fn instance_paths(&self) -> &AstronomicalInstancePaths {
        &self.instance_paths
    }

    /// Loads and resolves the current config file.
    pub fn load(&self) -> Result<ResolvedRuntimeConfig, ResolvedRuntimeConfigError> {
        let user_config =
            AstronomicalConfig::load_from_instance_paths(self.instance_paths.clone())?;
        self.resolve(&user_config)
    }

    /// Resolves one already-loaded config using startup-equivalent precedence.
    pub fn resolve(
        &self,
        user_config: &AstronomicalConfig,
    ) -> Result<ResolvedRuntimeConfig, ResolvedRuntimeConfigError> {
        let daemon_bind_address = self
            .instance_paths
            .validate_configured_bind_address(user_config.daemon_bind_address()?)?;
        let configured_model_directories = user_config.model_directories().to_vec();
        let (mut discovered_models, model_discovery_diagnostics) =
            self.discover_effective_models(&configured_model_directories)?;
        log_unavailable_model_directories(
            &configured_model_directories,
            &model_discovery_diagnostics,
        );
        let artifact_context_windows = discovered_models
            .iter()
            .filter_map(|model| match &model.capabilities {
                ModelCapabilities::Chat(capabilities) => {
                    Some((model.model_id.clone(), capabilities.context_window))
                }
                _ => None,
            })
            .collect::<HashMap<_, _>>();
        let unmatched_model_config_ids =
            unmatched_model_config_ids(user_config, &discovered_models);
        for discovered_model in &mut discovered_models {
            if let ModelCapabilities::Chat(capabilities) = &discovered_model.capabilities {
                let resolved_model_config = user_config.resolved_discovered_model_config(
                    &discovered_model.model_id,
                    discovered_model.provider_model_id.as_deref(),
                    capabilities.context_window,
                )?;
                apply_effective_model_limits(discovered_model, &resolved_model_config);
            }
        }
        let model_policy_catalog = ResolvedModelPolicyCatalog::resolve(
            user_config,
            &discovered_models,
            &artifact_context_windows,
            Some(self.state_directory()),
        )?;
        let astro_ssd_prompt_cache_config = user_config.astro_ssd_prompt_cache()?;
        let logging_config = user_config.logging()?;
        let configuration_generation = crate::ResolvedConfigurationGeneration::derive(
            user_config.generation(),
            &discovered_models,
            &model_policy_catalog,
            &unmatched_model_config_ids,
        )?;
        Ok(ResolvedRuntimeConfig {
            neural_engine_program_directory: user_config.neural_engine_program_directory(),
            configuration_generation,
            worker_executable_path: self.fallback_worker_executable_path.clone(),
            discovered_models,
            model_discovery_diagnostics,
            configured_model_directories,
            model_policy_catalog,
            unmatched_model_config_ids,
            maximum_mlx_memory_bytes: user_config.maximum_mlx_memory_bytes()?,
            parallel_slots: user_config.parallel_slots(),
            metal_residency_refresh_enabled: user_config.metal_residency_refresh_enabled(),
            idle_model_unload_seconds: user_config.idle_model_unload_seconds(),
            menu_bar_shows_progress_and_speed: user_config.menu_bar_shows_progress_and_speed(),
            menu_bar_shows_technical_details: user_config.menu_bar_shows_technical_details(),
            skill_settings: crate::SkillSettings::resolve(
                user_config,
                &self.instance_paths.skill_directory(),
            ),
            performance_attribution_enabled: user_config.performance_attribution_enabled(),
            astro_ssd_prompt_cache_enabled: user_config.astro_ssd_prompt_cache_enabled(),
            configured_astro_ssd_prompt_cache_enabled: user_config
                .configured_astro_ssd_prompt_cache_enabled(),
            configured_astro_ssd_prompt_cache_maximum_size_bytes: user_config
                .configured_astro_ssd_prompt_cache_maximum_size_bytes()?,
            astro_ssd_prompt_cache_config,
            bind_address: daemon_bind_address.to_string(),
            logging_config,
        })
    }

    fn discover_effective_models(
        &self,
        configured_model_directories: &[PathBuf],
    ) -> Result<(Vec<DiscoveredModel>, Vec<ModelDiscoveryDiagnostic>), ResolvedRuntimeConfigError>
    {
        let effective_discovery = config::discover_effective_models(
            &self.instance_paths.models_directory(),
            configured_model_directories,
        )
        .map_err(|discovery_error| match discovery_error {
            EffectiveModelDiscoveryError::AutomaticModelDirectoryMetadata {
                directory_path,
                source,
            } => ResolvedRuntimeConfigError::AutomaticModelDirectoryMetadata {
                model_directory: directory_path,
                source,
            },
            EffectiveModelDiscoveryError::Discovered(source) => {
                ResolvedRuntimeConfigError::ModelDiscovery(source)
            }
        })?;
        Ok((
            effective_discovery.discovered_models,
            effective_discovery.diagnostics,
        ))
    }
}

impl ResolvedRuntimeConfig {
    /// Updates `model_policy_catalog` when a Qwen4 N-gram mutation switches `model_id`
    /// between its untouched base checkpoint and its writable clone.
    pub(crate) fn refresh_ngram_serving_directory(
        &mut self,
        state_directory: &std::path::Path,
        model_id: &str,
    ) -> Option<Arc<HashMap<String, RuntimeModelPolicy>>> {
        let discovered = self
            .discovered_models
            .iter()
            .find(|entry| entry.model_id == model_id)?;
        let desired_dir =
            crate::config::resolved_model_policy_catalog::resolve_chat_serving_directory(
                Some(state_directory),
                model_id,
                &discovered.model_directory,
            );
        if self
            .model_policy_catalog
            .get(model_id)
            .is_some_and(|existing| existing.model_directory == desired_dir)
        {
            return None;
        }
        let mut updated_map = (*self.model_policy_catalog).clone();
        if let Some(policy) = updated_map.get_mut(model_id) {
            policy.model_directory = desired_dir;
        }
        let updated_arc = Arc::new(updated_map);
        self.model_policy_catalog = Arc::clone(&updated_arc);
        Some(updated_arc)
    }

    /// Converts daemon-resolved worker settings into the IPC bootstrap DTO.
    #[must_use]
    pub fn worker_startup_configuration(&self) -> WorkerStartupConfiguration {
        WorkerStartupConfiguration {
            configuration_generation: self.configuration_generation.clone(),
            neural_engine_program_directory: self.neural_engine_program_directory.clone(),
            global_astro_ssd_prompt_cache_root_directory: self
                .astro_ssd_prompt_cache_config
                .global_astro_ssd_prompt_cache_root_directory()
                .clone(),
            global_astro_ssd_prompt_cache_maximum_size_bytes: self
                .astro_ssd_prompt_cache_config
                .global_astro_ssd_prompt_cache_maximum_size_bytes(),
            astro_ssd_prompt_cache_enabled: self.astro_ssd_prompt_cache_enabled,
            configured_maximum_mlx_memory_bytes: self.maximum_mlx_memory_bytes,
            performance_attribution_enabled: self.performance_attribution_enabled,
            decode_astro_expert_cache_policy: WorkerDecodeAstroExpertCachePolicy::Baseline,
            logging_directory: self.logging_config.directory().to_path_buf(),
            logging_level: match self.logging_config.level() {
                LogLevel::Error => WorkerLogLevel::Error,
                LogLevel::Warn => WorkerLogLevel::Warn,
                LogLevel::Info => WorkerLogLevel::Info,
                LogLevel::Debug => WorkerLogLevel::Debug,
                LogLevel::Trace => WorkerLogLevel::Trace,
            },
            retained_log_file_count: self.logging_config.retained_files(),
            metal_residency_refresh_enabled: self.metal_residency_refresh_enabled,
            parallel_slots: self.parallel_slots,
        }
    }
}

/// Failure while loading or resolving runtime config for startup/reload.
#[derive(Debug, Error)]
pub enum ResolvedRuntimeConfigError {
    #[error("invalid Astronomical configuration: {0}")]
    Configuration(#[from] AstronomicalConfigError),
    /// Metadata access failed before the optional automatic root could be classified as present.
    #[error("failed to inspect automatic model directory {model_directory:?}: {source}")]
    AutomaticModelDirectoryMetadata {
        model_directory: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to discover models: {0}")]
    ModelDiscovery(#[from] DiscoveredModelError),
    #[error("failed to derive the resolved configuration generation")]
    ResolvedGeneration(#[from] serde_json::Error),
}

/// Result of comparing the current resolved config with a candidate.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ConfigReloadDecision {
    /// All changed fields were applied in-place without restarting the worker.
    NoWorkerRestart {
        reloaded_fields: Vec<String>,
        discovered_model_count: usize,
    },
    /// At least one worker-startup field changed; the worker must be replaced.
    RestartWorker {
        reloaded_fields: Vec<String>,
        discovered_model_count: usize,
    },
    /// At least one REST-API-only field changed; a full restart is required.
    RestApiRestartRequired {
        reloaded_fields: Vec<String>,
        restart_required_fields: Vec<String>,
        discovered_model_count: usize,
    },
}

impl ConfigReloadDecision {
    #[must_use]
    pub fn discovered_model_count(&self) -> usize {
        match self {
            Self::NoWorkerRestart {
                discovered_model_count,
                ..
            }
            | Self::RestartWorker {
                discovered_model_count,
                ..
            }
            | Self::RestApiRestartRequired {
                discovered_model_count,
                ..
            } => *discovered_model_count,
        }
    }

    #[must_use]
    pub fn reloaded_fields(&self) -> &[String] {
        match self {
            Self::NoWorkerRestart {
                reloaded_fields, ..
            }
            | Self::RestartWorker {
                reloaded_fields, ..
            }
            | Self::RestApiRestartRequired {
                reloaded_fields, ..
            } => reloaded_fields,
        }
    }

    #[must_use]
    pub fn worker_restart_required(&self) -> bool {
        matches!(self, Self::RestartWorker { .. })
    }
}

/// Pure comparison between two resolved configs.
pub struct ConfigReloadDiff;

impl ConfigReloadDiff {
    /// Compares `current` against `candidate` and returns the reload decision.
    #[must_use]
    pub fn compare(
        current: &ResolvedRuntimeConfig,
        candidate: &ResolvedRuntimeConfig,
    ) -> ConfigReloadDecision {
        let mut in_place_reloaded_fields = in_place_field_changes(current, candidate);
        let mut worker_restart_reloaded_fields = worker_restart_field_changes(current, candidate);
        let mut restart_required_fields = Vec::new();

        if current.performance_attribution_enabled != candidate.performance_attribution_enabled {
            // Daemon and worker attribution share one setting, while the daemon writer is
            // opened before the listener binds. An application restart keeps both owners aligned.
            restart_required_fields.push("diagnostics.performance_attribution_enabled".to_owned());
        }
        if current.bind_address != candidate.bind_address {
            restart_required_fields.push("daemon.bind_address".to_owned());
        }
        if current.logging_config != candidate.logging_config {
            restart_required_fields.push("logging".to_owned());
        }
        if current.configuration_generation != candidate.configuration_generation
            && in_place_reloaded_fields.is_empty()
            && worker_restart_reloaded_fields.is_empty()
            && restart_required_fields.is_empty()
        {
            worker_restart_reloaded_fields.push("resolved_configuration".to_owned());
        }

        let discovered_model_count = candidate.discovered_models.len();

        if !restart_required_fields.is_empty() {
            return ConfigReloadDecision::RestApiRestartRequired {
                reloaded_fields: in_place_reloaded_fields,
                restart_required_fields,
                discovered_model_count,
            };
        }
        if !worker_restart_reloaded_fields.is_empty() {
            in_place_reloaded_fields.extend(worker_restart_reloaded_fields);
            return ConfigReloadDecision::RestartWorker {
                reloaded_fields: in_place_reloaded_fields,
                discovered_model_count,
            };
        }
        ConfigReloadDecision::NoWorkerRestart {
            reloaded_fields: in_place_reloaded_fields,
            discovered_model_count,
        }
    }
}

/// The changed settings the running worker and listener can take as they
/// are, in report order.
fn in_place_field_changes(
    current: &ResolvedRuntimeConfig,
    candidate: &ResolvedRuntimeConfig,
) -> Vec<String> {
    let mut changed_fields = Vec::new();
    if current.maximum_mlx_memory_bytes != candidate.maximum_mlx_memory_bytes {
        changed_fields.push("maximum_mlx_memory_gb".to_owned());
    }
    if current.idle_model_unload_seconds != candidate.idle_model_unload_seconds {
        changed_fields.push("idle_model_unload_seconds".to_owned());
    }
    changed_fields.extend(menu_bar_field_changes(current, candidate));
    changed_fields.extend(skill_field_changes(current, candidate));
    if model_request_defaults_differ(
        &current.model_policy_catalog,
        &candidate.model_policy_catalog,
    ) {
        changed_fields.push("model_generation_defaults".to_owned());
    }
    changed_fields
}

/// The changed menu-bar display switches. Only the menu-bar agent reads them, through the
/// status document, so they always apply in place.
fn menu_bar_field_changes(
    current: &ResolvedRuntimeConfig,
    candidate: &ResolvedRuntimeConfig,
) -> Vec<String> {
    let mut changed_fields = Vec::new();
    if current.menu_bar_shows_progress_and_speed != candidate.menu_bar_shows_progress_and_speed {
        changed_fields.push("menu_bar.show_progress_and_speed".to_owned());
    }
    if current.menu_bar_shows_technical_details != candidate.menu_bar_shows_technical_details {
        changed_fields.push("menu_bar.show_technical_details".to_owned());
    }
    changed_fields
}

/// The changed skill switches. The daemon applies both itself, on the next
/// request and the next update check, so they always apply in place.
fn skill_field_changes(
    current: &ResolvedRuntimeConfig,
    candidate: &ResolvedRuntimeConfig,
) -> Vec<String> {
    let mut changed_fields = Vec::new();
    if current.skill_settings.declared_to_models != candidate.skill_settings.declared_to_models {
        changed_fields.push("skill.declare_to_models".to_owned());
    }
    if current.skill_settings.updates_from_web != candidate.skill_settings.updates_from_web {
        changed_fields.push("skill.update_from_web".to_owned());
    }
    changed_fields
}

/// The changed settings only a replacement worker can pick up, in report order.
fn worker_restart_field_changes(
    current: &ResolvedRuntimeConfig,
    candidate: &ResolvedRuntimeConfig,
) -> Vec<String> {
    let mut changed_fields = Vec::new();
    if current.configured_model_directories != candidate.configured_model_directories {
        changed_fields.push("model_directories".to_owned());
    }
    if current.discovered_models != candidate.discovered_models {
        changed_fields.push("discovered_model_artifacts".to_owned());
    }
    if model_policies_differ_beyond_request_defaults(
        &current.model_policy_catalog,
        &candidate.model_policy_catalog,
    ) {
        changed_fields.push("model_policies".to_owned());
    }
    if current.unmatched_model_config_ids != candidate.unmatched_model_config_ids {
        // Replacement keeps the worker acknowledgement aligned with the complete resolved
        // generation while the unmatched policy itself remains dormant and non-blocking.
        changed_fields.push("dormant_model_policies".to_owned());
    }
    changed_fields.extend(worker_runtime_toggle_changes(current, candidate));
    changed_fields
}

/// Worker-lifetime runtime and SSD prompt-cache switches that require a
/// replacement worker process to take effect.
fn worker_runtime_toggle_changes(
    current: &ResolvedRuntimeConfig,
    candidate: &ResolvedRuntimeConfig,
) -> Vec<String> {
    let mut changed_fields = Vec::new();
    if current.metal_residency_refresh_enabled != candidate.metal_residency_refresh_enabled {
        // MLX reads this once when the worker creates its Metal device, so only a
        // new worker process can pick up the change.
        changed_fields.push("metal_residency_refresh_enabled".to_owned());
    }
    if current.parallel_slots != candidate.parallel_slots {
        changed_fields.push("parallel_slots".to_owned());
    }
    if current.astro_ssd_prompt_cache_enabled != candidate.astro_ssd_prompt_cache_enabled {
        changed_fields.push("astro_ssd_prompt_cache_enabled".to_owned());
    }
    if current.astro_ssd_prompt_cache_config != candidate.astro_ssd_prompt_cache_config {
        changed_fields.push("ssd_prompt_cache".to_owned());
    }
    changed_fields
}

fn apply_effective_model_limits(
    discovered_model: &mut DiscoveredModel,
    resolved_model_config: &ResolvedModelConfig,
) {
    let ModelCapabilities::Chat(capabilities) = &mut discovered_model.capabilities else {
        return;
    };
    let effective_maximum_context_tokens = resolved_model_config
        .maximum_context_tokens()
        .unwrap_or(capabilities.context_window);
    capabilities.context_window = effective_maximum_context_tokens;
    // Input and output are independent maxima; request admission enforces their combined context.
    capabilities.max_input_tokens = effective_maximum_context_tokens.saturating_sub(1);
    capabilities.max_output_tokens =
        u32::from(u16::MAX).min(effective_maximum_context_tokens.saturating_sub(1));
}

fn log_unavailable_model_directories(
    configured_model_directories: &[PathBuf],
    model_discovery_diagnostics: &[ModelDiscoveryDiagnostic],
) {
    for diagnostic in model_discovery_diagnostics {
        if diagnostic.code != ModelDiscoveryDiagnosticCode::UnavailableModelDirectory {
            continue;
        }
        for configured_root_number in &diagnostic.configured_root_numbers {
            let model_directory =
                configured_root_number
                    .checked_sub(1)
                    .and_then(|configured_root_index| {
                        configured_model_directories.get(configured_root_index)
                    });
            tracing::warn!(
                configured_root_number,
                model_directory = model_directory
                    .map(|model_directory| model_directory.display().to_string())
                    .as_deref(),
                "skipping unavailable model directory; remaining models stay available"
            );
        }
    }
}

/// The `models` entries that configure no discovered model: none matches, another entry
/// configures it instead, or it names a different organisation's model of the same name.
fn unmatched_model_config_ids(
    user_config: &AstronomicalConfig,
    discovered_models: &[DiscoveredModel],
) -> Vec<String> {
    let mut unmatched_ids = Vec::new();
    for entry_report in user_config.model_config_entry_reports(discovered_models) {
        if !entry_report.applies() {
            unmatched_ids.push(entry_report.configured_model_id);
        }
    }
    unmatched_ids
}
