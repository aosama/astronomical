#![forbid(unsafe_code)]

use std::{net::SocketAddr, path::PathBuf};

mod astro_neural_engine_program_cache;
mod astro_ssd_prompt_cache_config;
mod astronomical_runtime_instance;
mod chunking_config;
mod config_document;
mod config_document_edit;
mod config_error;
mod config_field_renames;
mod config_file;
mod config_schema_for_this_build;
mod config_transaction;
mod configuration_generation;
mod default_model;
mod duplicate_key_json;
mod exhaustive_table;
mod in_memory_chunk_setting_move;
mod legacy_config_migration;
mod logging_config;
mod macos_trash;
mod maximum_mlx_memory;
mod model_config_entries;
mod resolved_model_config;

pub use astro_neural_engine_program_cache::{
    ListedNeuralEngineProgramSet, NEURAL_ENGINE_PROGRAM_DIRECTORY_NAME,
    NEURAL_ENGINE_PROGRAM_MANIFEST_FILE_NAME, NEURAL_ENGINE_PROGRAM_SPEED_RECORD_FILE_NAME,
    NeuralEngineProgramSetManifest, astro_neural_engine_program_cache_directory_for_model,
    directory_byte_count, list_neural_engine_program_sets, model_weights_fingerprint,
    program_pruning::{
        PruneProgramSetsError, PruneProgramSetsTarget, PrunedNeuralEngineProgramModel,
        prune_neural_engine_program_sets, reclaim_not_worthwhile_program_sets,
    },
    remove_other_weights_of_model,
};
pub use astro_ssd_prompt_cache_config::AstroSsdPromptCacheConfig;
pub use astronomical_runtime_instance::{
    AstronomicalInstancePaths, AstronomicalRuntimeInstance, CUSTOM_STATE_DIRECTORY_LABEL,
};
pub use chunking_config::{
    ChunkingConfig, ConfiguredChunkingFields,
    DEFAULT_ASTRO_SSD_PROMPT_CACHE_COMMON_PREFIX_STRIDE_BLOCKS,
    DEFAULT_EXPERIMENTAL_SSD_PAGING_GENERATION_GRAPH_SUBMISSION_LAYER_INTERVAL,
    DEFAULT_FIXED_SSD_STREAMING_PROMPT_PROCESSING_CHUNK_SIZE_TOKENS,
    DEFAULT_FULL_ATTENTION_KEY_VALUE_GROWTH_TOKENS,
    DEFAULT_PREFILL_GRAPH_SUBMISSION_LAYER_INTERVAL,
    LEGACY_DEFAULT_FIXED_SSD_STREAMING_PROMPT_PROCESSING_CHUNK_SIZE_TOKENS,
    should_materialize_ssd_streaming_chunk_default,
};
pub use config_document_edit::{
    ConfigDocumentSnapshot, config_schema_bytes, read_config_document, reset_config_document,
    save_config_document, validate_config_document,
};
pub use config_error::AstronomicalConfigError;
pub use config_schema_for_this_build::config_schema_for_this_build;
pub use default_model::{
    BUILTIN_DEFAULT_DECISION_MODEL_ID, BUILTIN_DEFAULT_IMAGE_MODEL_ID, BUILTIN_DEFAULT_MODEL_ID,
    BUILTIN_DEFAULT_SPEECH_MODEL_ID, BUILTIN_DEFAULT_TRANSCRIPTION_MODEL_ID,
    DefaultModelConfigUpdate, commit_default_model_update, prepare_default_model_update,
    write_default_model,
};
pub use logging_config::{LogLevel, LoggingConfig};
pub use macos_trash::{MacTrashCommand, PathTrash, PathTrashError};
pub use maximum_mlx_memory::{
    MaximumMlxMemoryConfigUpdate, commit_maximum_mlx_memory_gb_update,
    maximum_mlx_memory_gb_to_bytes, prepare_maximum_mlx_memory_gb_update,
    write_maximum_mlx_memory_gb,
};
pub use model_config_entries::{
    ModelConfigEntryOutcome, ModelConfigEntryReport, SettingsFreeModelKind,
};
pub use model_discovery::SpeechModelCapabilities;
pub use model_discovery::{
    ChatModelCapabilities, ClassifiedModelArtifact, DecisionModelCapabilities, DiscoveredModel,
    DiscoveredModelError, EffectiveModelDiscovery, EffectiveModelDiscoveryError,
    EmbeddingModelCapabilities, ImageDirectoryEvidence, ImageGenerationCapabilities,
    ModelCapabilities, ModelDiscoveryDiagnostic, ModelDiscoveryDiagnosticCode,
    ModelDiscoveryDirectoryScan, ModelDiscoveryReport, ModelFamily, ModelFamilyClassificationError,
    ModelLicense, ReasoningEffort, TranscriptionModelCapabilities, requestable_model_id,
};
pub use model_discovery::{ModelFamilyDescription, ModelKind};
pub use model_discovery::{
    configured_model_id_for, decode_huggingface_hub_cache_directory_name, leaf_model_id,
    near_model_matches, resolve_model_id,
};
// Discovery with the family list passed in (issue #2473, Step 5).
pub use model_discovery::families::{
    BONSAI_ANE_DEFAULT_PREWARM_MAX_CONTEXT_TIER, BONSAI_ANE_MANIFEST_FILE_NAME,
    BONSAI_ANE_MODEL_FAMILY, CLEF_MODEL_FAMILY, FLUX2_KLEIN_MLX_4BIT_TRANSFORMER_INDEX_FILE_NAME,
    FLUX2_KLEIN_MODEL_FAMILY, Flux2KleinDirectoryVerificationError, KEV_MODEL_FAMILY,
    KOKORO_CONFIGURATION_FILE_NAME, KOKORO_MODEL_FAMILY, KOKORO_VOICES_DIRECTORY_NAME,
    KOKORO_WEIGHTS_FILE_NAME, LAYA_MODEL_FAMILY, MINIMUM_SERVABLE_CONTEXT_WINDOW_TOKENS,
    MODERNBERT_MODEL_FAMILY, PHONON_CONFIGURATION_FILE_NAME, PHONON_DEFAULT_VOICE_FILE_NAME,
    PHONON_DEFAULT_VOICE_NAME, PHONON_MODEL_FAMILY, PHONON_TOKENIZER_FILE_NAME,
    PHONON_VOICES_DIRECTORY_NAME, PHONON_WEIGHTS_FILE_NAME, PRISM_HADAMARD_QWEN35_MODEL_FAMILY,
    QWEN_IMAGE_21_MODEL_FAMILY, QWEN3_5_MODEL_FAMILY, QwenImage21DirectoryVerificationError,
    WHISPER_CONFIGURATION_FILE_NAME, WHISPER_GENERATION_CONFIG_FILE_NAME, WHISPER_MODEL_FAMILY,
    WHISPER_TOKENIZER_FILE_NAME, WHISPER_WEIGHTS_FILE_NAME, classify_mflux_transformer_index_bytes,
    classify_model_directory, classify_pipeline_index_bytes, context_window_tokens,
    discover_classified_model_artifacts, discover_effective_models, discover_models,
    discover_models_excluding_ambiguous_identities, is_discoverable_model_folder,
    is_kokoro_configuration, is_phonon_configuration, is_whisper_model_type,
    kokoro_speech_capabilities, model_family_named, model_family_of_model_type, model_kind_of,
    phonon_speech_capabilities, required_shard_file_names, verify_flux2_klein_model_directory,
    verify_qwen_image_21_model_directory, whisper_transcription_capabilities,
};
pub use resolved_model_config::{
    DEFAULT_MAXIMUM_OUTPUT_TOKENS, ResolvedModelConfig, default_maximum_output_tokens_for_context,
};

use config_document::UserConfigFile;

// Discovery is a crate of its own (issue #2473, Step 5); the alias keeps
// `crate::model_discovery` paths in this crate resolving.
use ::model_discovery;

pub const DEFAULT_ASTRO_SSD_PROMPT_CACHE_MAXIMUM_SIZE_GB: u64 = 50;
/// One minute covers the pause between turns of a conversation, so a person
/// chatting keeps a warm model, while a forgotten model stops holding memory.
pub const DEFAULT_IDLE_MODEL_UNLOAD_SECONDS: u64 = 60;
/// One week, the schema's maximum: a longer span would never fire in practice,
/// so a larger value is almost certainly a typo for something smaller.
pub const MAXIMUM_IDLE_MODEL_UNLOAD_SECONDS: u64 = 604_800;
/// User-facing gigabyte settings use the convention Apple uses to market the
/// machine: 1 GB = 1,073,741,824 bytes (2³⁰).
const BYTES_PER_CONFIGURED_GIGABYTE: u64 = 1_073_741_824;
/// The default astro SSD prompt cache capacity in bytes, derived from the same
/// marketed-gigabyte conversion the configuration resolution uses.
pub const DEFAULT_ASTRO_SSD_PROMPT_CACHE_MAXIMUM_SIZE_BYTES: u64 =
    DEFAULT_ASTRO_SSD_PROMPT_CACHE_MAXIMUM_SIZE_GB * BYTES_PER_CONFIGURED_GIGABYTE;
const DEFAULT_RETAINED_LOG_FILES: usize = 7;

/// User-level Astronomical runtime configuration loaded inside one isolated instance.
#[derive(Clone, Debug)]
pub struct AstronomicalConfig {
    instance_paths: AstronomicalInstancePaths,
    user_config_file: UserConfigFile,
    configuration_generation: String,
}

impl AstronomicalConfig {
    /// Resolves one already-captured strict v1 document without rereading a mutable file.
    pub fn load_v1_bytes(
        instance_paths: AstronomicalInstancePaths,
        config_file_bytes: &[u8],
    ) -> Result<Self, AstronomicalConfigError> {
        let config_file_path = instance_paths.config_file_path();
        let config_json = duplicate_key_json::parse_json_rejecting_duplicates(
            &config_file_path,
            config_file_bytes,
        )?;
        let user_config_file = config_file::parse_and_validate_v1(&config_file_path, config_json)?;
        let configuration_generation = configuration_generation::configuration_generation(
            &config_file_path,
            &user_config_file,
        )?;
        Ok(Self {
            instance_paths,
            user_config_file,
            configuration_generation,
        })
    }

    /// Loads the Development configuration used by direct repository workflows.
    pub fn load_from_development_location() -> Result<Self, AstronomicalConfigError> {
        Self::load_from_instance_paths(AstronomicalInstancePaths::default_location_instance_paths(
            AstronomicalRuntimeInstance::Development,
        )?)
    }

    /// Loads Development-shaped configuration beneath a supplied test home.
    pub fn load_from_development_home_directory(
        home_directory: impl Into<PathBuf>,
    ) -> Result<Self, AstronomicalConfigError> {
        Self::load_from_instance_paths(AstronomicalInstancePaths::for_home_directory(
            home_directory,
            AstronomicalRuntimeInstance::Development,
        ))
    }

    /// Loads strict configuration from an explicit, already-resolved instance boundary.
    pub fn load_from_instance_paths(
        instance_paths: AstronomicalInstancePaths,
    ) -> Result<Self, AstronomicalConfigError> {
        let user_config_file =
            config_file::read_user_config_file(instance_paths.config_file_path())?;
        let configuration_generation = configuration_generation::configuration_generation(
            &instance_paths.config_file_path(),
            &user_config_file,
        )?;
        Ok(Self {
            instance_paths,
            user_config_file,
            configuration_generation,
        })
    }

    /// Loads a Stable-shaped config beneath a supplied home for acceptance callers.
    pub fn load_from_home_directory(
        home_directory: impl Into<PathBuf>,
    ) -> Result<Self, AstronomicalConfigError> {
        Self::load_from_instance_paths(AstronomicalInstancePaths::for_home_directory(
            home_directory,
            AstronomicalRuntimeInstance::Stable,
        ))
    }

    #[must_use]
    pub const fn instance_paths(&self) -> &AstronomicalInstancePaths {
        &self.instance_paths
    }

    /// SHA-256 identity of the validated semantic v1 document.
    ///
    /// Canonical typed serialization deliberately makes whitespace and JSON
    /// member ordering irrelevant. The lowercase hexadecimal digest is bounded
    /// and cannot disclose configured local paths.
    #[must_use]
    pub fn generation(&self) -> &str {
        &self.configuration_generation
    }

    /// Returns absolute directories to recursively scan for supported models.
    #[must_use]
    pub fn model_directories(&self) -> &[PathBuf] {
        &self.user_config_file.runtime.model_directories
    }

    /// Returns the optional override for the Library model download destination.
    ///
    /// When present, new Library downloads publish here instead of this
    /// instance's own models directory, which lets a development instance
    /// share a model root with other installations on the same machine.
    #[must_use]
    pub fn model_download_directory(&self) -> Option<&PathBuf> {
        self.user_config_file
            .runtime
            .model_download_directory
            .as_ref()
    }

    /// Returns where compiled Neural Engine programs live: the configured folder, or
    /// the instance's default.
    #[must_use]
    pub fn neural_engine_program_directory(&self) -> PathBuf {
        match &self
            .user_config_file
            .runtime
            .neural_engine_program_directory
        {
            Some(configured_directory) => configured_directory.clone(),
            None => self
                .instance_paths
                .default_neural_engine_program_directory(),
        }
    }

    /// Finds one exact model ID beneath the configured recursive model roots.
    ///
    /// The discovery rules are shared with daemon model registration, so the
    /// returned path is an executable discovered model directory rather than an
    /// arbitrary directory whose name happens to match.
    pub fn find_configured_model_directory_by_id(
        &self,
        model_id: &str,
    ) -> Result<Option<PathBuf>, DiscoveredModelError> {
        let configured_model_directory_scans = discover_models(self.model_directories())?;
        Ok(configured_model_directory_scans
            .into_iter()
            .flat_map(|configured_model_directory_scan| {
                configured_model_directory_scan.discovered_models
            })
            .find(|discovered_model| discovered_model.model_id == model_id)
            .map(|discovered_model| discovered_model.model_directory))
    }

    /// Returns every resolved model-serving work partition from the nested chunking policy.
    pub fn chunking(&self) -> Result<ChunkingConfig, AstronomicalConfigError> {
        let default_chunking = Default::default();
        let configured_chunking = self
            .user_config_file
            .chunking
            .as_ref()
            .unwrap_or(&default_chunking);
        ChunkingConfig::resolve(configured_chunking)
    }

    /// Resolves and validates the loopback-only HTTP bind address.
    pub fn daemon_bind_address(&self) -> Result<SocketAddr, AstronomicalConfigError> {
        let raw_bind_address = self.instance_paths.default_bind_address().to_string();
        parse_loopback_bind_address(&raw_bind_address)
    }

    /// Resolves the always-enabled `astro_ssd_prompt_cache` policy.
    pub fn astro_ssd_prompt_cache(
        &self,
    ) -> Result<AstroSsdPromptCacheConfig, AstronomicalConfigError> {
        let global_astro_ssd_prompt_cache_root_directory =
            self.default_global_astro_ssd_prompt_cache_root_directory()?;
        let global_astro_ssd_prompt_cache_maximum_size_bytes =
            astro_ssd_prompt_cache_size_gb_to_bytes(
                self.user_config_file
                    .astro_ssd_prompt_cache
                    .as_ref()
                    .and_then(|astro_ssd_prompt_cache| astro_ssd_prompt_cache.maximum_size_gb)
                    .unwrap_or(DEFAULT_ASTRO_SSD_PROMPT_CACHE_MAXIMUM_SIZE_GB),
            )?;
        Ok(AstroSsdPromptCacheConfig::new(
            global_astro_ssd_prompt_cache_root_directory,
            global_astro_ssd_prompt_cache_maximum_size_bytes,
        ))
    }

    /// Returns whether the `astro_ssd_prompt_cache` is enabled.
    #[must_use]
    pub fn astro_ssd_prompt_cache_enabled(&self) -> bool {
        self.user_config_file
            .astro_ssd_prompt_cache
            .as_ref()
            .and_then(|astro_ssd_prompt_cache| astro_ssd_prompt_cache.enabled)
            .unwrap_or(true)
    }

    /// Returns the authored `astro_ssd_prompt_cache` preference without replacing absence with policy.
    #[must_use]
    pub fn configured_astro_ssd_prompt_cache_enabled(&self) -> Option<bool> {
        self.user_config_file
            .astro_ssd_prompt_cache
            .as_ref()
            .and_then(|astro_ssd_prompt_cache| astro_ssd_prompt_cache.enabled)
    }

    /// Returns the authored decimal-SI `astro_ssd_prompt_cache` capacity without applying its default.
    pub fn configured_astro_ssd_prompt_cache_maximum_size_bytes(
        &self,
    ) -> Result<Option<u64>, AstronomicalConfigError> {
        self.user_config_file
            .astro_ssd_prompt_cache
            .as_ref()
            .and_then(|astro_ssd_prompt_cache| astro_ssd_prompt_cache.maximum_size_gb)
            .map(astro_ssd_prompt_cache_size_gb_to_bytes)
            .transpose()
    }

    /// Resolves bounded hourly file logging for the daemon or worker.
    pub fn logging(&self) -> Result<LoggingConfig, AstronomicalConfigError> {
        let configured_diagnostics = self.user_config_file.diagnostics.as_ref();
        Ok(LoggingConfig::new(
            self.instance_paths.logging_directory(),
            configured_diagnostics
                .and_then(|diagnostics| diagnostics.log_level)
                .unwrap_or(LogLevel::Warn),
            configured_diagnostics
                .and_then(|diagnostics| diagnostics.retained_log_files)
                .unwrap_or(DEFAULT_RETAINED_LOG_FILES),
        ))
    }

    fn default_global_astro_ssd_prompt_cache_root_directory(
        &self,
    ) -> Result<PathBuf, AstronomicalConfigError> {
        Ok(self.instance_paths.astro_ssd_prompt_cache_directory())
    }

    /// Returns whether detailed critical-path performance attribution is enabled.
    ///
    /// Attribution defaults to disabled so normal inference avoids timing and
    /// serialization work unless the user explicitly requests diagnostics.
    #[must_use]
    pub fn performance_attribution_enabled(&self) -> bool {
        self.user_config_file
            .diagnostics
            .as_ref()
            .and_then(|diagnostics| diagnostics.performance_attribution_enabled)
            .unwrap_or(false)
    }

    /// Returns whether completion attribution is enabled.
    ///
    /// Completion attribution captures the emitted tool calls and arguments of
    /// each chat completion to a bounded log so tool-call argument pollution
    /// and foreign-dialect regressions are diagnosable. It defaults to disabled
    /// so normal inference never pays the attribution cost unless the operator
    /// explicitly requests it.
    #[must_use]
    pub fn completion_attribution_enabled(&self) -> bool {
        self.user_config_file
            .diagnostics
            .as_ref()
            .and_then(|diagnostics| diagnostics.completion_attribution_enabled)
            .unwrap_or(false)
    }

    /// Returns whether the menu bar item writes progress and speed beside its icon.
    ///
    /// It defaults to off: the popover carries the same numbers, and text that
    /// changes several times a second in the menu bar distracts from whatever
    /// else is on screen.
    #[must_use]
    pub fn menu_bar_shows_progress_and_speed(&self) -> bool {
        self.user_config_file
            .menu_bar
            .as_ref()
            .and_then(|menu_bar| menu_bar.show_progress_and_speed)
            .unwrap_or(false)
    }

    /// Returns whether the menu bar popover shows its technical rows: the
    /// memory breakdown, GPU use, session totals and build details.
    ///
    /// It defaults to off: those rows answer questions a developer asks, and
    /// the popover reads more simply without them for everyone else.
    #[must_use]
    pub fn menu_bar_shows_technical_details(&self) -> bool {
        self.user_config_file
            .menu_bar
            .as_ref()
            .and_then(|menu_bar| menu_bar.show_technical_details)
            .unwrap_or(false)
    }

    /// Returns whether the engine tells every model it serves that the
    /// Astronomical skill exists and where to read it.
    ///
    /// It defaults to on: the skill only helps a person if their agent learns
    /// of it without any setup, and Observatory shows and switches it.
    #[must_use]
    pub fn skill_declared_to_models(&self) -> bool {
        self.user_config_file
            .skill
            .as_ref()
            .and_then(|skill| skill.declare_to_models)
            .unwrap_or(true)
    }

    /// Returns whether the app looks on the project's site for a newer skill
    /// about once a day. It defaults to on, so the skill improves between
    /// app releases; the check sends nothing about the person.
    #[must_use]
    pub fn skill_updates_from_web(&self) -> bool {
        self.user_config_file
            .skill
            .as_ref()
            .and_then(|skill| skill.update_from_web)
            .unwrap_or(true)
    }

    /// Resolves inherited policy for one canonical discovered model identity, matching `models`
    /// entries by its leaf ID only. Prefer [`Self::resolved_discovered_model_config`] when the
    /// model's full Hugging Face ID is known.
    pub fn resolved_model_config(
        &self,
        model_id: &str,
        artifact_maximum_context_tokens: u32,
    ) -> Result<ResolvedModelConfig, AstronomicalConfigError> {
        self.resolved_discovered_model_config(model_id, None, artifact_maximum_context_tokens)
    }

    /// Resolves inherited policy for one discovered model, matching `models` entries by its
    /// leaf ID or its recorded full Hugging Face ID (see [`configured_model_id_for`]).
    pub fn resolved_discovered_model_config(
        &self,
        model_id: &str,
        provider_model_id: Option<&str>,
        artifact_maximum_context_tokens: u32,
    ) -> Result<ResolvedModelConfig, AstronomicalConfigError> {
        let global_chunking = self.user_config_file.chunking.clone().unwrap_or_default();
        ResolvedModelConfig::resolve(
            model_id,
            artifact_maximum_context_tokens,
            &global_chunking,
            self.configured_model_entry(model_id, provider_model_id),
        )
    }

    fn configured_model_entry(
        &self,
        model_id: &str,
        provider_model_id: Option<&str>,
    ) -> Option<&config_document::ModelConfigFile> {
        let configured_model_id = self.configured_model_id_for(model_id, provider_model_id)?;
        self.user_config_file.models.get(configured_model_id)
    }

    /// The `models` key that configures one discovered model (see [`configured_model_id_for`]).
    #[must_use]
    pub fn configured_model_id_for(
        &self,
        discovered_model_id: &str,
        provider_model_id: Option<&str>,
    ) -> Option<&str> {
        configured_model_id_for(
            discovered_model_id,
            provider_model_id,
            self.configured_model_ids(),
        )
    }

    /// Returns configured canonical model identities for catalog-level validation.
    #[must_use]
    pub fn configured_model_ids(&self) -> Vec<&str> {
        self.user_config_file
            .models
            .keys()
            .map(String::as_str)
            .collect()
    }

    /// Resolves the optional user MLX memory ceiling in exact bytes.
    ///
    /// `None` means that startup or live runtime control should use the machine maximum.
    pub fn maximum_mlx_memory_bytes(&self) -> Result<Option<u64>, AstronomicalConfigError> {
        self.user_config_file
            .runtime
            .maximum_mlx_memory_gb
            .map(maximum_mlx_memory_gb_to_bytes)
            .transpose()
    }

    /// Returns the persisted default model id used by one-shot CLI verbs.
    ///
    /// `None` means the caller should fall back to its built-in default.
    #[must_use]
    pub fn default_model(&self) -> Option<&str> {
        self.user_config_file.runtime.default_model.as_deref()
    }

    /// Whether workers keep re-requesting Metal residency for wired memory.
    ///
    /// Off unless authored, because the renewal can keep memory wired through
    /// long idle periods that macOS would otherwise reclaim.
    #[must_use]
    pub fn metal_residency_refresh_enabled(&self) -> bool {
        self.user_config_file
            .runtime
            .metal_residency_refresh_enabled
            .unwrap_or(false)
    }

    /// Seconds a loaded model may sit unused before the daemon frees its memory.
    ///
    /// Zero keeps a model loaded until another model is requested. The default
    /// frees memory a minute after the last request, because a resident model
    /// otherwise holds gigabytes of unified memory the rest of the Mac needs.
    #[must_use]
    pub fn idle_model_unload_seconds(&self) -> u64 {
        self.user_config_file
            .runtime
            .idle_model_unload_seconds
            .unwrap_or(DEFAULT_IDLE_MODEL_UNLOAD_SECONDS)
    }

    /// Optional explicit upper bound (`1..=8`) on concurrent serving slots;
    /// `None` lets `MemoryLedger` admit slots automatically (#3093).
    #[must_use]
    pub fn parallel_slots(&self) -> Option<u8> {
        self.user_config_file.runtime.parallel_slots
    }
}

/// Minimum explicit value accepted by `runtime.parallel_slots`.
pub const MINIMUM_PARALLEL_SLOTS: u8 = 1;
/// Maximum explicit value accepted by `runtime.parallel_slots`.
pub const MAXIMUM_PARALLEL_SLOTS: u8 = 8;

fn parse_loopback_bind_address(
    raw_bind_address: &str,
) -> Result<SocketAddr, AstronomicalConfigError> {
    let daemon_bind_address = raw_bind_address.parse::<SocketAddr>().map_err(|source| {
        AstronomicalConfigError::ParseBindAddress {
            raw_bind_address: raw_bind_address.to_owned(),
            source,
        }
    })?;
    if !daemon_bind_address.ip().is_loopback() {
        return Err(AstronomicalConfigError::NonLoopbackBindAddress {
            daemon_bind_address,
        });
    }
    Ok(daemon_bind_address)
}

fn astro_ssd_prompt_cache_size_gb_to_bytes(
    astro_ssd_prompt_cache_max_size_gb: u64,
) -> Result<u64, AstronomicalConfigError> {
    if astro_ssd_prompt_cache_max_size_gb == 0 {
        return Err(
            AstronomicalConfigError::InvalidAstroSsdPromptCacheMaxSizeGb {
                description: "astro-ssd-prompt-cache max size must be positive",
            },
        );
    }
    astro_ssd_prompt_cache_max_size_gb
        .checked_mul(BYTES_PER_CONFIGURED_GIGABYTE)
        .ok_or(
            AstronomicalConfigError::InvalidAstroSsdPromptCacheMaxSizeGb {
                description: "astro-ssd-prompt-cache max size exceeds the byte range",
            },
        )
}
