#![deny(unsafe_code)]
//! Worker process supervision, serving executor contracts, runtime model policy,
//! problem reports, and performance attribution logs for `astronomicald`.

pub mod astronomical_skill;
pub mod config;
pub mod performance;
pub mod problem_reports;
pub mod serving;
pub mod system_telemetry;
pub mod worker;

pub const THIN_TALK_CANVAS_ORIGIN: &str = "thintalk-asset://shell";

pub use astronomical_skill::{
    ASTRONOMICAL_SKILL_NAME, EMBEDDED_SKILL_FILES, SkillInstallOutcome, bundled_skill_version,
    downloaded_skill_version, install_astronomical_skill, record_downloaded_skill_version,
    skill_index_path,
};
pub use config::config_reload::{
    ConfigReloadDecision, ConfigReloadDiff, ResolvedRuntimeConfig, ResolvedRuntimeConfigError,
    ResolvedRuntimeConfigResolver,
};
pub use config::resolved_configuration_generation::ResolvedConfigurationGeneration;
pub use config::runtime_model_policy::{RuntimeModelGenerationDefaults, RuntimeModelPolicy};
pub use config::skill_settings::SkillSettings;
pub use performance::attribution::{
    DaemonPerformanceAttributionLog, DaemonPerformanceMeasurement, DaemonPerformanceOperation,
};
pub use performance::completion_attribution_log::{
    CompletedToolCall, CompletionArgumentsRecord, CompletionAttributionLog,
    CompletionAttributionRecord, CompletionToolCallRecord,
};
pub use performance::generation_log::{
    GenerationPerformanceLog, GenerationPerformanceRecord, ImageGenerationPerformanceRecord,
};
pub use serving::chat_generation_executor::{
    ChatGenerationExecutor, ChatGenerationStreamErrorCode, ChatGenerationStreamEvent,
    GenerationStartError, generation_start_rejection_reason,
};
pub use serving::decisions_executor::{DecisionsExecutionError, DecisionsOutput};
pub use serving::embeddings_executor::{EmbeddingsExecutionError, EmbeddingsOutput};
pub use serving::serving_session_snapshot::{CompletedRequestWork, ServingSessionSnapshot};
pub use serving::speech_executor::{SpeechExecutionError, SpeechOutput, SpeechTimeouts};
pub use serving::transcription_executor::{TranscriptionExecutionError, TranscriptionOutput};
pub use serving::worker_request_executor::{
    ImageGenerationExecutionError, ImageGenerationOutput, ImageGenerationTimeouts,
    WorkerRequestExecutor,
};
pub use system_telemetry::{parse_linux_memory_pressure_level, parse_macos_memory_pressure_level};
pub use worker::astro_ssd_prompt_cache_clear::AstroSsdPromptCacheClearOutcome;
pub use worker::control_error::WorkerControlError;
pub use worker::handle::{GenerationQueueDepth, WorkerHandle};
pub use worker::health::{
    ActiveRequestProgress, AstroSsdPromptCacheSummary, ExpertResidencySnapshot,
    PendingAstroSsdPromptCacheClear, PreparationResidencyCounts, WorkerActivity,
    WorkerHealthSnapshot, WorkerHealthStatus,
};
pub use worker::memory::limit::MlxMemoryLimitUpdateOutcome;
pub use worker::model_unload_request::ModelUnloadOutcome;
pub use worker::process::child::{WorkerProcess, WorkerTerminationOutcome};
