//! The chat construction contract the worker builds by kind.
//!
//! Qwen startup stays in `qwen35` and returns that crate's own bundle. The
//! contract lives here, above every family, so a second chat family can
//! implement it without depending on `qwen35`.

use std::path::PathBuf;

use ipc_protocol::WorkerAutoregressiveModelConfiguration;

use crate::{
    ChatFamilySettings, EnginePlacement, ModelFamilyInferenceEngine, Qwen3_5ChatStartup,
    Qwen3_5GenerationProcessor, Qwen3_5ModelStartupError, initialize_qwen3_5_model,
};

/// A chat family's unloaded runtime: its processor, its engine, and the
/// startup placement, which says whether the MLX memory limit holds the
/// whole model.
pub struct ChatRuntimeParts {
    pub generation_processor: Qwen3_5GenerationProcessor,
    pub inference_engine: ModelFamilyInferenceEngine,
    pub engine_placement: EnginePlacement,
}

/// What a chat family supplies so the worker can build it by kind.
pub trait ChatFamilyConstruction {
    /// The reason the worker reports when the blocking startup task itself
    /// fails.
    const INITIALIZATION_TASK_FAILURE: &'static str;

    /// Builds the family's runtime. It reads the model folder and starts the
    /// engine's owner thread, so the worker runs it on a blocking task. The
    /// failure reason names no local path; the worker bounds its length.
    fn build_chat_runtime(
        chat_family_settings: ChatFamilySettings,
        model_directory_path: PathBuf,
        model_configuration: WorkerAutoregressiveModelConfiguration,
    ) -> Result<ChatRuntimeParts, String>;
}

/// The Qwen 3.5 chat family. Prism Hadamard packs use this same startup.
pub struct Qwen3_5ChatFamily;

impl ChatFamilyConstruction for Qwen3_5ChatFamily {
    const INITIALIZATION_TASK_FAILURE: &'static str = "Qwen3.5 initialization task failed";

    fn build_chat_runtime(
        chat_family_settings: ChatFamilySettings,
        model_directory_path: PathBuf,
        model_configuration: WorkerAutoregressiveModelConfiguration,
    ) -> Result<ChatRuntimeParts, String> {
        initialize_qwen3_5_model(
            model_directory_path,
            chat_family_settings,
            model_configuration,
        )
        .map(chat_runtime_parts)
        .map_err(public_failure_reason)
    }
}

fn chat_runtime_parts(startup: Qwen3_5ChatStartup) -> ChatRuntimeParts {
    ChatRuntimeParts {
        generation_processor: startup.generation_processor,
        inference_engine: startup.inference_engine,
        engine_placement: startup.engine_placement,
    }
}

/// The reason the worker reports. It names no local path.
fn public_failure_reason(startup_error: Qwen3_5ModelStartupError) -> String {
    startup_error.public_model_load_failure_reason()
}
