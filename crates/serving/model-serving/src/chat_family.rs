//! The chat construction contract the worker builds by kind.
//!
//! Qwen startup stays in `qwen35` and returns that crate's own bundle. The
//! contract lives here, above every family, so a second chat family can
//! implement it without depending on `qwen35`.

use std::path::PathBuf;

use ipc_protocol::WorkerAutoregressiveModelConfiguration;

#[cfg(any(
    feature = "family-inkling2",
    feature = "family-bonsai-ane",
    feature = "family-prism-ternary",
    feature = "family-qwen35-dense"
))]
use crate::boxed_chat_engine;
use crate::chat_generation_processor::ChatGenerationProcessor;
use crate::{ChatFamilySettings, EnginePlacement, ModelFamilyInferenceEngine};
#[cfg(feature = "family-qwen35")]
use crate::{Qwen3_5ChatStartup, Qwen3_5ModelStartupError, initialize_qwen3_5_model};

/// A chat family's unloaded runtime: its processor, its engine, and the
/// startup placement, which says whether the MLX memory limit holds the
/// whole model.
pub struct ChatRuntimeParts {
    pub generation_processor: ChatGenerationProcessor,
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

/// The Qwen 3.5 chat family.
#[cfg(feature = "family-qwen35")]
pub struct Qwen3_5ChatFamily;

#[cfg(feature = "family-qwen35")]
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

#[cfg(feature = "family-qwen35")]
fn chat_runtime_parts(startup: Qwen3_5ChatStartup) -> ChatRuntimeParts {
    ChatRuntimeParts {
        generation_processor: ChatGenerationProcessor::Qwen3_5(Box::new(
            startup.generation_processor,
        )),
        inference_engine: startup.inference_engine,
        engine_placement: startup.engine_placement,
    }
}

/// The reason the worker reports. It names no local path.
#[cfg(feature = "family-qwen35")]
fn public_failure_reason(startup_error: Qwen3_5ModelStartupError) -> String {
    startup_error.public_model_load_failure_reason()
}

/// The Inkling 2 chat family: a looped sparse model served by its own
/// engine through the same generation loop. Every weight is kept in
/// memory, so the family loads only under a limit that holds the model.
#[cfg(feature = "family-inkling2")]
pub struct Inkling2ChatFamily;

#[cfg(feature = "family-inkling2")]
impl ChatFamilyConstruction for Inkling2ChatFamily {
    const INITIALIZATION_TASK_FAILURE: &'static str = "Inkling 2 initialization task failed";

    fn build_chat_runtime(
        chat_family_settings: ChatFamilySettings,
        model_directory_path: PathBuf,
        model_configuration: WorkerAutoregressiveModelConfiguration,
    ) -> Result<ChatRuntimeParts, String> {
        // Every field is named, with no `..`, so a setting added to
        // `ChatFamilySettings` fails to compile here until this family
        // decides what it does with it.
        let ChatFamilySettings {
            effective_mlx_memory_ceiling_bytes,
            mlx_buffer_cache_limit_bytes,
            astro_ssd_prompt_cache_config,
            astro_ssd_prompt_cache_enabled,
            // No Neural Engine programs exist for this architecture.
            neural_engine_program_directory: _,
            performance_attribution_enabled,
            // Every expert is kept in memory, so there is no decode policy
            // for the `astro_expert_cache` to follow.
            decode_astro_expert_cache_policy: _,
            // The engine writes no attribution log yet (issue #2775).
            performance_attribution_log_path: _,
            // Inkling2 serves serially in one slot.
            requested_parallel_slots: _,
        } = chat_family_settings;
        ::inkling2::start_inkling2_chat(::inkling2::Inkling2ChatStart {
            model_directory: model_directory_path,
            model_id: model_configuration.model_id,
            active_memory_limit_bytes: effective_mlx_memory_ceiling_bytes,
            mlx_buffer_cache_limit_bytes,
            maximum_context_tokens: model_configuration.maximum_context_tokens,
            maximum_output_tokens: model_configuration.maximum_output_tokens,
            chunking: model_configuration.chunking,
            performance_attribution_enabled,
            astro_ssd_prompt_cache: astro_ssd_prompt_cache_enabled
                .then_some(astro_ssd_prompt_cache_config),
        })
        .map(inkling2_runtime_parts)
        .map_err(inkling2_failure_reason)
    }
}

#[cfg(feature = "family-inkling2")]
fn inkling2_runtime_parts(startup: ::inkling2::Inkling2ChatStartup) -> ChatRuntimeParts {
    ChatRuntimeParts {
        generation_processor: ChatGenerationProcessor::Inkling2(Box::new(
            startup.generation_processor,
        )),
        inference_engine: boxed_chat_engine(startup.inference_engine),
        // The family serves only with the whole model in memory; a limit
        // too small for that fails the load with the size it needs.
        engine_placement: EnginePlacement::CompleteResidencyFits,
    }
}

/// The reason the worker reports. The startup error names no local path.
#[cfg(feature = "family-inkling2")]
fn inkling2_failure_reason(startup_error: ::inkling2::Inkling2StartupError) -> String {
    startup_error.to_string()
}

/// Pure Apple Neural Engine Ternary-Bonsai chat family: runs completely on
/// pre-compiled Core ML multifunction `MLState` programs without using MLX or GPU.
#[cfg(feature = "family-bonsai-ane")]
pub struct BonsaiAneChatFamily;

#[cfg(feature = "family-bonsai-ane")]
impl ChatFamilyConstruction for BonsaiAneChatFamily {
    const INITIALIZATION_TASK_FAILURE: &'static str = "Bonsai ANE initialization task failed";

    fn build_chat_runtime(
        chat_family_settings: ChatFamilySettings,
        model_directory_path: PathBuf,
        model_configuration: WorkerAutoregressiveModelConfiguration,
    ) -> Result<ChatRuntimeParts, String> {
        let ChatFamilySettings {
            // Pure ANE bundles do not allocate MLX buffers or GPU experts; the
            // memory ceiling still bounds host astro_ssd_prompt_cache contract sizing.
            effective_mlx_memory_ceiling_bytes,
            mlx_buffer_cache_limit_bytes: _,
            astro_ssd_prompt_cache_config,
            astro_ssd_prompt_cache_enabled,
            neural_engine_program_directory: _,
            performance_attribution_enabled: _,
            decode_astro_expert_cache_policy: _,
            performance_attribution_log_path: _,
            // Pure ANE bundles serve one multifunction MLState slot at a time.
            requested_parallel_slots: _,
        } = chat_family_settings;
        ::bonsai_ane::start_bonsai_ane_chat(::bonsai_ane::BonsaiAneChatStart {
            model_directory: model_directory_path,
            model_id: model_configuration.model_id,
            active_memory_limit_bytes: effective_mlx_memory_ceiling_bytes,
            maximum_context_tokens: model_configuration.maximum_context_tokens,
            maximum_output_tokens: model_configuration.maximum_output_tokens,
            chunking: model_configuration.chunking,
            astro_ssd_prompt_cache: astro_ssd_prompt_cache_enabled
                .then_some(astro_ssd_prompt_cache_config),
        })
        .map(bonsai_ane_runtime_parts)
        .map_err(bonsai_ane_failure_reason)
    }
}

#[cfg(feature = "family-bonsai-ane")]
fn bonsai_ane_runtime_parts(startup: ::bonsai_ane::BonsaiAneChatStartup) -> ChatRuntimeParts {
    ChatRuntimeParts {
        generation_processor: ChatGenerationProcessor::BonsaiAne(Box::new(
            startup.generation_processor,
        )),
        inference_engine: boxed_chat_engine(startup.inference_engine),
        engine_placement: EnginePlacement::CompleteResidencyFits,
    }
}

#[cfg(feature = "family-bonsai-ane")]
fn bonsai_ane_failure_reason(startup_error: ::bonsai_ane::BonsaiAneStartupError) -> String {
    startup_error.to_string()
}

/// The isolated PrismML Hadamard-rotated 2-bit group-128 folded ternary chat
/// family (`prism_hadamard_qwen35`).
#[cfg(feature = "family-prism-ternary")]
pub struct PrismTernaryChatFamily;

#[cfg(feature = "family-prism-ternary")]
impl ChatFamilyConstruction for PrismTernaryChatFamily {
    const INITIALIZATION_TASK_FAILURE: &'static str = "Prism ternary initialization task failed";

    fn build_chat_runtime(
        chat_family_settings: ChatFamilySettings,
        model_directory_path: PathBuf,
        model_configuration: WorkerAutoregressiveModelConfiguration,
    ) -> Result<ChatRuntimeParts, String> {
        let ChatFamilySettings {
            effective_mlx_memory_ceiling_bytes,
            mlx_buffer_cache_limit_bytes,
            astro_ssd_prompt_cache_config,
            astro_ssd_prompt_cache_enabled,
            neural_engine_program_directory: _,
            performance_attribution_enabled,
            decode_astro_expert_cache_policy: _,
            performance_attribution_log_path: _,
            requested_parallel_slots: _,
        } = chat_family_settings;
        ::prism_ternary::start_prism_ternary_chat(::prism_ternary::PrismTernaryChatStart {
            model_directory: model_directory_path,
            model_id: model_configuration.model_id,
            active_memory_limit_bytes: effective_mlx_memory_ceiling_bytes,
            mlx_buffer_cache_limit_bytes,
            maximum_context_tokens: model_configuration.maximum_context_tokens,
            maximum_output_tokens: model_configuration.maximum_output_tokens,
            chunking: model_configuration.chunking,
            performance_attribution_enabled,
            astro_ssd_prompt_cache: astro_ssd_prompt_cache_enabled
                .then_some(astro_ssd_prompt_cache_config),
        })
        .map(prism_ternary_runtime_parts)
        .map_err(prism_ternary_failure_reason)
    }
}

#[cfg(feature = "family-prism-ternary")]
fn prism_ternary_runtime_parts(
    startup: ::prism_ternary::PrismTernaryChatStartup,
) -> ChatRuntimeParts {
    ChatRuntimeParts {
        generation_processor: ChatGenerationProcessor::PrismTernary(Box::new(
            startup.generation_processor,
        )),
        inference_engine: boxed_chat_engine(startup.inference_engine),
        engine_placement: EnginePlacement::CompleteResidencyFits,
    }
}

#[cfg(feature = "family-prism-ternary")]
fn prism_ternary_failure_reason(
    startup_error: ::prism_ternary::PrismTernaryStartupError,
) -> String {
    startup_error.to_string()
}

/// The isolated native dense Qwen 3.5 chat family (`qwen3_5`).
#[cfg(feature = "family-qwen35-dense")]
pub struct Qwen35DenseChatFamily;

#[cfg(feature = "family-qwen35-dense")]
impl ChatFamilyConstruction for Qwen35DenseChatFamily {
    const INITIALIZATION_TASK_FAILURE: &'static str = "Qwen3.5 dense initialization task failed";

    fn build_chat_runtime(
        chat_family_settings: ChatFamilySettings,
        model_directory_path: PathBuf,
        model_configuration: WorkerAutoregressiveModelConfiguration,
    ) -> Result<ChatRuntimeParts, String> {
        let ChatFamilySettings {
            effective_mlx_memory_ceiling_bytes,
            mlx_buffer_cache_limit_bytes,
            astro_ssd_prompt_cache_config,
            astro_ssd_prompt_cache_enabled,
            neural_engine_program_directory: _,
            performance_attribution_enabled,
            decode_astro_expert_cache_policy: _,
            performance_attribution_log_path: _,
            requested_parallel_slots: _,
        } = chat_family_settings;
        ::qwen35_dense::start_qwen35_dense_chat(::qwen35_dense::Qwen35DenseChatStart {
            model_directory: model_directory_path,
            model_id: model_configuration.model_id,
            active_memory_limit_bytes: effective_mlx_memory_ceiling_bytes,
            mlx_buffer_cache_limit_bytes,
            maximum_context_tokens: model_configuration.maximum_context_tokens,
            maximum_output_tokens: model_configuration.maximum_output_tokens,
            chunking: model_configuration.chunking,
            performance_attribution_enabled,
            astro_ssd_prompt_cache: astro_ssd_prompt_cache_enabled
                .then_some(astro_ssd_prompt_cache_config),
        })
        .map(qwen35_dense_runtime_parts)
        .map_err(qwen35_dense_failure_reason)
    }
}

#[cfg(feature = "family-qwen35-dense")]
fn qwen35_dense_runtime_parts(startup: ::qwen35_dense::Qwen35DenseChatStartup) -> ChatRuntimeParts {
    ChatRuntimeParts {
        generation_processor: ChatGenerationProcessor::Qwen35Dense(Box::new(
            startup.generation_processor,
        )),
        inference_engine: boxed_chat_engine(startup.inference_engine),
        engine_placement: EnginePlacement::CompleteResidencyFits,
    }
}

#[cfg(feature = "family-qwen35-dense")]
fn qwen35_dense_failure_reason(startup_error: ::qwen35_dense::Qwen35DenseStartupError) -> String {
    startup_error.to_string()
}
