//! The chat construction contract the worker builds by kind.
//!
//! Each text family crate returns its own bundle behind this contract. The
//! contract lives here, above every family, so any chat family can implement
//! it without depending on another family crate.

use std::path::PathBuf;

use ipc_protocol::WorkerAutoregressiveModelConfiguration;

#[cfg(any(
    feature = "family-inkling2",
    feature = "family-bonsai-ane",
    feature = "family-prism-ternary",
    feature = "family-qwen35-dense",
    feature = "family-qwen35-moe"
))]
use crate::boxed_chat_engine;
use crate::chat_generation_processor::ChatGenerationProcessor;
use crate::{ChatFamilySettings, EnginePlacement, ModelFamilyInferenceEngine};
#[cfg(feature = "family-qwen4-hybrid")]
use crate::{
    Qwen3_5ChatStartup, Qwen3_5ModelStartupError, Qwen4HybridHostServices,
    initialize_qwen4_hybrid_model_with_host_services,
};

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

/// The isolated 4-lane Qwen4 Hybrid chat family (`qwen4_hybrid`).
#[cfg(feature = "family-qwen4-hybrid")]
pub struct Qwen4HybridChatFamily;

#[cfg(feature = "family-qwen4-hybrid")]
impl ChatFamilyConstruction for Qwen4HybridChatFamily {
    const INITIALIZATION_TASK_FAILURE: &'static str = "Qwen4 Hybrid initialization task failed";

    fn build_chat_runtime(
        chat_family_settings: ChatFamilySettings,
        model_directory_path: PathBuf,
        model_configuration: WorkerAutoregressiveModelConfiguration,
    ) -> Result<ChatRuntimeParts, String> {
        let host_services = Qwen4HybridHostServices {
            program_cache_directory_resolver: Some(resolve_qwen4_program_cache_directory),
            #[cfg(target_os = "macos")]
            program_set_reclaimer: Some(std::sync::Arc::new(ConfigProgramSetReclaimer)),
        };
        initialize_qwen4_hybrid_model_with_host_services(
            model_directory_path,
            chat_family_settings,
            model_configuration,
            host_services,
        )
        .map(chat_runtime_parts)
        .map_err(public_failure_reason)
    }
}

#[cfg(feature = "family-qwen4-hybrid")]
fn resolve_qwen4_program_cache_directory(
    program_directory: &std::path::Path,
    model_directory: &std::path::Path,
    model_id: &str,
    model_revision: &str,
) -> Option<PathBuf> {
    let model_program_directory = config::astro_neural_engine_program_cache_directory_for_model(
        program_directory,
        model_id,
        model_revision,
        &config::model_weights_fingerprint(model_directory)?,
    );
    config::remove_other_weights_of_model(program_directory, model_id, &model_program_directory);
    Some(model_program_directory)
}

#[cfg(all(feature = "family-qwen4-hybrid", target_os = "macos"))]
#[derive(Debug)]
struct ConfigProgramSetReclaimer;

#[cfg(all(feature = "family-qwen4-hybrid", target_os = "macos"))]
impl ::qwen4_hybrid::qwen3_5_core::model::loading::optional_accelerators::NeuralEngineProgramSetReclaimer
    for ConfigProgramSetReclaimer
{
    fn reclaim(
        &self,
        mlp_set_directory: Option<&std::path::Path>,
        output_gate_set_directory: Option<&std::path::Path>,
    ) -> Result<u64, String> {
        config::reclaim_not_worthwhile_program_sets(
            mlp_set_directory,
            output_gate_set_directory,
            &config::MacTrashCommand::new(),
        )
        .map_err(|error| error.to_string())
    }
}

#[cfg(feature = "family-qwen4-hybrid")]
fn chat_runtime_parts(startup: Qwen3_5ChatStartup) -> ChatRuntimeParts {
    ChatRuntimeParts {
        generation_processor: ChatGenerationProcessor::Qwen4Hybrid(Box::new(
            startup.generation_processor,
        )),
        inference_engine: startup.inference_engine,
        engine_placement: startup.engine_placement,
    }
}

/// The reason the worker reports. It names no local path.
#[cfg(feature = "family-qwen4-hybrid")]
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

macro_rules! define_qwen_chat_family {
    (
        $(#[$doc:meta])*
        feature = $feature:literal,
        family = $family_type:ident,
        failure_label = $failure_label:literal,
        krate = $krate:ident,
        start_fn = $start_fn:ident,
        start_args = $start_args:ident,
        variant = $variant:ident
    ) => {
        $(#[$doc])*
        #[cfg(feature = $feature)]
        pub struct $family_type;

        #[cfg(feature = $feature)]
        impl ChatFamilyConstruction for $family_type {
            const INITIALIZATION_TASK_FAILURE: &'static str = $failure_label;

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
                ::$krate::$start_fn(::$krate::$start_args {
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
                .map(|startup| ChatRuntimeParts {
                    generation_processor: ChatGenerationProcessor::$variant(Box::new(
                        startup.generation_processor,
                    )),
                    inference_engine: boxed_chat_engine(startup.inference_engine),
                    engine_placement: EnginePlacement::CompleteResidencyFits,
                })
                .map_err(|startup_error| startup_error.to_string())
            }
        }
    };
}

define_qwen_chat_family!(
    /// The isolated PrismML Hadamard-rotated 2-bit group-128 folded ternary chat
    /// family (`prism_hadamard_qwen35`).
    feature = "family-prism-ternary",
    family = PrismTernaryChatFamily,
    failure_label = "Prism ternary initialization task failed",
    krate = prism_ternary,
    start_fn = start_prism_ternary_chat,
    start_args = PrismTernaryChatStart,
    variant = PrismTernary
);

define_qwen_chat_family!(
    /// The isolated native dense Qwen 3.5 chat family (`qwen3_5`).
    feature = "family-qwen35-dense",
    family = Qwen35DenseChatFamily,
    failure_label = "Qwen3.5 dense initialization task failed",
    krate = qwen35_dense,
    start_fn = start_qwen35_dense_chat,
    start_args = Qwen35DenseChatStart,
    variant = Qwen35Dense
);

define_qwen_chat_family!(
    /// The isolated native 1-lane sparse MoE Qwen 3.5 chat family (`qwen3_5_moe`).
    feature = "family-qwen35-moe",
    family = Qwen35MoeChatFamily,
    failure_label = "Qwen3.5 MoE initialization task failed",
    krate = qwen35_moe,
    start_fn = start_qwen35_moe_chat,
    start_args = Qwen35MoeChatStart,
    variant = Qwen35Moe
);
