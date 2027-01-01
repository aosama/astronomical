//! How the engine builds itself on the MLX owner thread. The
//! shared constructors live in
//! `text_generation::generation_loop::engine_construction`.

use ipc_protocol::WorkerDecodeAstroExpertCachePolicy;

use crate::chat_family_construction::ModelChunkArchitecture;
use crate::qwen3_5_core::shared_execution::execution_core::Qwen3_5ExecutionCore;
use text_generation::generation_loop::engine_construction::TextEngineConstruction;

use crate::qwen3_5_text::inference_execution::Qwen3_5InferenceExecution;
use crate::qwen3_5_text::inference_execution::engine_request::Qwen3_5RequestExtension;
use crate::qwen3_5_text::model::Qwen3_5Model;

/// Inputs carried from startup selection into model loading so the final
/// startup placement and prompt chunk can be reconciled from the live memory
/// governor once working buffers are probed (issue #2679).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct StartupPromptChunkPolicy {
    pub(crate) configured_in_memory_chunk_tokens: Option<u32>,
    pub(crate) architecture: ModelChunkArchitecture,
}

/// What only the engine is started with.
#[derive(Debug, Default)]
pub struct TextEngineSettings {
    /// The decode policy of the `astro_expert_cache`; only controlled
    /// benchmarks select anything but the baseline.
    pub decode_astro_expert_cache_policy: WorkerDecodeAstroExpertCachePolicy,
    /// The `astro_neural_engine_program_cache` folder of this model revision.
    pub astro_neural_engine_program_cache_directory: Option<std::path::PathBuf>,
    /// The prompt chunk the model's startup settled on, and why; reported
    /// once the load settles.
    pub prompt_processing_chunk_report: Option<ipc_protocol::PromptProcessingChunkReport>,
    /// Pre-settlement chunk inputs so loading can reconcile placement and
    /// prompt chunk against the live memory governor (issue #2679).
    pub(crate) startup_prompt_chunk_policy: Option<StartupPromptChunkPolicy>,
    /// Optional explicit upper bound (`1..=8`) on concurrent serving slots;
    /// `None` lets `MemoryLedger` govern admission automatically (#3093).
    pub requested_parallel_slots: Option<u8>,
    /// Optional host callback for reclaiming slower-than-GPU ANE program sets.
    #[cfg(target_os = "macos")]
    pub program_set_reclaimer: Option<
        std::sync::Arc<
            dyn crate::qwen3_5_core::model::loading::optional_accelerators::NeuralEngineProgramSetReclaimer,
        >,
    >,
}

impl TextEngineConstruction for Qwen3_5InferenceExecution {
    type EngineSettings = TextEngineSettings;

    fn new_on_owner_thread(
        mut core: Qwen3_5ExecutionCore<Qwen3_5Model, Qwen3_5RequestExtension>,
        engine_settings: TextEngineSettings,
    ) -> Self {
        core.requested_parallel_slots = engine_settings.requested_parallel_slots;
        Self {
            core,
            decode_astro_expert_cache_policy: engine_settings.decode_astro_expert_cache_policy,
            neural_engine_prefill: crate::qwen3_5_core::neural_engine::neural_engine_prefill_lifecycle::NeuralEnginePrefillLifecycle::new(
                engine_settings.astro_neural_engine_program_cache_directory,
            ),
            prompt_span_to_fail_once_for_tests: None,
            prompt_processing_chunk_report: engine_settings.prompt_processing_chunk_report,
            startup_prompt_chunk_policy: engine_settings.startup_prompt_chunk_policy,
            settled_engine_placement: None,
            #[cfg(target_os = "macos")]
            program_set_reclaimer: engine_settings.program_set_reclaimer,
        }
    }
}
