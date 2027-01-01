//! Owner-thread [`HybridServingBackend`] and engine aliases for `qwen35-moe`,
//! wiring SSD `astro_expert_cache` streaming, pre-load [`EnginePlacement`],
//! live MLX ceiling governance, DFlash2 speculative drafting, and multimodal
//! vision onto `HybridTextInferenceExecution`.

#[cfg(feature = "direct-mlx")]
use crate::artifact::ValidatedQwen35MoeArtifact;

qwen_format::impl_qwen_text_serving_artifact!(ValidatedQwen35MoeArtifact);

#[derive(Default)]
pub struct Qwen35MoeBackend;

#[cfg(feature = "direct-mlx")]
mod direct_mlx_backend {
    use std::path::Path;

    use engine_core::ExpertResidencyTelemetry;
    use engine_core::inference_engine::InferenceEngineError;
    use ipc_protocol::ExpertMemoryMode;
    use memory_policy::placement::EnginePlacement;
    use model_primitives::PerformanceAttribution;
    use runtime_integration::{MlxMemoryLimits, MlxRuntime};
    use text_generation::FamilyExecutionPolicy;
    use text_generation::engine_errors::{fatal_engine_error, invalid_request_error};
    use text_generation::family_execution_policy::detect_prompt_chunk_gpu;
    use text_generation::serving_shell::HybridServingBackend;

    use super::Qwen35MoeBackend;
    use crate::artifact::{ValidatedQwen35MoeArtifact, expert_layer_plans_for_artifact};
    use crate::forward::Qwen35MoeModel;
    use crate::memory_budget::MoeMemoryBudget;
    use crate::policy::resolve_qwen35_moe_execution_policy;

    impl HybridServingBackend for Qwen35MoeBackend {
        type Artifact = ValidatedQwen35MoeArtifact;
        type Model = Qwen35MoeModel;

        const FAMILY_LABEL: &'static str = "qwen35-moe";
        const VISUAL_BLOCK_CAUSAL_DOMAIN: &'static [u8] =
            b"astronomical-qwen35-moe-visual-block-v1";

        fn execution_policy(_artifact: &Self::Artifact) -> FamilyExecutionPolicy {
            resolve_qwen35_moe_execution_policy(detect_prompt_chunk_gpu())
        }

        fn startup_engine_placement(
            artifact: &Self::Artifact,
            model_directory: &Path,
            active_memory_limit_bytes: usize,
            policy: FamilyExecutionPolicy,
        ) -> Result<EnginePlacement, InferenceEngineError> {
            let plans = expert_layer_plans_for_artifact(artifact, model_directory)
                .map_err(|err| fatal_engine_error(err.to_string()))?;
            let chunk_cap = policy
                .in_memory_prompt_chunk_tokens
                .max(policy.streaming_prompt_chunk_tokens);
            let budget = MoeMemoryBudget::from_artifact_and_layer_plans(
                artifact.total_payload_bytes(),
                &plans,
                artifact.config(),
                chunk_cap,
            )
            .map_err(fatal_engine_error)?;
            let plan = budget
                .resolve_for_limit(u64::try_from(active_memory_limit_bytes).unwrap_or(u64::MAX))
                .map_err(|err| invalid_request_error(err.to_string()))?;
            Ok(plan.engine_placement)
        }

        fn load_model(
            &self,
            runtime: MlxRuntime,
            artifact: &mut Self::Artifact,
            model_directory: &Path,
            active_memory_limit_bytes: usize,
            kv_growth_tokens: usize,
            policy: FamilyExecutionPolicy,
            attribution: &mut PerformanceAttribution,
        ) -> Result<Self::Model, InferenceEngineError> {
            Qwen35MoeModel::load_for_serving(
                runtime,
                artifact,
                model_directory,
                active_memory_limit_bytes,
                kv_growth_tokens,
                policy,
                attribution,
            )
        }

        qwen_format::impl_qwen_common_serving_backend_methods!();

        fn expert_count(m: &Self::Model) -> u32 {
            m.config.expert_count()
        }
        fn expert_memory_mode(m: &Self::Model) -> ExpertMemoryMode {
            m.expert_memory_mode()
        }
        fn engine_placement(m: &Self::Model, limit: u64) -> EnginePlacement {
            m.engine_placement(limit)
        }
        fn held_model_core_payload_bytes(m: &Self::Model, _: u64) -> u64 {
            m.held_model_core_payload_bytes()
        }
        fn held_expert_payload_bytes(m: &Self::Model) -> u64 {
            m.held_expert_payload_bytes()
        }
        fn minimum_mlx_memory_ceiling_bytes(m: &Self::Model, _: u64) -> u64 {
            m.minimum_mlx_memory_ceiling_bytes()
        }
        fn expert_residency_telemetry(m: &Self::Model) -> ExpertResidencyTelemetry {
            m.expert_residency_telemetry()
        }
        fn begin_decode_forward_of_rows(m: &Self::Model, rows: usize) {
            m.begin_decode_forward_of_rows(rows);
        }
        fn end_decode_forward(m: &Self::Model) {
            m.end_decode_forward();
        }
        fn reclaim_before_prompt_cache_retry(m: &Self::Model, deficit: usize) {
            m.reclaim_before_prompt_cache_retry(deficit);
        }

        fn resize_mlx_memory_ceiling(
            m: &mut Self::Model,
            ceiling_bytes: u64,
            _: u64,
        ) -> Result<(u64, MlxMemoryLimits), InferenceEngineError> {
            m.resize_mlx_memory_ceiling(ceiling_bytes)
        }
    }
}

text_generation::define_hybrid_mlx_engine_aliases!(
    engine = Qwen35MoeTextEngine,
    execution = Qwen35MoeInferenceExecution,
    backend = Qwen35MoeBackend
);
