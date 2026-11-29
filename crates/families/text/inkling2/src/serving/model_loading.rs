//! Loading the model on the owner thread.

use engine_core::InferenceEngineError;
use engine_core::inference_engine::load_result::EngineLoadResult;
use model_primitives::PerformanceAttribution;
use runtime_integration::MlxRuntime;
use text_generation::engine_errors::{fatal_engine_error, fatal_runtime_error};
use text_generation::generation_loop::model_loading_lifecycle::TextModelLoadingHooks;
use text_generation::model::TextServingModel;
use text_generation::model::model_chunking_configuration::TextModelChunkingConfiguration;
use text_generation::model::text_model::TextModel;

use crate::model::Inkling2Model;

use super::artifact::ValidatedInkling2Artifact;
use super::engine_state::Inkling2InferenceExecution;
use super::serving_model::Inkling2ServingModel;

const BYTES_PER_GIGABYTE: f64 = 1_073_741_824.0;

impl TextModelLoadingHooks for Inkling2InferenceExecution {
    fn load_and_materialize_model(
        &mut self,
        runtime: MlxRuntime,
        validated_artifact: ValidatedInkling2Artifact,
        _model_chunking: TextModelChunkingConfiguration,
        _model_loading_performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Inkling2ServingModel, InferenceEngineError> {
        let model = Inkling2Model::load(&runtime, validated_artifact.model_directory())
            .map_err(fatal_runtime_error)?;
        let serving_model = Inkling2ServingModel::new(runtime, model)?;
        refuse_a_limit_the_model_does_not_fit(&serving_model)?;
        serving_model
            .materialize_weights()
            .map_err(fatal_runtime_error)?;
        Ok(serving_model)
    }

    fn prepare_loaded_model(
        &mut self,
        model: &mut Inkling2ServingModel,
        _model_loading_performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(), InferenceEngineError> {
        // Reading the weights leaves freed staging buffers in the
        // `mlx_buffer_cache`; the first request should start without them.
        model
            .runtime()
            .synchronize_gpu_stream_and_clear_mlx_buffer_cache()
            .map_err(fatal_runtime_error)
    }

    fn adopt_loaded_model(&mut self, _model: &Inkling2ServingModel) {}

    fn engine_load_result(&self, minimum_mlx_memory_ceiling_bytes: u64) -> EngineLoadResult {
        let expert_memory_mode = self
            .core
            .model
            .as_ref()
            .map(Inkling2ServingModel::expert_memory_mode);
        EngineLoadResult::new()
            .with_expert_memory_mode(expert_memory_mode)
            .with_minimum_mlx_memory_ceiling_bytes(minimum_mlx_memory_ceiling_bytes)
    }
}

/// The whole model is kept in memory until streaming is served, so a limit
/// below the weights plus working room cannot serve it. Saying so at load
/// is kinder than failing inside the first prompt.
fn refuse_a_limit_the_model_does_not_fit(
    serving_model: &Inkling2ServingModel,
) -> Result<(), InferenceEngineError> {
    let needed_bytes = serving_model.resident_memory_floor_bytes();
    let limit_bytes = serving_model
        .runtime()
        .memory_limits()
        .active_memory_limit_bytes() as u64;
    if limit_bytes >= needed_bytes {
        return Ok(());
    }
    Err(fatal_engine_error(format!(
        "this model needs a memory limit of at least {:.1} GB and the limit is {:.1} GB",
        needed_bytes as f64 / BYTES_PER_GIGABYTE,
        limit_bytes as f64 / BYTES_PER_GIGABYTE,
    )))
}
