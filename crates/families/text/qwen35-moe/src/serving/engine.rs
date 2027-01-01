//! Owner-thread inference engine for the isolated `qwen35-moe` family.

text_generation::define_direct_mlx_engine!(
    engine = Qwen35MoeTextEngine,
    execution = Qwen35MoeInferenceExecution,
    backend = Qwen35MoeBackend,
    constructor = new_qwen35_moe_execution,
    label = "qwen35-moe",
    model = crate::forward::Qwen35MoeModel,
    validator = crate::artifact::Qwen35MoeArtifactValidator,
    load_model = |runtime, artifact, model_directory, should_bind_vision, attribution| {
        crate::forward::Qwen35MoeModel::load_from_artifact(
            runtime,
            &mut artifact,
            model_directory,
            should_bind_vision,
            256,
            true,
            &mut attribution,
        )
    }
);
