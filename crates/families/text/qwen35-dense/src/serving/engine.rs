//! Owner-thread inference engine for the isolated `qwen35-dense` family.

text_generation::define_direct_mlx_engine!(
    engine = Qwen35DenseTextEngine,
    execution = Qwen35DenseInferenceExecution,
    backend = Qwen35DenseBackend,
    constructor = new_qwen35_dense_execution,
    label = "qwen35-dense",
    model = crate::forward::Qwen35DenseModel,
    validator = crate::artifact::Qwen35DenseArtifactValidator,
    load_model = |runtime, artifact, model_directory, should_bind_vision, attribution| {
        crate::forward::Qwen35DenseModel::load_from_artifact(
            runtime,
            &mut artifact,
            Some(model_directory),
            should_bind_vision,
            256,
            &mut attribution,
        )
    }
);
