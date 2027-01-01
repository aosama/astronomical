//! Owner-thread inference engine for the isolated `prism-ternary` family.

text_generation::define_direct_mlx_engine!(
    engine = PrismTernaryTextEngine,
    execution = PrismTernaryInferenceExecution,
    backend = PrismTernaryBackend,
    constructor = new_prism_ternary_execution,
    label = "prism-ternary",
    model = crate::forward::PrismTernaryModel,
    validator = crate::artifact::PrismTernaryArtifactValidator,
    load_model = |runtime, artifact, _model_directory, should_bind_vision, attribution| {
        crate::forward::PrismTernaryModel::load_from_artifact(
            runtime,
            &mut artifact,
            should_bind_vision,
            256,
            &mut attribution,
        )
    }
);
