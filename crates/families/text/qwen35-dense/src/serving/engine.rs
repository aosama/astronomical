//! Owner-thread [`HybridServingBackend`] and engine aliases for `qwen35-dense`.

qwen_format::define_qwen_resident_serving_backend!(
    Qwen35DenseBackend,
    Qwen35DenseTextEngine,
    Qwen35DenseInferenceExecution,
    crate::artifact::ValidatedQwen35DenseArtifact,
    crate::forward::Qwen35DenseModel,
    "qwen35-dense",
    b"astronomical-qwen35-dense-visual-block-v1",
    |artifact| crate::policy::resolve_qwen35_dense_execution_policy(
        artifact.config().hidden_size() as usize
    ),
    |rt, art, dir, vis, kv, attr| crate::forward::Qwen35DenseModel::load_from_artifact(
        rt,
        art,
        Some(dir),
        vis,
        kv,
        attr
    )
);
