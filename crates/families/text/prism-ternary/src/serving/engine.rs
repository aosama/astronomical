//! Owner-thread [`HybridServingBackend`] and engine aliases for `prism-ternary`.

qwen_format::define_qwen_resident_serving_backend!(
    PrismTernaryBackend,
    PrismTernaryTextEngine,
    PrismTernaryInferenceExecution,
    crate::artifact::ValidatedPrismTernaryArtifact,
    crate::forward::PrismTernaryModel,
    "prism-ternary",
    b"astronomical-prism-ternary-visual-block-v1",
    |art| crate::policy::resolve_prism_ternary_execution_policy(art.config().hidden_size() as usize),
    |rt, art, _dir, vis, kv, attr| crate::forward::PrismTernaryModel::load_from_artifact(
        rt, art, vis, kv, attr
    )
);
