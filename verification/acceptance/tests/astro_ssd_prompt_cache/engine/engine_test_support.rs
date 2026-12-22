/// Keeps the hosted drafter silent so cold and restored `astro_ssd_prompt_cache`
/// replies can be compared token-for-token without batched verification drift.
#[cfg(feature = "direct-mlx")]
pub(super) async fn keep_the_hosted_drafter_silent(
    qwen3_5_engine: &model_serving::Qwen3_5TextEngine,
) {
    use model_serving::Qwen3_5TextEngineTestControls;
    qwen3_5_engine
        .set_hosted_drafter_writes_replies_for_tests(false)
        .await
        .expect("the engine takes the drafter's part");
}

/// Adopts the MLX runtime limits already configured by the loaded engine.
#[cfg(feature = "direct-mlx")]
pub(super) fn runtime_the_engine_configured(
    requested_memory_limits: runtime_integration::MlxMemoryLimits,
) -> runtime_integration::MlxRuntime {
    use runtime_integration::{MlxMemoryLimits, MlxRuntime, MlxRuntimeError};
    match MlxRuntime::initialize(requested_memory_limits) {
        Ok(mlx_runtime) => mlx_runtime,
        Err(MlxRuntimeError::RuntimeAlreadyConfigured {
            active_memory_limit_bytes,
            mlx_buffer_cache_limit_bytes,
        }) => MlxRuntime::initialize(
            MlxMemoryLimits::new(active_memory_limit_bytes, mlx_buffer_cache_limit_bytes)
                .expect("the limits in force are valid"),
        )
        .expect("the journey should share the engine's MLX runtime"),
        Err(runtime_error) => panic!("the MLX runtime should be reachable: {runtime_error}"),
    }
}
