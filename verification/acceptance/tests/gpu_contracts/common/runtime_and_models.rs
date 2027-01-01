#[cfg(feature = "direct-mlx")]
use std::path::PathBuf;
#[cfg(feature = "direct-mlx")]
use std::time::Duration;

#[cfg(feature = "direct-mlx")]
use config::AstronomicalConfig;
#[cfg(feature = "direct-mlx")]
use runtime_integration::MlxMemoryLimits;
#[cfg(feature = "direct-mlx")]
use tokio::sync::{Mutex, MutexGuard};
#[cfg(feature = "direct-mlx")]
use tokio::{process::Command, time::timeout};

use super::{
    dense_vision_model_id, large_sparse_moe_streaming_model_id, optiq_ornith_dflash2_model_id,
    resident_sparse_moe_model_id, small_sparse_moe_streaming_model_id, streamed_dense_model_id,
};

#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
pub(crate) fn test_worker_kernel_capabilities(
    runtime: &runtime_integration::MlxRuntime,
) -> &'static model_serving::WorkerKernelCapabilities {
    use model_serving::PerformanceAttribution;
    model_serving::worker_process_kernel_capabilities(
        runtime,
        &mut PerformanceAttribution::disabled(),
    )
}

#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
pub(crate) fn forced_unsupported_worker_kernel_capabilities()
-> model_serving::WorkerKernelCapabilities {
    use model_serving::CustomKernelVerdict;
    let forced_demotion_description = "forced demotion for the serving fallback journey";
    model_serving::WorkerKernelCapabilities::with_forced_verdicts_for_tests([
        (
            model_serving::kernel_capability::SORTED_EXPERT_WEIGHTED_SUM,
            CustomKernelVerdict::Unsupported(model_serving::KernelUnsupportedReason::Compilation {
                description: forced_demotion_description.to_owned(),
            }),
        ),
        (
            model_serving::kernel_capability::GATED_DELTA_SEQUENCE,
            CustomKernelVerdict::Unsupported(model_serving::KernelUnsupportedReason::Execution {
                description: forced_demotion_description.to_owned(),
            }),
        ),
        (
            model_serving::kernel_capability::GATED_DELTA_BOUNDARY_CHECKPOINT,
            CustomKernelVerdict::Unsupported(
                model_serving::KernelUnsupportedReason::OutputMismatch {
                    description: forced_demotion_description.to_owned(),
                },
            ),
        ),
    ])
}

#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
pub(crate) fn standard_worker_chunking_configuration() -> ipc_protocol::WorkerChunkingConfiguration
{
    ipc_protocol::WorkerChunkingConfiguration {
        prompt_processing_chunk_size_tokens: Some(2_048),
        fixed_ssd_streaming_prompt_processing_chunk_size_tokens: 2_048,
        full_attention_key_value_growth_tokens: 256,
        prefill_graph_submission_layer_interval: 0,
        experimental_ssd_paging_generation_graph_submission_layer_interval: 3,
        ssd_prompt_cache_block_tokens: None,
        ssd_prompt_cache_common_prefix_stride_blocks: 4,
        experimental_in_memory_prefix_adoption_enabled: false,
        experimental_neural_engine_prefill_enabled: false,
        neural_engine_prefill_mode: None,
        multi_token_prediction_draft_tokens: None,
        kv_cache_format: None,
    }
}

#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
pub(crate) fn standard_qwen3_5_model_chunking_configuration()
-> model_serving::TextModelChunkingConfiguration {
    model_serving::TextModelChunkingConfiguration::new(256, 0, 3)
        .expect("the standard test model chunking configuration should be valid")
}

#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
pub(crate) fn materialize_bound_weights(model: &model_serving::Qwen3_5TextModel) {
    model
        .materialize_target_weights_with(
            model_serving::qwen3_5_core::model_math::weights::DecoderLayerResidency::BoundWeights,
        )
        .expect("the model weights should materialize");
}

#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
pub(crate) fn standard_request_decoder_state(
    qwen3_5_config: &model_serving::Qwen3_5Config,
) -> model_serving::RequestDecoderStateStack {
    model_serving::request_decoder_state_from_qwen3_5_config(qwen3_5_config, 256)
        .expect("the standard test decoder-state growth should be valid")
}

#[allow(dead_code)]
pub(crate) fn resolve_serving_acceptance_mlx_memory_ceiling_bytes(
    configured_mlx_memory_ceiling_bytes: Option<u64>,
    machine_mlx_memory_ceiling_bytes: usize,
) -> usize {
    configured_mlx_memory_ceiling_bytes.map_or(
        machine_mlx_memory_ceiling_bytes,
        |configured_ceiling| {
            usize::try_from(configured_ceiling)
                .unwrap_or(usize::MAX)
                .min(machine_mlx_memory_ceiling_bytes)
        },
    )
}

#[allow(dead_code)]
pub(crate) const SYNTHETIC_RED_PNG_BYTES: &[u8] = &[
    137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0, 0, 1, 8, 6, 0,
    0, 0, 31, 21, 196, 137, 0, 0, 0, 13, 73, 68, 65, 84, 120, 156, 99, 248, 207, 192, 240, 31, 0,
    5, 0, 1, 255, 137, 153, 61, 29, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
];

#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
static DIRECT_MLX_TEST_LOCK: Mutex<()> = Mutex::const_new(());

#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
const SYSCTL_EXECUTABLE_PATH: &str = "/usr/sbin/sysctl";
#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
const MODEL_ARTIFACT_MLX_MEMORY_LIMIT_SAMPLE_TIMEOUT: Duration = Duration::from_secs(2);

#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
pub(crate) const DIRECT_MLX_TEST_ACTIVE_MEMORY_LIMIT_BYTES: usize = 512 * 1024 * 1024;
#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
pub(crate) const DIRECT_MLX_TEST_MLX_BUFFER_CACHE_LIMIT_BYTES: usize = 8 * 1024 * 1024;

#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
pub(crate) async fn direct_mlx_test_guard() -> MutexGuard<'static, ()> {
    let gpu_exclusive = DIRECT_MLX_TEST_LOCK.lock().await;
    #[cfg(target_os = "macos")]
    super::worker_wired_residency::claim_wired_residency_as_the_worker_does();
    gpu_exclusive
}

/// Exclusive direct-MLX test guard paired with an initialized [`runtime_integration::MlxRuntime`].
///
/// Dereferences directly to `MlxRuntime` so tests keep GPU exclusion held for the
/// lifetime of the runtime handle without repeating memory-limit initialization boilerplate.
#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
pub(crate) struct DirectMlxTestRuntime {
    _direct_mlx_guard: MutexGuard<'static, ()>,
    runtime: runtime_integration::MlxRuntime,
}

#[cfg(feature = "direct-mlx")]
impl std::ops::Deref for DirectMlxTestRuntime {
    type Target = runtime_integration::MlxRuntime;

    fn deref(&self) -> &Self::Target {
        &self.runtime
    }
}

#[cfg(feature = "direct-mlx")]
impl std::ops::DerefMut for DirectMlxTestRuntime {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.runtime
    }
}

#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
pub(crate) fn initialize_direct_mlx_test_runtime_without_guard() -> runtime_integration::MlxRuntime
{
    runtime_integration::MlxRuntime::initialize(
        MlxMemoryLimits::new(
            DIRECT_MLX_TEST_ACTIVE_MEMORY_LIMIT_BYTES,
            DIRECT_MLX_TEST_MLX_BUFFER_CACHE_LIMIT_BYTES,
        )
        .expect("the direct MLX test memory limits should be valid"),
    )
    .expect("the direct MLX runtime should initialize")
}

#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
pub(crate) async fn initialize_direct_mlx_test_runtime() -> DirectMlxTestRuntime {
    let direct_mlx_guard = direct_mlx_test_guard().await;
    let runtime = initialize_direct_mlx_test_runtime_without_guard();
    DirectMlxTestRuntime {
        _direct_mlx_guard: direct_mlx_guard,
        runtime,
    }
}

#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
pub(crate) async fn sample_serving_acceptance_mlx_memory_limits() -> MlxMemoryLimits {
    let astronomical_config = AstronomicalConfig::load_from_development_location()
        .expect("the standard Astronomical configuration should load for model acceptance");
    let machine_mlx_memory_ceiling_bytes = sample_machine_mlx_memory_ceiling_bytes().await;
    let configured_mlx_memory_ceiling_bytes = astronomical_config
        .maximum_mlx_memory_bytes()
        .expect("the configured model-artifact MLX memory ceiling should be valid");
    let effective_mlx_memory_ceiling_bytes = resolve_serving_acceptance_mlx_memory_ceiling_bytes(
        configured_mlx_memory_ceiling_bytes,
        machine_mlx_memory_ceiling_bytes,
    );
    eprintln!(
        "[model-artifact-memory] machine_mlx_memory_ceiling_bytes={} configured_mlx_memory_ceiling_bytes={:?} effective_mlx_memory_ceiling_bytes={} active_memory_limit_bytes={} mlx_buffer_cache_limit_bytes={}",
        machine_mlx_memory_ceiling_bytes,
        configured_mlx_memory_ceiling_bytes,
        effective_mlx_memory_ceiling_bytes,
        effective_mlx_memory_ceiling_bytes,
        effective_mlx_memory_ceiling_bytes,
    );
    MlxMemoryLimits::new(
        effective_mlx_memory_ceiling_bytes,
        effective_mlx_memory_ceiling_bytes,
    )
    .expect("the machine-derived model-artifact MLX memory limits should be valid")
}

#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
pub(crate) struct MlxMemoryPolicyGuard {
    runtime: runtime_integration::MlxRuntime,
    shared_memory_limits: MlxMemoryLimits,
}

#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
impl MlxMemoryPolicyGuard {
    pub(crate) fn install_temporary_policy(
        shared_memory_limits: MlxMemoryLimits,
        temporary_memory_limits: MlxMemoryLimits,
    ) -> Self {
        let mut runtime = runtime_integration::MlxRuntime::initialize(shared_memory_limits)
            .expect("the shared MLX memory policy should initialize for the journey");
        runtime
            .update_memory_limits(temporary_memory_limits)
            .expect("the journey should transition to its temporary MLX memory policy");
        Self {
            runtime,
            shared_memory_limits,
        }
    }
}

#[cfg(feature = "direct-mlx")]
impl Drop for MlxMemoryPolicyGuard {
    fn drop(&mut self) {
        let _restore_result = self.runtime.update_memory_limits(self.shared_memory_limits);
        let _mlx_buffer_cache_release_result = self
            .runtime
            .synchronize_gpu_stream_and_reclaim_mlx_buffer_cache_above_threshold(0);
    }
}

#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
pub(crate) async fn sample_machine_serving_acceptance_mlx_memory_limits() -> MlxMemoryLimits {
    let machine_mlx_memory_ceiling_bytes = sample_machine_mlx_memory_ceiling_bytes().await;
    let configured_mlx_memory_ceiling_bytes =
        machine_mlx_memory_ceiling_bytes.min(MAXIMUM_MODEL_TEST_MEMORY_BYTES);
    eprintln!(
        "[model-artifact-machine-memory] machine_mlx_memory_ceiling_bytes={} configured_test_memory_ceiling_bytes={}",
        machine_mlx_memory_ceiling_bytes, configured_mlx_memory_ceiling_bytes,
    );
    MlxMemoryLimits::new(
        configured_mlx_memory_ceiling_bytes,
        configured_mlx_memory_ceiling_bytes,
    )
    .expect("the model-artifact test MLX memory limits should be valid")
}

#[cfg(feature = "direct-mlx")]
const MAXIMUM_MODEL_TEST_MEMORY_BYTES: usize = 36_000_000_000;

#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
pub(crate) async fn sample_machine_mlx_memory_ceiling_bytes() -> usize {
    let mut sysctl_command = Command::new(SYSCTL_EXECUTABLE_PATH);
    sysctl_command
        .arg("-n")
        .arg("hw.memsize")
        .kill_on_drop(true);
    let sysctl_output = timeout(
        MODEL_ARTIFACT_MLX_MEMORY_LIMIT_SAMPLE_TIMEOUT,
        sysctl_command.output(),
    )
    .await
    .unwrap_or_else(|_| {
        panic!(
            "sampling the physical memory size should finish within {} seconds",
            MODEL_ARTIFACT_MLX_MEMORY_LIMIT_SAMPLE_TIMEOUT.as_secs()
        )
    })
    .unwrap_or_else(|sample_error| {
        panic!("should sample the physical memory size: {sample_error}")
    });
    assert!(
        sysctl_output.status.success(),
        "sysctl should read the physical memory size successfully"
    );
    let physical_ram_bytes: u64 = String::from_utf8_lossy(&sysctl_output.stdout)
        .trim()
        .parse()
        .unwrap_or_else(|parse_error| {
            panic!("hw.memsize should be an unsigned integer: {parse_error}")
        });
    model_serving::machine_ceiling_from_physical_ram_bytes(physical_ram_bytes)
        .try_into()
        .expect("the machine MLX memory ceiling should fit in usize bytes")
}

#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
pub(crate) fn configured_large_sparse_moe_streaming_model_directory() -> PathBuf {
    configured_installed_model_directory_by_id(large_sparse_moe_streaming_model_id())
}

#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
pub(crate) fn configured_small_sparse_moe_streaming_model_directory() -> PathBuf {
    configured_installed_model_directory_by_id(small_sparse_moe_streaming_model_id())
}

#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
pub(crate) fn configured_dense_vision_model_directory() -> PathBuf {
    configured_installed_model_directory_by_id(dense_vision_model_id())
}

#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
pub(crate) fn configured_streamed_dense_model_directory() -> PathBuf {
    configured_installed_model_directory_by_id(streamed_dense_model_id())
}

#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
pub(crate) fn configured_resident_sparse_moe_model_directory() -> PathBuf {
    configured_installed_model_directory_by_id(resident_sparse_moe_model_id())
}

#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
pub(crate) fn configured_optiq_ornith_dflash2_model_directory() -> PathBuf {
    configured_installed_model_directory_by_id(optiq_ornith_dflash2_model_id())
}

#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
pub(crate) fn effective_discovered_models(
    astronomical_config: &AstronomicalConfig,
) -> Vec<config::DiscoveredModel> {
    let instance_paths = config::AstronomicalInstancePaths::default_location_instance_paths(
        config::AstronomicalRuntimeInstance::Development,
    )
    .expect("the standard Astronomical instance paths should resolve");
    config::discover_effective_models(
        &instance_paths.models_directory(),
        astronomical_config.model_directories(),
    )
    .expect("effective model discovery should complete")
    .discovered_models
}

#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
pub(crate) fn configured_discovered_model_by_id(
    astronomical_config: &AstronomicalConfig,
    model_id: &str,
) -> config::DiscoveredModel {
    effective_discovered_models(astronomical_config)
        .into_iter()
        .find(|discovered_model| discovered_model.model_id == model_id)
        .unwrap_or_else(|| {
            panic!(
                "effective model discovery should find model ID {model_id} under the standard Astronomical configuration"
            )
        })
}

#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
pub(crate) fn discovered_chat_capabilities(
    discovered_model: &config::DiscoveredModel,
) -> &config::ChatModelCapabilities {
    let config::ModelCapabilities::Chat(chat_capabilities) = &discovered_model.capabilities else {
        panic!(
            "model ID {} should identify a discovered chat model",
            discovered_model.model_id
        );
    };
    chat_capabilities
}

#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
pub(crate) fn configured_installed_model_directory_by_id(model_id: &str) -> PathBuf {
    let astronomical_config = AstronomicalConfig::load_from_development_location()
        .expect("the standard Astronomical configuration should load for model acceptance");
    configured_discovered_model_by_id(&astronomical_config, model_id).model_directory
}

#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
pub(crate) fn configured_model_directory_by_id(model_id: &str) -> Option<PathBuf> {
    let astronomical_config = AstronomicalConfig::load_from_development_location()
        .expect("the standard Astronomical configuration should load for model acceptance");
    astronomical_config
        .find_configured_model_directory_by_id(model_id)
        .unwrap_or_else(|discovery_error| {
            panic!(
                "model_directories discovery should complete for model ID {model_id}: {discovery_error}"
            )
        })
}

#[cfg(feature = "direct-mlx")]
#[allow(dead_code)]
pub(crate) fn configured_model_artifact_astro_ssd_prompt_cache_maximum_size_bytes() -> u64 {
    AstronomicalConfig::load_from_development_location()
        .expect("~/.astronomical-dev/config.json should load for model-artifact acceptance")
        .astro_ssd_prompt_cache()
        .expect("~/.astronomical-dev/config.json should define astro_ssd_prompt_cache.max_size_gb")
        .global_astro_ssd_prompt_cache_maximum_size_bytes()
}
