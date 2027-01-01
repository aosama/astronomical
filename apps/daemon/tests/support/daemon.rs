use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use astronomical_daemon::{
    ChatGenerationExecutor, ChatGenerationStreamEvent, GenerationPerformanceLog,
    ImageGenerationTimeouts, RuntimeModelGenerationDefaults, RuntimeModelPolicy,
    WorkerControlError, WorkerHandle, WorkerHealthStatus,
};
use ipc_protocol::{
    ChatGenerationCommand, ChatGenerationSettings, ChatMessage, ChatToolChoice, RequestId,
    WorkerAutoregressiveModelConfiguration, WorkerDecodeAstroExpertCachePolicy, WorkerLogLevel,
    WorkerModelConfiguration, WorkerStartupConfiguration,
};
use tokio::time::{Instant, sleep, timeout};

const DEFAULT_TEST_MODEL_LOAD_TIMEOUT: Duration = Duration::from_secs(60);

pub(crate) fn fixture_worker_executable_path(fixture_binary_name: &str) -> PathBuf {
    let compiled_daemon_fixture = PathBuf::from(
        std::env::var("CARGO_BIN_EXE_astronomical-daemon-test-fixture")
            .expect("Cargo should provide the astronomical-daemon-test-fixture path"),
    );
    let daemon_mode_dir = compiled_daemon_fixture
        .parent()
        .expect("daemon test fixture binary has a parent folder")
        .join("fixture-modes");
    std::fs::create_dir_all(&daemon_mode_dir).expect("daemon fixture-modes folder");
    let daemon_symlink = daemon_mode_dir.join(fixture_binary_name);
    #[cfg(unix)]
    if std::fs::read_link(&daemon_symlink).ok().as_deref()
        != Some(compiled_daemon_fixture.as_path())
    {
        let _ = std::fs::remove_file(&daemon_symlink);
        let _ = std::os::unix::fs::symlink(&compiled_daemon_fixture, &daemon_symlink);
    }
    daemon_symlink
}

pub(crate) async fn launch_ready_test_worker() -> WorkerHandle {
    let worker_handle = launch_test_executor(fixture_worker_executable_path(
        "astronomical-daemon-test-worker",
    ))
    .await
    .expect("the worker should launch");
    wait_for_worker_health(
        &worker_handle,
        WorkerHealthStatus::Ready,
        Duration::from_secs(5),
    )
    .await;
    worker_handle
}

pub(crate) async fn wait_for_worker_health(
    worker_handle: &WorkerHandle,
    expected_status: WorkerHealthStatus,
    maximum_wait: Duration,
) {
    let health_deadline = Instant::now() + maximum_wait;
    loop {
        let observed_status = worker_handle.worker_health_snapshot().status;
        if observed_status == expected_status {
            return;
        }
        assert!(
            Instant::now() < health_deadline,
            "worker health remained {observed_status:?} while waiting for {expected_status:?}"
        );
        sleep(Duration::from_millis(15)).await;
    }
}

pub(crate) async fn receive_chat_stream_event(
    stream_receiver: &mut tokio::sync::mpsc::Receiver<ChatGenerationStreamEvent>,
    timeout_duration: Duration,
) -> ChatGenerationStreamEvent {
    timeout(timeout_duration, stream_receiver.recv())
        .await
        .expect("the fixture should respond before the timeout")
        .expect("the stream should contain another event")
}

pub(crate) fn minimal_chat_command(
    model_id: &str,
    request_id: u64,
    max_output_tokens: u16,
) -> ChatGenerationCommand {
    ChatGenerationCommand {
        request_id: RequestId::new(request_id),
        model: model_id.to_owned(),
        messages: vec![ChatMessage::User {
            content: "hello".to_owned(),
            images: Vec::new(),
        }],
        tools: Vec::new(),
        tool_choice: ChatToolChoice::None,
        settings: ChatGenerationSettings::with_max_output_tokens(max_output_tokens),
        structured_generation: None,
    }
}

pub(crate) fn autoregressive_runtime_model_policy(
    model_id: &str,
    model_directory: impl Into<PathBuf>,
    maximum_output_tokens: u32,
) -> RuntimeModelPolicy {
    RuntimeModelPolicy {
        model_directory: model_directory.into(),
        generation_defaults: RuntimeModelGenerationDefaults {
            maximum_output_tokens: u16::try_from(maximum_output_tokens).ok(),
            temperature_thousandths: None,
            top_p_thousandths: None,
            repetition_penalty_thousandths: None,
        },
        configured_maximum_context_tokens: None,
        default_maximum_context_tokens: 2_048,
        configured_chunking_fields: Default::default(),
        worker_model_configuration: WorkerModelConfiguration::Autoregressive(
            WorkerAutoregressiveModelConfiguration {
                model_id: model_id.to_owned(),
                maximum_context_tokens: 2_048,
                maximum_output_tokens,
                chunking: crate::support::worker_chunking_with_prompt_chunk_tokens(256, 2_048),
            },
        ),
    }
}

pub(crate) fn image_runtime_model_policy(
    model_id: &str,
    model_directory: impl Into<PathBuf>,
    artifact_revision: &str,
) -> RuntimeModelPolicy {
    RuntimeModelPolicy {
        model_directory: model_directory.into(),
        generation_defaults: RuntimeModelGenerationDefaults {
            maximum_output_tokens: None,
            temperature_thousandths: None,
            top_p_thousandths: None,
            repetition_penalty_thousandths: None,
        },
        configured_maximum_context_tokens: None,
        default_maximum_context_tokens: 0,
        configured_chunking_fields: Default::default(),
        worker_model_configuration: WorkerModelConfiguration::ImageGeneration(
            ipc_protocol::WorkerImageGenerationModelConfiguration {
                model_id: model_id.to_owned(),
                model_family: "flux2_klein".to_owned(),
                artifact_revision: artifact_revision.to_owned(),
            },
        ),
    }
}

pub(crate) fn default_worker_startup_configuration(
    configuration_generation: &str,
    working_directory: &Path,
) -> WorkerStartupConfiguration {
    WorkerStartupConfiguration {
        neural_engine_program_directory: "neural-engine-programs".into(),
        configuration_generation: configuration_generation.to_owned(),
        global_astro_ssd_prompt_cache_root_directory: working_directory
            .join("astro-ssd-prompt-cache"),
        global_astro_ssd_prompt_cache_maximum_size_bytes: 50_000_000_000,
        astro_ssd_prompt_cache_enabled: true,
        configured_maximum_mlx_memory_bytes: None,
        performance_attribution_enabled: false,
        decode_astro_expert_cache_policy: WorkerDecodeAstroExpertCachePolicy::Baseline,
        logging_directory: working_directory.to_path_buf(),
        logging_level: WorkerLogLevel::Warn,
        retained_log_file_count: 7,
        metal_residency_refresh_enabled: false,
        parallel_slots: None,
    }
}

/// Creates a performance log backed by a temporary directory for test use.
/// The temporary directory is kept (not cleaned up) so it outlives the worker.
pub(crate) fn test_performance_log() -> GenerationPerformanceLog {
    let temp_dir = tempfile::tempdir().expect("test performance log directory should be created");
    let leaked_temp_dir = temp_dir.keep();
    GenerationPerformanceLog::open(&leaked_temp_dir)
        .expect("test performance log file should be created")
}

pub(crate) async fn launch_test_executor(
    worker_executable_path: impl AsRef<Path>,
) -> Result<WorkerHandle, WorkerControlError> {
    launch_test_worker_with_model_load_timeout(
        worker_executable_path,
        DEFAULT_TEST_MODEL_LOAD_TIMEOUT,
    )
    .await
}

pub(crate) async fn launch_test_executor_with_performance_log_directory(
    worker_executable_path: impl AsRef<Path>,
    performance_log_directory: &Path,
) -> Result<WorkerHandle, WorkerControlError> {
    let performance_log = GenerationPerformanceLog::open(performance_log_directory)
        .expect("test performance log file should be created");
    WorkerHandle::launch(
        worker_executable_path,
        DEFAULT_TEST_MODEL_LOAD_TIMEOUT,
        performance_log,
        Arc::new(HashMap::new()),
    )
    .await
}

pub(crate) async fn launch_test_executor_with_cancellation_acknowledgement_timeout(
    worker_executable_path: impl AsRef<Path>,
    worker_cancellation_acknowledgement_timeout: Duration,
) -> Result<WorkerHandle, WorkerControlError> {
    WorkerHandle::launch_with_cancellation_acknowledgement_timeout(
        worker_executable_path,
        DEFAULT_TEST_MODEL_LOAD_TIMEOUT,
        worker_cancellation_acknowledgement_timeout,
        test_performance_log(),
        Arc::new(HashMap::new()),
    )
    .await
}

pub(crate) async fn launch_test_executor_with_image_generation_timeouts(
    worker_executable_path: impl AsRef<Path>,
    cancellation_acknowledgement_timeout: Duration,
    image_generation_timeouts: ImageGenerationTimeouts,
) -> Result<WorkerHandle, WorkerControlError> {
    WorkerHandle::launch_with_image_generation_timeouts(
        worker_executable_path,
        DEFAULT_TEST_MODEL_LOAD_TIMEOUT,
        cancellation_acknowledgement_timeout,
        image_generation_timeouts,
        test_performance_log(),
        Arc::new(HashMap::new()),
    )
    .await
}

pub(crate) async fn launch_test_worker_with_model_load_timeout(
    worker_executable_path: impl AsRef<Path>,
    worker_model_load_timeout: Duration,
) -> Result<WorkerHandle, WorkerControlError> {
    WorkerHandle::launch(
        worker_executable_path,
        worker_model_load_timeout,
        test_performance_log(),
        Arc::new(HashMap::new()),
    )
    .await
}
