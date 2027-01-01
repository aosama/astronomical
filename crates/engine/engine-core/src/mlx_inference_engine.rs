//! The owner-thread engine every model family runs on: one MLX thread owns
//! the model, and requests reach it over channels.
//!
//! A family builds it with `MlxInferenceEngine::new` and an execution of its
//! own; family-specific constructors and test controls are traits in the
//! family's crate, since only this crate may add inherent methods here.

use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::{self, JoinHandle};

use ipc_protocol::{
    AstroSsdPromptCacheClearScope, NeuralEnginePrefillStatus, RequestId, WorkerEvent,
};
use tokio::sync::oneshot;

use crate::inference_engine::{
    EngineGenerationStart, EngineLoadResult, GeneratedToken, GenerationFinalization,
    InferenceEngine, InferenceEngineError, LoadProgressReporter, LoadProgressUpdate,
    MlxInferenceExecution, NeuralEngineVisionPrewarmStep,
};
use crate::memory::telemetry::MlxMemoryLimitAdjustment;
use crate::memory::telemetry::MlxMemoryTelemetry;

const MLX_OWNER_COMMAND_CAPACITY: usize = 1;

/// Generic asynchronous facade for one architecture-specific MLX owner thread.
pub struct MlxInferenceEngine<Execution>
where
    Execution: MlxInferenceExecution,
{
    command_sender: SyncSender<MlxInferenceCommand<Execution>>,
    owner_thread: Option<JoinHandle<()>>,
}

impl<Execution> MlxInferenceEngine<Execution>
where
    Execution: MlxInferenceExecution,
{
    /// Starts an MLX owner thread and constructs the architecture implementation on that thread.
    pub fn new(
        create_inference_execution: impl FnOnce() -> Execution + Send + 'static,
    ) -> Result<Self, InferenceEngineError> {
        let (command_sender, command_receiver) = sync_channel(MLX_OWNER_COMMAND_CAPACITY);
        let owner_thread = thread::Builder::new()
            .name("astronomical-mlx-inference-owner".to_owned())
            .spawn(move || run_mlx_owner(create_inference_execution(), command_receiver))
            .map_err(|source| InferenceEngineError::Fatal {
                reason: format!("failed to start MLX inference owner thread: {source}"),
            })?;
        Ok(Self {
            command_sender,
            owner_thread: Some(owner_thread),
        })
    }

    fn send_command(
        &self,
        inference_command: MlxInferenceCommand<Execution>,
    ) -> Result<(), InferenceEngineError> {
        self.command_sender
            .send(inference_command)
            .map_err(|_| InferenceEngineError::Fatal {
                reason: "MLX inference owner thread stopped unexpectedly".to_owned(),
            })
    }

    #[cfg(feature = "direct-mlx")]
    pub async fn run_owner_test_operation(
        &self,
        owner_test_operation: impl FnOnce(&mut Execution) -> Result<(), InferenceEngineError>
        + Send
        + 'static,
    ) -> Result<(), InferenceEngineError> {
        let (completion_sender, completion_receiver) = oneshot::channel();
        self.send_command(MlxInferenceCommand::RunOwnerTestOperation {
            owner_test_operation: Box::new(owner_test_operation),
            completion_sender,
        })?;
        receive_owner_result(completion_receiver).await
    }
}

impl<Execution> InferenceEngine for MlxInferenceEngine<Execution>
where
    Execution: MlxInferenceExecution,
{
    type Request = Execution::Request;

    async fn load(&mut self) -> Result<EngineLoadResult, InferenceEngineError> {
        self.load_with_progress(None).await
    }

    async fn load_with_progress(
        &mut self,
        progress_sender: Option<tokio::sync::mpsc::UnboundedSender<LoadProgressUpdate>>,
    ) -> Result<EngineLoadResult, InferenceEngineError> {
        let (completion_sender, completion_receiver) = oneshot::channel();
        self.send_command(MlxInferenceCommand::Load {
            completion_sender,
            progress_sender,
        })?;
        receive_owner_result(completion_receiver).await
    }

    async fn start_generation(
        &mut self,
        inference_request: Self::Request,
    ) -> Result<EngineGenerationStart, InferenceEngineError> {
        self.start_generation_with_progress(inference_request, None)
            .await
    }

    async fn start_generation_with_progress(
        &mut self,
        inference_request: Self::Request,
        progress_sender: Option<tokio::sync::mpsc::UnboundedSender<LoadProgressUpdate>>,
    ) -> Result<EngineGenerationStart, InferenceEngineError> {
        let (completion_sender, completion_receiver) = oneshot::channel();
        self.send_command(MlxInferenceCommand::StartGeneration {
            inference_request,
            completion_sender,
            progress_sender,
        })?;
        receive_owner_result(completion_receiver).await
    }

    async fn decode_next_token(
        &mut self,
        request_id: RequestId,
    ) -> Result<GeneratedToken, InferenceEngineError> {
        let (completion_sender, completion_receiver) = oneshot::channel();
        self.send_command(MlxInferenceCommand::DecodeNextToken {
            request_id,
            completion_sender,
        })?;
        receive_owner_result(completion_receiver).await
    }

    async fn inject_input_tokens(
        &mut self,
        request_id: RequestId,
        input_token_ids: Vec<u32>,
    ) -> Result<(), InferenceEngineError> {
        let (completion_sender, completion_receiver) = oneshot::channel();
        self.send_command(MlxInferenceCommand::InjectInputTokens {
            request_id,
            input_token_ids,
            completion_sender,
        })?;
        receive_owner_result(completion_receiver).await
    }

    async fn cancel_generation(
        &mut self,
        request_id: RequestId,
    ) -> Result<GenerationFinalization, InferenceEngineError> {
        let (completion_sender, completion_receiver) = oneshot::channel();
        self.send_command(MlxInferenceCommand::CancelGeneration {
            request_id,
            completion_sender,
        })?;
        receive_owner_result(completion_receiver).await
    }

    async fn advance_neural_engine_preparation(
        &mut self,
    ) -> Result<Option<NeuralEnginePrefillStatus>, InferenceEngineError> {
        self.send_neural_engine_command(None, MlxInferenceCommand::AdvanceNeuralEnginePreparation)
            .await
    }

    async fn advance_neural_engine_vision_prewarm(
        &mut self,
    ) -> Result<NeuralEngineVisionPrewarmStep, InferenceEngineError> {
        self.send_neural_engine_command(
            NeuralEngineVisionPrewarmStep::DONE,
            MlxInferenceCommand::AdvanceNeuralEngineVisionPrewarm,
        )
        .await
    }

    async fn poll_live_neural_engine_telemetry(
        &mut self,
    ) -> Result<crate::inference_engine::LiveNeuralEngineTelemetryUpdate, InferenceEngineError>
    {
        self.send_neural_engine_command(
            (None, None),
            MlxInferenceCommand::PollLiveNeuralEngineTelemetry,
        )
        .await
    }

    async fn pulse_agx_residency(&mut self) -> Result<(), InferenceEngineError> {
        let (completion_sender, completion_receiver) = oneshot::channel();
        self.send_command(MlxInferenceCommand::PulseAgxResidency(completion_sender))?;
        receive_owner_result(completion_receiver).await
    }

    async fn collect_astro_ssd_prompt_cache_stats(
        &self,
    ) -> Result<Option<WorkerEvent>, InferenceEngineError> {
        let (completion_sender, completion_receiver) = oneshot::channel();
        self.send_command(MlxInferenceCommand::CollectAstroSsdPromptCacheStats(
            completion_sender,
        ))?;
        receive_owner_result(completion_receiver).await
    }

    async fn clear_astro_ssd_prompt_cache(
        &mut self,
        model_id: Option<String>,
        clear_scope: AstroSsdPromptCacheClearScope,
    ) -> Result<Option<WorkerEvent>, InferenceEngineError> {
        let (completion_sender, completion_receiver) = oneshot::channel();
        self.send_command(MlxInferenceCommand::ClearAstroSsdPromptCache {
            model_id,
            clear_scope,
            completion_sender,
        })?;
        receive_owner_result(completion_receiver).await
    }

    fn uses_zero_mlx_gpu_memory(&self) -> bool {
        Execution::USES_ZERO_MLX_GPU_MEMORY
    }

    async fn collect_mlx_memory_telemetry(
        &self,
    ) -> Result<Option<MlxMemoryTelemetry>, InferenceEngineError> {
        let (completion_sender, completion_receiver) = oneshot::channel();
        self.send_command(MlxInferenceCommand::CollectMlxMemoryTelemetry(
            completion_sender,
        ))?;
        receive_owner_result(completion_receiver).await
    }

    async fn update_mlx_memory_limit(
        &mut self,
        requested_mlx_memory_ceiling_bytes: u64,
    ) -> Result<MlxMemoryLimitAdjustment, InferenceEngineError> {
        let (completion_sender, completion_receiver) = oneshot::channel();
        self.send_command(MlxInferenceCommand::UpdateMlxMemoryLimit {
            requested_mlx_memory_ceiling_bytes,
            completion_sender,
        })?;
        receive_owner_result(completion_receiver).await
    }
}

impl<Execution> MlxInferenceEngine<Execution>
where
    Execution: MlxInferenceExecution,
{
    /// Sends a Neural Engine maintenance/telemetry command to the owner thread,
    /// short-circuiting with `unsupported_default` when this execution does not
    /// prepare Neural Engine programs.
    async fn send_neural_engine_command<Output>(
        &mut self,
        unsupported_default: Output,
        build_command: impl FnOnce(OwnerResultSender<Output>) -> MlxInferenceCommand<Execution>,
    ) -> Result<Output, InferenceEngineError> {
        if !Execution::PREPARES_NEURAL_ENGINE_PROGRAMS {
            return Ok(unsupported_default);
        }
        let (completion_sender, completion_receiver) = oneshot::channel();
        self.send_command(build_command(completion_sender))?;
        receive_owner_result(completion_receiver).await
    }
}

impl<Execution> Drop for MlxInferenceEngine<Execution>
where
    Execution: MlxInferenceExecution,
{
    fn drop(&mut self) {
        let _owner_was_already_stopped = self
            .command_sender
            .send(MlxInferenceCommand::Shutdown)
            .is_err();
        if let Some(owner_thread) = self.owner_thread.take() {
            let _owner_thread_panicked = owner_thread.join().is_err();
        }
    }
}

enum MlxInferenceCommand<Execution>
where
    Execution: MlxInferenceExecution,
{
    Load {
        completion_sender: OwnerResultSender<EngineLoadResult>,
        progress_sender: Option<tokio::sync::mpsc::UnboundedSender<LoadProgressUpdate>>,
    },
    StartGeneration {
        inference_request: Execution::Request,
        completion_sender: OwnerResultSender<EngineGenerationStart>,
        progress_sender: Option<tokio::sync::mpsc::UnboundedSender<LoadProgressUpdate>>,
    },
    DecodeNextToken {
        request_id: RequestId,
        completion_sender: OwnerResultSender<GeneratedToken>,
    },
    InjectInputTokens {
        request_id: RequestId,
        input_token_ids: Vec<u32>,
        completion_sender: OwnerResultSender<()>,
    },
    CancelGeneration {
        request_id: RequestId,
        completion_sender: OwnerResultSender<GenerationFinalization>,
    },
    AdvanceNeuralEnginePreparation(OwnerResultSender<Option<NeuralEnginePrefillStatus>>),
    AdvanceNeuralEngineVisionPrewarm(OwnerResultSender<NeuralEngineVisionPrewarmStep>),
    PollLiveNeuralEngineTelemetry(
        OwnerResultSender<crate::inference_engine::LiveNeuralEngineTelemetryUpdate>,
    ),
    PulseAgxResidency(OwnerResultSender<()>),
    CollectAstroSsdPromptCacheStats(OwnerResultSender<Option<WorkerEvent>>),
    ClearAstroSsdPromptCache {
        model_id: Option<String>,
        clear_scope: AstroSsdPromptCacheClearScope,
        completion_sender: OwnerResultSender<Option<WorkerEvent>>,
    },
    CollectMlxMemoryTelemetry(OwnerResultSender<Option<MlxMemoryTelemetry>>),
    UpdateMlxMemoryLimit {
        requested_mlx_memory_ceiling_bytes: u64,
        completion_sender: OwnerResultSender<MlxMemoryLimitAdjustment>,
    },
    #[cfg(feature = "direct-mlx")]
    RunOwnerTestOperation {
        owner_test_operation: OwnerTestOperation<Execution>,
        completion_sender: OwnerResultSender<()>,
    },
    Shutdown,
}

type OwnerResultSender<Output> = oneshot::Sender<Result<Output, InferenceEngineError>>;

/// An owned one-shot operation executed against the owner's live engine.
#[cfg(feature = "direct-mlx")]
type OwnerTestOperation<Execution> =
    Box<dyn FnOnce(&mut Execution) -> Result<(), InferenceEngineError> + Send>;

fn run_mlx_owner<Execution>(
    mut execution: Execution,
    command_receiver: Receiver<MlxInferenceCommand<Execution>>,
) where
    Execution: MlxInferenceExecution,
{
    while let Ok(inference_command) = command_receiver.recv() {
        match inference_command {
            MlxInferenceCommand::Load {
                completion_sender,
                progress_sender,
            } => {
                let reporter = LoadProgressReporter::from_optional_sender(progress_sender);
                let _receiver_was_dropped = completion_sender
                    .send(execution.load_with_progress(&reporter))
                    .is_err();
            }
            MlxInferenceCommand::StartGeneration {
                inference_request,
                completion_sender,
                progress_sender,
            } => {
                let reporter = LoadProgressReporter::from_optional_sender(progress_sender);
                let _receiver_was_dropped = completion_sender
                    .send(execution.start_generation_with_progress(inference_request, &reporter))
                    .is_err();
            }
            MlxInferenceCommand::DecodeNextToken {
                request_id,
                completion_sender,
            } => {
                let _receiver_was_dropped = completion_sender
                    .send(execution.decode_next_token(request_id))
                    .is_err();
            }
            MlxInferenceCommand::InjectInputTokens {
                request_id,
                input_token_ids,
                completion_sender,
            } => {
                let _receiver_was_dropped = completion_sender
                    .send(execution.inject_input_tokens(request_id, input_token_ids))
                    .is_err();
            }
            MlxInferenceCommand::CancelGeneration {
                request_id,
                completion_sender,
            } => {
                let _receiver_was_dropped = completion_sender
                    .send(execution.cancel_generation(request_id))
                    .is_err();
            }
            #[cfg(feature = "direct-mlx")]
            MlxInferenceCommand::RunOwnerTestOperation {
                owner_test_operation,
                completion_sender,
            } => {
                let _receiver_was_dropped = completion_sender
                    .send(owner_test_operation(&mut execution))
                    .is_err();
            }
            MlxInferenceCommand::Shutdown => return,
            idle_or_maintenance => {
                serve_idle_or_maintenance_command(&mut execution, idle_or_maintenance);
            }
        }
    }
}

/// Serves between-request AGX residency pulses before delegating the remaining
/// maintenance commands.
fn serve_idle_or_maintenance_command<Execution>(
    execution: &mut Execution,
    command: MlxInferenceCommand<Execution>,
) where
    Execution: MlxInferenceExecution,
{
    if let MlxInferenceCommand::PulseAgxResidency(completion_sender) = command {
        execution.pulse_agx_residency();
        let _receiver_was_dropped = completion_sender.send(Ok(())).is_err();
    } else {
        serve_live_telemetry_or_maintenance_command(execution, command);
    }
}

/// Serves mid-request live Neural Engine telemetry polls before delegating
/// idle vision prewarm and remaining maintenance commands.
fn serve_live_telemetry_or_maintenance_command<Execution>(
    execution: &mut Execution,
    command: MlxInferenceCommand<Execution>,
) where
    Execution: MlxInferenceExecution,
{
    if let MlxInferenceCommand::PollLiveNeuralEngineTelemetry(completion_sender) = command {
        let _receiver_was_dropped = completion_sender
            .send(Ok(execution.poll_live_neural_engine_telemetry()))
            .is_err();
    } else {
        serve_vision_prewarm_or_maintenance_command(execution, command);
    }
}

/// Serves non-blocking idle ANE vision bucket prewarm steps before delegating
/// remaining between-request maintenance commands (#3799).
fn serve_vision_prewarm_or_maintenance_command<Execution>(
    execution: &mut Execution,
    command: MlxInferenceCommand<Execution>,
) where
    Execution: MlxInferenceExecution,
{
    if let MlxInferenceCommand::AdvanceNeuralEngineVisionPrewarm(completion_sender) = command {
        let _receiver_was_dropped = completion_sender
            .send(Ok(execution.advance_neural_engine_vision_prewarm()))
            .is_err();
    } else {
        serve_maintenance_command(execution, command);
    }
}

/// Everything that happens to a loaded model between requests.
fn serve_maintenance_command<Execution>(
    execution: &mut Execution,
    maintenance_command: MlxInferenceCommand<Execution>,
) where
    Execution: MlxInferenceExecution,
{
    match maintenance_command {
        MlxInferenceCommand::AdvanceNeuralEnginePreparation(completion_sender) => {
            let _receiver_was_dropped = completion_sender
                .send(Ok(execution.advance_neural_engine_preparation()))
                .is_err();
        }
        MlxInferenceCommand::CollectAstroSsdPromptCacheStats(completion_sender) => {
            let _receiver_was_dropped = completion_sender
                .send(execution.collect_astro_ssd_prompt_cache_stats())
                .is_err();
        }
        MlxInferenceCommand::ClearAstroSsdPromptCache {
            model_id,
            clear_scope,
            completion_sender,
        } => {
            let _receiver_was_dropped = completion_sender
                .send(execution.clear_astro_ssd_prompt_cache(model_id, clear_scope))
                .is_err();
        }
        MlxInferenceCommand::CollectMlxMemoryTelemetry(completion_sender) => {
            let _receiver_was_dropped = completion_sender
                .send(execution.collect_mlx_memory_telemetry())
                .is_err();
        }
        MlxInferenceCommand::UpdateMlxMemoryLimit {
            requested_mlx_memory_ceiling_bytes,
            completion_sender,
        } => {
            let _receiver_was_dropped = completion_sender
                .send(execution.update_mlx_memory_limit(requested_mlx_memory_ceiling_bytes))
                .is_err();
        }
        // `run_mlx_owner` and the helpers above serve these themselves. Named rather than a
        // catch-all, so a new command cannot be silently ignored here.
        MlxInferenceCommand::Load { .. }
        | MlxInferenceCommand::StartGeneration { .. }
        | MlxInferenceCommand::DecodeNextToken { .. }
        | MlxInferenceCommand::InjectInputTokens { .. }
        | MlxInferenceCommand::CancelGeneration { .. }
        | MlxInferenceCommand::AdvanceNeuralEngineVisionPrewarm(_)
        | MlxInferenceCommand::PollLiveNeuralEngineTelemetry(_)
        | MlxInferenceCommand::PulseAgxResidency(_)
        | MlxInferenceCommand::Shutdown => {}
        #[cfg(feature = "direct-mlx")]
        MlxInferenceCommand::RunOwnerTestOperation { .. } => {}
    }
}

async fn receive_owner_result<Output>(
    completion_receiver: oneshot::Receiver<Result<Output, InferenceEngineError>>,
) -> Result<Output, InferenceEngineError> {
    completion_receiver
        .await
        .map_err(|_| InferenceEngineError::Fatal {
            reason: "MLX inference owner stopped before reporting command completion".to_owned(),
        })?
}
