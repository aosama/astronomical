use ipc_protocol::{
    AstroSsdPromptCacheClearScope, MlxMemorySnapshotSource, ProtocolWriter, WorkerCommand,
    WorkerEvent,
};
use tokio::io::AsyncWrite;

use crate::InferenceEngine;
use crate::engine_backed_worker::support::{ActiveWorkerRequest, ModelFactory, WorkerRuntimeError};

use crate::engine_backed_worker::EngineBackedWorker;
use crate::engine_backed_worker::runtime::command_inbox::WorkerCommandInbox;
use crate::engine_backed_worker::worker_engines::{RequestOutputOf, WorkerEngines};

impl<Engines: WorkerEngines> EngineBackedWorker<Engines> {
    pub(in crate::engine_backed_worker) async fn serve_idle_command<
        WriteTransport: AsyncWrite + Unpin,
    >(
        &mut self,
        worker_command: WorkerCommand,
        command_inbox: &mut WorkerCommandInbox,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<Option<ActiveWorkerRequest<RequestOutputOf<Engines>>>, WorkerRuntimeError> {
        match worker_command {
            WorkerCommand::InitializeWorker(_) => Ok(None),
            WorkerCommand::Generate(generation_command) => {
                self.start_solo_autoregressive_slots(generation_command, event_writer)
                    .await
            }
            stepped_command @ (WorkerCommand::GenerateImage(_)
            | WorkerCommand::GenerateSpeech(_)
            | WorkerCommand::TranscribeAudio(_)
            | WorkerCommand::TrainDecisionModel(_)) => {
                self.start_stepped_request(stepped_command, event_writer)
                    .await
            }
            single_shot_command @ (WorkerCommand::GenerateEmbeddings(_)
            | WorkerCommand::GenerateDecisions(_)) => {
                self.start_single_shot_request(single_shot_command, event_writer)
                    .await?;
                Ok(None)
            }
            WorkerCommand::CountChatTokens(count_command) => {
                self.count_chat_tokens(count_command, event_writer).await?;
                Ok(None)
            }
            WorkerCommand::Cancel { .. } => Ok(None),
            WorkerCommand::SampleMlxMemory => {
                self.emit_mlx_memory_sample(MlxMemorySnapshotSource::IdlePoll, event_writer)
                    .await?;
                Ok(None)
            }
            WorkerCommand::UpdateMlxMemoryLimit {
                effective_mlx_memory_ceiling_bytes,
                configuration_generation,
            } => {
                self.update_mlx_memory_limit(
                    effective_mlx_memory_ceiling_bytes,
                    configuration_generation,
                    event_writer,
                )
                .await?;
                Ok(None)
            }
            WorkerCommand::SwapModel {
                model_directory,
                model_configuration,
            } => {
                self.serve_swap_model_command(&model_directory, model_configuration, event_writer)
                    .await?;
                Ok(None)
            }
            maintenance_command @ (WorkerCommand::ClearAstroSsdPromptCache { .. }
            | WorkerCommand::NgramDatabase { .. }) => {
                self.serve_idle_maintenance_command(
                    maintenance_command,
                    command_inbox,
                    event_writer,
                )
                .await?;
                Ok(None)
            }
        }
    }

    async fn start_solo_autoregressive_slots<WriteTransport>(
        &mut self,
        generation_command: ipc_protocol::ChatGenerationCommand,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<Option<ActiveWorkerRequest<RequestOutputOf<Engines>>>, WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        let Some(started_generation) = self
            .start_generation(generation_command, event_writer)
            .await?
        else {
            return Ok(None);
        };
        let slots =
            crate::engine_backed_worker::generation::multi_slot::ActiveAutoregressiveSlots::solo(
                started_generation,
            );
        self.sync_active_slots_status(&slots, event_writer).await?;
        Ok(Some(ActiveWorkerRequest::Autoregressive(Box::new(slots))))
    }

    async fn serve_idle_maintenance_command<WriteTransport: AsyncWrite + Unpin>(
        &mut self,
        maintenance_command: WorkerCommand,
        command_inbox: &mut WorkerCommandInbox,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError> {
        match maintenance_command {
            WorkerCommand::ClearAstroSsdPromptCache {
                model_id,
                clear_scope,
            } => {
                self.clear_astro_ssd_prompt_cache(model_id, clear_scope, event_writer)
                    .await
            }
            WorkerCommand::NgramDatabase { request_id, job } => {
                self.serve_ngram_database_command(request_id, job, command_inbox, event_writer)
                    .await
            }
            _ => Ok(()),
        }
    }

    /// Swaps the loaded model, answering a failed swap with `ModelSwapFailed`
    /// that says whether the previously loaded model is still serving.
    async fn serve_swap_model_command<WriteTransport>(
        &mut self,
        model_directory: &str,
        model_configuration: ipc_protocol::WorkerModelConfiguration,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        let Err(swap_error) = self
            .swap_model(model_directory, model_configuration, event_writer)
            .await
        else {
            return Ok(());
        };
        let loaded_model_remains_ready = self.loaded_runtime.is_some();
        let model_load_failure_reason = match &swap_error {
            WorkerRuntimeError::ModelSwapFailed {
                model_load_failure_reason,
            } => model_load_failure_reason.clone(),
            _ => "model initialization failed".to_owned(),
        };
        tracing::error!(
            model_directory,
            error = %swap_error,
            loaded_model_remains_ready,
            "model swap failed"
        );
        event_writer
            .send_event(&WorkerEvent::ModelSwapFailed {
                loaded_model_remains_ready,
                model_load_failure_reason,
            })
            .await?;
        Ok(())
    }

    async fn clear_parked_zero_gpu_astro_ssd_prompt_cache(
        &mut self,
        model_id: Option<String>,
        clear_scope: AstroSsdPromptCacheClearScope,
    ) -> Result<Option<WorkerEvent>, WorkerRuntimeError> {
        let mut latest_event = None;
        for parked_engine in self.parked_zero_gpu_runtime.parked_engines_mut() {
            let cleared = parked_engine
                .clear_astro_ssd_prompt_cache(model_id.clone(), clear_scope)
                .await
                .map_err(
                    |engine_error| WorkerRuntimeError::AstroSsdPromptCacheClearFailed {
                        reason: engine_error.to_string(),
                    },
                )?;
            if cleared.is_some() {
                latest_event = cleared;
            }
        }
        Ok(latest_event)
    }

    async fn clear_loaded_engine_astro_ssd_prompt_cache(
        &mut self,
        model_id: Option<String>,
        clear_scope: AstroSsdPromptCacheClearScope,
    ) -> Result<Option<WorkerEvent>, WorkerRuntimeError> {
        let Some(crate::engine_backed_worker::LoadedRuntime::Autoregressive(loaded_model)) =
            self.loaded_runtime.as_mut()
        else {
            return Ok(None);
        };
        loaded_model
            .engine
            .clear_astro_ssd_prompt_cache(model_id, clear_scope)
            .await
            .map_err(
                |engine_error| WorkerRuntimeError::AstroSsdPromptCacheClearFailed {
                    reason: engine_error.to_string(),
                },
            )
    }

    /// Clears the persistent astro SSD prompt cache footprint for a scoped or global model identity.
    ///
    /// A loaded engine gets first ownership so its in-memory index is reset on
    /// the MLX owner thread. Engines without an open `astro_ssd_prompt_cache` use the factory's
    /// startup root, which also supports clears while the `astro_ssd_prompt_cache` is disabled and idle-worker clears.
    async fn clear_astro_ssd_prompt_cache<WriteTransport>(
        &mut self,
        model_id: Option<String>,
        clear_scope: AstroSsdPromptCacheClearScope,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        let _performance_log = AstroSsdPromptCacheClearPerformanceLog::start(
            self.model_factory
                .as_ref()
                .is_some_and(ModelFactory::performance_attribution_enabled),
            model_id.as_deref(),
        );
        let parked_clear_event = self
            .clear_parked_zero_gpu_astro_ssd_prompt_cache(model_id.clone(), clear_scope)
            .await?;
        if let Some(clear_event) = self
            .clear_loaded_engine_astro_ssd_prompt_cache(model_id.clone(), clear_scope)
            .await?
        {
            self.emit_astro_ssd_prompt_cache_stats(event_writer).await?;
            event_writer.send_event(&clear_event).await?;
            return Ok(());
        }
        let clear_event = match parked_clear_event {
            Some(event) => event,
            None => self.clear_factory_astro_ssd_prompt_cache_directory(model_id, clear_scope)?,
        };
        event_writer.send_event(&clear_event).await?;
        Ok(())
    }

    fn clear_factory_astro_ssd_prompt_cache_directory(
        &self,
        model_id: Option<String>,
        clear_scope: AstroSsdPromptCacheClearScope,
    ) -> Result<WorkerEvent, WorkerRuntimeError> {
        #[cfg(feature = "direct-mlx")]
        {
            let clear_outcome = match self
                .model_factory
                .as_ref()
                .and_then(|factory| factory.global_astro_ssd_prompt_cache_root_directory())
            {
                Some(global_astro_ssd_prompt_cache_root_directory) => {
                    crate::clear_astro_ssd_prompt_cache_directory_with_scope(
                        global_astro_ssd_prompt_cache_root_directory,
                        model_id.as_deref(),
                        clear_scope,
                    )
                    .map_err(|clear_error| {
                        WorkerRuntimeError::AstroSsdPromptCacheClearFailed {
                            reason: clear_error.to_string(),
                        }
                    })?
                }
                None => crate::AstroSsdPromptCacheClearOutcome {
                    model_id: model_id.clone(),
                    blocks_removed: 0,
                    bytes_freed: 0,
                },
            };
            Ok(WorkerEvent::AstroSsdPromptCacheCleared {
                model_id: clear_outcome.model_id,
                blocks_removed: clear_outcome.blocks_removed,
                bytes_freed: clear_outcome.bytes_freed,
            })
        }

        #[cfg(not(feature = "direct-mlx"))]
        {
            let _ = clear_scope;
            Ok(WorkerEvent::AstroSsdPromptCacheCleared {
                model_id,
                blocks_removed: 0,
                bytes_freed: 0,
            })
        }
    }
}

/// Emits paired timing boundaries only when performance attribution is enabled.
struct AstroSsdPromptCacheClearPerformanceLog {
    active_operation: Option<(std::time::Instant, Option<String>)>,
}

impl AstroSsdPromptCacheClearPerformanceLog {
    fn start(is_enabled: bool, model_id: Option<&str>) -> Self {
        let active_operation =
            is_enabled.then(|| (std::time::Instant::now(), model_id.map(str::to_owned)));
        if active_operation.is_some() {
            tracing::info!(
                operation = "astro_ssd_prompt_cache_clear",
                phase = "start",
                model_id,
                "performance attribution operation started"
            );
        }
        Self { active_operation }
    }
}

impl Drop for AstroSsdPromptCacheClearPerformanceLog {
    fn drop(&mut self) {
        if let Some((operation_started_at, model_id)) = self.active_operation.as_ref() {
            tracing::info!(
                operation = "astro_ssd_prompt_cache_clear",
                phase = "end",
                elapsed_millis = operation_started_at.elapsed().as_millis(),
                model_id,
                "performance attribution operation completed"
            );
        }
    }
}
