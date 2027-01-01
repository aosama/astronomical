use crate::engine_backed_worker::worker_engines::{RequestOutputOf, WorkerEngines};
use ipc_protocol::{
    ChatGenerationCompletionReason, ChatGenerationFailureReason, ChatGenerationOutput,
    MlxMemorySnapshotSource, NeuralEnginePrefillStatus, ProtocolWriter, RequestId, WorkerEvent,
    WorkerMlxMemorySnapshot,
};
use tokio::io::AsyncWrite;

use crate::engine_backed_worker::support::{ActiveEngineGeneration, engine_generation_error};
use crate::model_generation_processor::{ModelGenerationOutputError, ModelGenerationProcessor};
use crate::{
    EngineBackedWorker, GenerationFinalization, ImageGenerationEngine, InferenceEngine,
    WorkerRuntimeError,
};

use crate::engine_backed_worker::LoadedRuntime;
use crate::memory::telemetry::MlxMemoryTelemetry;

impl<Engines: WorkerEngines> EngineBackedWorker<Engines> {
    pub(crate) async fn emit_model_outputs<WriteTransport>(
        &self,
        active_generation: &mut ActiveEngineGeneration<RequestOutputOf<Engines>>,
        model_outputs: Vec<ChatGenerationOutput>,
        mlx_memory_telemetry: Option<MlxMemoryTelemetry>,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        if model_outputs.is_empty() {
            return Ok(());
        }

        for model_output in &model_outputs {
            if let ChatGenerationOutput::ToolCall {
                tool_call_index, ..
            } = model_output
            {
                if *tool_call_index != active_generation.next_tool_call_index {
                    return Err(WorkerRuntimeError::InferenceEngineGenerationFailed {
                        reason: "structured chat tool-call indexes were not contiguous".to_owned(),
                    });
                }
                active_generation.next_tool_call_index = active_generation
                    .next_tool_call_index
                    .checked_add(1)
                    .ok_or_else(|| WorkerRuntimeError::InferenceEngineGenerationFailed {
                        reason: "structured chat tool-call sequence overflowed".to_owned(),
                    })?;
                active_generation.has_emitted_tool_call = true;
            }
        }

        let output_count = u16::try_from(model_outputs.len()).map_err(|_| {
            WorkerRuntimeError::InferenceEngineGenerationFailed {
                reason: "batched output count exceeds the u16 range".to_owned(),
            }
        })?;
        let (mlx_memory_snapshot, expert_residency) = mlx_memory_telemetry
            .map(|mlx_memory_telemetry| {
                let (mlx_memory_snapshot, expert_residency) = worker_memory_observation(
                    MlxMemorySnapshotSource::DecodeSubmitted,
                    mlx_memory_telemetry,
                );
                (Some(mlx_memory_snapshot), expert_residency)
            })
            .unwrap_or((None, None));
        event_writer
            .send_event(&WorkerEvent::Output {
                request_id: active_generation.request_id,
                sequence_number: active_generation.next_sequence_number,
                generated_token_count: active_generation.generated_token_count,
                outputs: model_outputs,
                mlx_memory_snapshot,
                expert_residency,
            })
            .await?;
        active_generation.next_sequence_number = active_generation
            .next_sequence_number
            .checked_add(output_count)
            .ok_or_else(|| WorkerRuntimeError::InferenceEngineGenerationFailed {
                reason: "generation output sequence overflowed".to_owned(),
            })?;
        Ok(())
    }

    pub(crate) async fn cancel_active_engine_request(
        &mut self,
        request_id: RequestId,
    ) -> Result<GenerationFinalization, WorkerRuntimeError> {
        let Some(LoadedRuntime::Autoregressive(loaded_model)) = self.loaded_runtime.as_mut() else {
            return Err(WorkerRuntimeError::InferenceEngineGenerationFailed {
                reason: "cancellation was requested before a model was loaded".to_owned(),
            });
        };
        loaded_model
            .engine
            .cancel_generation(request_id)
            .await
            .map_err(engine_generation_error)
    }

    pub(crate) async fn emit_generation_finalization<WriteTransport>(
        &mut self,
        active_generation: &mut ActiveEngineGeneration<RequestOutputOf<Engines>>,
        generation_finalization: GenerationFinalization,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        // Kept before the reportable-state check: a reply can draft or update
        // retained parallel-slot sessions on an engine that reports no memory
        // or residency facts.
        active_generation.drafting_statistics = generation_finalization.drafting_statistics();
        if let Some(updated_status) = generation_finalization.parallel_slots_status().cloned() {
            self.parallel_slots_status = Some(updated_status.clone());
            event_writer
                .send_event(&WorkerEvent::ParallelSlotsChanged {
                    parallel_slots: updated_status,
                })
                .await?;
        }
        if !generation_finalization.has_reportable_state() {
            return Ok(());
        }
        self.write_generation_finalization_events(
            active_generation,
            generation_finalization,
            event_writer,
        )
        .await
    }

    /// Writes the final residency event and, when the engine measured a
    /// streaming session, the expert-streaming stats for this request.
    /// Token totals are request-scoped here; the daemon accumulates them
    /// across events so the worker session counters stay purely expert-routing
    /// facts.
    async fn write_generation_finalization_events<WriteTransport>(
        &self,
        active_generation: &mut ActiveEngineGeneration<RequestOutputOf<Engines>>,
        generation_finalization: GenerationFinalization,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        let expert_memory_mode = generation_finalization.expert_memory_mode();
        let mlx_memory_snapshot = generation_finalization
            .mlx_memory_telemetry()
            .map(finalized_worker_memory_snapshot);
        let expert_residency = generation_finalization
            .expert_residency_telemetry()
            .map(worker_expert_residency_snapshot);
        let logged_active_memory_bytes = mlx_memory_snapshot
            .as_ref()
            .map(active_memory_bytes_of_worker_snapshot);
        tracing::info!(
            request_id = active_generation.request_id.value(),
            expert_memory_mode = ?expert_memory_mode,
            mlx_active_memory_bytes = ?logged_active_memory_bytes,
            "emitting final generation residency and MLX memory telemetry"
        );
        event_writer
            .send_event(&WorkerEvent::GenerationFinalized {
                request_id: active_generation.request_id,
                expert_memory_mode,
                mlx_memory_snapshot,
                expert_residency,
            })
            .await?;
        active_generation.last_reported_expert_memory_mode = expert_memory_mode;
        if let Some(expert_streaming_stats) = generation_finalization.expert_streaming_stats() {
            let mut worker_expert_streaming_stats =
                worker_expert_streaming_stats(expert_streaming_stats);
            worker_expert_streaming_stats.prompt_token_count =
                u64::from(active_generation.prompt_token_count);
            worker_expert_streaming_stats.generated_token_count =
                u64::from(active_generation.generated_token_count);
            event_writer
                .send_event(&WorkerEvent::ExpertStreamingStats {
                    stats: worker_expert_streaming_stats,
                })
                .await?;
        }
        Ok(())
    }

    pub(crate) async fn send_generation_progress<WriteTransport>(
        &self,
        active_generation: &ActiveEngineGeneration<RequestOutputOf<Engines>>,
        mlx_memory_telemetry: Option<MlxMemoryTelemetry>,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        let elapsed_millis = active_generation
            .generation_started_at
            .map_or(0, |generation_started_at| {
                generation_started_at.elapsed().as_millis() as u64
            });
        let (mlx_memory_snapshot, expert_residency) = mlx_memory_telemetry
            .map(|mlx_memory_telemetry| {
                let (mlx_memory_snapshot, expert_residency) = worker_memory_observation(
                    MlxMemorySnapshotSource::DecodeSubmitted,
                    mlx_memory_telemetry,
                );
                (Some(mlx_memory_snapshot), expert_residency)
            })
            .unwrap_or((None, None));
        event_writer
            .send_event(&WorkerEvent::GenerationProgress {
                request_id: active_generation.request_id,
                generated_token_count: active_generation.generated_token_count,
                maximum_output_tokens: active_generation.reported_maximum_output_tokens,
                elapsed_millis,
                mlx_memory_snapshot,
                expert_residency,
            })
            .await?;
        Ok(())
    }

    pub(crate) async fn finish_generation<WriteTransport>(
        &mut self,
        mut active_generation: ActiveEngineGeneration<RequestOutputOf<Engines>>,
        completion_reason: ChatGenerationCompletionReason,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<Option<ActiveEngineGeneration<RequestOutputOf<Engines>>>, WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        let Some(LoadedRuntime::Autoregressive(loaded_model)) = self.loaded_runtime.as_mut() else {
            return Err(WorkerRuntimeError::InferenceEngineGenerationFailed {
                reason: "generation completed after the loaded model was removed".to_owned(),
            });
        };
        let final_outputs = loaded_model
            .processor
            .finish_request_output(&mut active_generation.request_output);
        let final_outputs = match final_outputs {
            Ok(final_outputs) => final_outputs,
            Err(ModelGenerationOutputError::MalformedOutput { diagnostic }) => {
                log_malformed_model_output(
                    &active_generation,
                    &diagnostic,
                    "malformed model output while finishing generation",
                );
                self.fail_malformed_generation(&mut active_generation, event_writer)
                    .await?;
                return Ok(None);
            }
            Err(ModelGenerationOutputError::Fatal { reason }) => {
                return Err(WorkerRuntimeError::InferenceEngineGenerationFailed { reason });
            }
        };
        self.emit_model_outputs(&mut active_generation, final_outputs, None, event_writer)
            .await?;
        self.finalize_engine_request_if_needed(&mut active_generation, event_writer)
            .await?;
        let final_reason = if active_generation.has_emitted_tool_call {
            ChatGenerationCompletionReason::ToolCalls
        } else {
            completion_reason
        };
        self.send_completion(&active_generation, final_reason, event_writer)
            .await?;
        Ok(None)
    }

    async fn finalize_engine_request_if_needed<WriteTransport>(
        &mut self,
        active_generation: &mut ActiveEngineGeneration<RequestOutputOf<Engines>>,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        if !active_generation.engine_has_finalized_generation {
            let generation_finalization = self
                .cancel_active_engine_request(active_generation.request_id)
                .await?;
            self.emit_generation_finalization(
                active_generation,
                generation_finalization,
                event_writer,
            )
            .await?;
        }
        Ok(())
    }

    pub(crate) async fn fail_malformed_generation<WriteTransport>(
        &mut self,
        active_generation: &mut ActiveEngineGeneration<RequestOutputOf<Engines>>,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        self.finalize_engine_request_if_needed(active_generation, event_writer)
            .await?;
        event_writer
            .send_event(&WorkerEvent::Failed {
                request_id: active_generation.request_id,
                reason: ChatGenerationFailureReason::MalformedModelOutput,
            })
            .await?;
        Ok(())
    }

    pub(crate) async fn send_invalid_request_failure<WriteTransport>(
        request_id: RequestId,
        reason: String,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        event_writer
            .send_event(&WorkerEvent::Failed {
                request_id,
                reason: ChatGenerationFailureReason::invalid_request(reason),
            })
            .await?;
        Ok(())
    }

    pub(crate) async fn send_completion<WriteTransport>(
        &self,
        active_generation: &ActiveEngineGeneration<RequestOutputOf<Engines>>,
        completion_reason: ChatGenerationCompletionReason,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        for reply_report in reply_reports(active_generation).into_iter().flatten() {
            event_writer.send_event(&reply_report).await?;
        }
        event_writer
            .send_event(&WorkerEvent::Completed {
                request_id: active_generation.request_id,
                prompt_token_count: active_generation.prompt_token_count,
                generated_token_count: active_generation.generated_token_count,
                reasoning_token_count: active_generation.reasoning_token_count,
                astro_ssd_prompt_cache_restored_token_count: active_generation
                    .astro_ssd_prompt_cache_restored_token_count,
                astro_ssd_prompt_cache_diagnostics: active_generation
                    .astro_ssd_prompt_cache_diagnostics
                    .clone(),
                reason: completion_reason,
            })
            .await?;
        self.emit_astro_ssd_prompt_cache_stats(event_writer).await?;
        Ok(())
    }

    /// Emits a `WorkerEvent::AstroSsdPromptCacheStats` event when the engine
    /// has an open `astro_ssd_prompt_cache`. Silently skips when the engine returns
    /// `None` (no `astro_ssd_prompt_cache` open) or when collection fails.
    /// The last events of a model load. The engine statuses (Neural Engine
    /// prefill, drafter, custom kernels) come after the runtime configuration
    /// because the daemon clears them when it completes a swap, which happens
    /// on that configuration.
    pub(crate) async fn emit_astro_ssd_prompt_cache_stats_then_engine_statuses<WriteTransport>(
        &mut self,
        event_writer: &mut ProtocolWriter<WriteTransport>,
        engine_status_events: &[WorkerEvent],
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        self.emit_astro_ssd_prompt_cache_stats(event_writer).await?;
        self.is_neural_engine_preparation_running = false;
        self.is_neural_engine_vision_prewarm_running = false;
        for engine_status_event in engine_status_events {
            if matches!(
                engine_status_event,
                WorkerEvent::NeuralEnginePrefillChanged {
                    neural_engine_prefill: NeuralEnginePrefillStatus::Preparing { .. },
                }
            ) {
                self.is_neural_engine_preparation_running = true;
            }
            if let WorkerEvent::NeuralEngineVisionChanged {
                neural_engine_vision,
            } = engine_status_event
                && (neural_engine_vision.loaded_bucket_count as usize)
                    < neural_engine_vision.patch_buckets.len()
            {
                self.is_neural_engine_vision_prewarm_running = true;
            }
            event_writer.send_event(engine_status_event).await?;
        }
        Ok(())
    }

    pub(crate) async fn emit_astro_ssd_prompt_cache_stats<WriteTransport>(
        &self,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        // A disabled `astro_ssd_prompt_cache` is an ownership cut at worker startup,
        // not merely an engine that happens to report no entries. Avoid even
        // crossing the engine command channel for `astro_ssd_prompt_cache` statistics so disabled
        // requests perform no `astro_ssd_prompt_cache` collection or event work.
        if self
            .worker_runtime_feature_configuration
            .as_ref()
            .is_some_and(|configuration| !configuration.astro_ssd_prompt_cache_enabled)
        {
            return Ok(());
        }
        let Some(LoadedRuntime::Autoregressive(loaded_model)) = self.loaded_runtime.as_ref() else {
            return Ok(());
        };
        match loaded_model
            .engine
            .collect_astro_ssd_prompt_cache_stats()
            .await
        {
            Ok(Some(astro_ssd_prompt_cache_stats_event)) => {
                event_writer
                    .send_event(&astro_ssd_prompt_cache_stats_event)
                    .await?;
            }
            Ok(None) => {}
            Err(collection_error) => {
                tracing::warn!(
                    "persistent astro-ssd-prompt-cache stats collection failed: {collection_error}"
                );
            }
        }
        Ok(())
    }

    pub(crate) async fn emit_mlx_memory_sample<WriteTransport>(
        &self,
        mlx_memory_snapshot_source: MlxMemorySnapshotSource,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        let mlx_memory_observation = match self.loaded_runtime.as_ref() {
            Some(LoadedRuntime::Autoregressive(loaded_model)) => loaded_model
                .engine
                .collect_mlx_memory_telemetry()
                .await
                .map_err(engine_generation_error)?
                .map(|mlx_memory_telemetry| {
                    worker_memory_observation(mlx_memory_snapshot_source, mlx_memory_telemetry)
                }),
            Some(LoadedRuntime::Image(image_engine)) => image_engine
                .collect_mlx_memory_telemetry()
                .map(|mlx_memory_telemetry| {
                    worker_memory_observation(mlx_memory_snapshot_source, mlx_memory_telemetry)
                }),
            Some(
                forward_pass_runtime @ (LoadedRuntime::Embeddings(_)
                | LoadedRuntime::Decisions(_)
                | LoadedRuntime::Speech(_)
                | LoadedRuntime::Transcription(_)),
            ) => crate::engine_backed_worker::forward_pass_memory::forward_pass_engine_memory_telemetry::<Engines>(
                forward_pass_runtime,
            )
            .map(|mlx_memory_telemetry| {
                worker_memory_observation(mlx_memory_snapshot_source, mlx_memory_telemetry)
            }),
            None => None,
        };
        let Some((mlx_memory_snapshot, expert_residency)) = mlx_memory_observation else {
            return Ok(());
        };
        event_writer
            .send_event(&WorkerEvent::MlxMemorySample {
                mlx_memory_snapshot: Some(mlx_memory_snapshot),
                expert_residency,
            })
            .await?;
        Ok(())
    }
}

/// Pairs one measurement with the expert ownership observed at the same instant,
/// so the public status never reconciles figures from different moments.
fn worker_memory_observation(
    mlx_memory_snapshot_source: MlxMemorySnapshotSource,
    mlx_memory_telemetry: MlxMemoryTelemetry,
) -> (
    ipc_protocol::WorkerMlxMemorySnapshot,
    Option<ipc_protocol::WorkerExpertResidencySnapshot>,
) {
    let expert_residency = mlx_memory_telemetry
        .expert_residency_telemetry()
        .map(worker_expert_residency_snapshot);
    (
        worker_memory_snapshot(mlx_memory_snapshot_source, mlx_memory_telemetry),
        expert_residency,
    )
}

fn finalized_worker_memory_snapshot(
    mlx_memory_telemetry: MlxMemoryTelemetry,
) -> WorkerMlxMemorySnapshot {
    worker_memory_snapshot(MlxMemorySnapshotSource::Finalized, mlx_memory_telemetry)
}

fn active_memory_bytes_of_worker_snapshot(snapshot: &WorkerMlxMemorySnapshot) -> u64 {
    snapshot.active_memory_bytes
}

/// Converts engine-owned residency telemetry into the public worker snapshot.
pub(in crate::engine_backed_worker) fn worker_expert_residency_snapshot(
    expert_residency: crate::inference_engine::contract::ExpertResidencyTelemetry,
) -> ipc_protocol::WorkerExpertResidencySnapshot {
    ipc_protocol::WorkerExpertResidencySnapshot {
        total_layer_count: expert_residency.total_layer_count,
        resident_expert_count: expert_residency.resident_expert_count,
        resident_expert_payload_bytes: expert_residency.resident_expert_payload_bytes,
        complete_expert_payload_byte_count: expert_residency.complete_expert_payload_byte_count,
        expert_capacity: expert_residency.expert_capacity,
        layer_seating: expert_residency.layer_seating,
        dense_layers: expert_residency.dense_layers,
    }
}

/// Converts the engine-contract session stats into the IPC event payload.
/// Pure field mapping: no derived values, so the daemon receives exactly what
/// the worker measured.
pub(in crate::engine_backed_worker) fn worker_expert_streaming_stats(
    expert_streaming_stats: &crate::inference_engine::contract::ExpertStreamingStats,
) -> ipc_protocol::WorkerExpertStreamingStats {
    ipc_protocol::WorkerExpertStreamingStats {
        model_id: expert_streaming_stats.model_id.clone(),
        expert_memory_mode: expert_streaming_stats.expert_memory_mode,
        expert_residency: ipc_protocol::WorkerExpertResidencySnapshot {
            total_layer_count: expert_streaming_stats.total_layer_count,
            resident_expert_count: expert_streaming_stats.resident_expert_count,
            resident_expert_payload_bytes: expert_streaming_stats.resident_expert_payload_bytes,
            complete_expert_payload_byte_count: expert_streaming_stats
                .complete_expert_payload_byte_count,
            expert_capacity: expert_streaming_stats.expert_capacity,
            // Session totals stay end-of-reply. The live layer map rides the
            // residency sample, which already carries the seating counts.
            layer_seating: ipc_protocol::ExpertLayerSeatingCounts::default(),
            // Only a sparse model's pager reports session stats.
            dense_layers: None,
        },
        layer_topology: expert_streaming_stats
            .layer_topology
            .iter()
            .map(worker_expert_layer_topology)
            .collect(),
        retained_route_assignment_count: expert_streaming_stats.retained_route_assignment_count,
        storage_route_assignment_count: expert_streaming_stats.storage_route_assignment_count,
        hot_route_fully_covered_layer_token_count: expert_streaming_stats
            .hot_route_fully_covered_layer_token_count,
        hot_route_partially_covered_layer_token_count: expert_streaming_stats
            .hot_route_partially_covered_layer_token_count,
        hot_route_missed_layer_token_count: expert_streaming_stats
            .hot_route_missed_layer_token_count,
        expert_source_read_call_count: expert_streaming_stats.expert_source_read_call_count,
        expert_source_read_byte_count: expert_streaming_stats.expert_source_read_byte_count,
        expert_source_read_elapsed_nanoseconds: expert_streaming_stats
            .expert_source_read_elapsed_nanoseconds,
        prefill_source_read_elapsed_nanoseconds: expert_streaming_stats
            .prefill_source_read_elapsed_nanoseconds,
        decode_source_read_elapsed_nanoseconds: expert_streaming_stats
            .decode_source_read_elapsed_nanoseconds,
        expert_source_physical_disk_read_bytes: expert_streaming_stats
            .expert_source_physical_disk_read_bytes,
        avoided_complete_layer_source_bytes: expert_streaming_stats
            .avoided_complete_layer_source_bytes,
        mandatory_prefill_source_bytes: expert_streaming_stats.mandatory_prefill_source_bytes,
        mandatory_decode_source_bytes: expert_streaming_stats.mandatory_decode_source_bytes,
        prompt_token_count: expert_streaming_stats.prompt_token_count,
        generated_token_count: expert_streaming_stats.generated_token_count,
        last_reply_memory_record: expert_streaming_stats.last_reply_memory_record.clone(),
    }
}

/// Converts one layer's topology row into the IPC payload.
fn worker_expert_layer_topology(
    layer_topology: &crate::inference_engine::contract::ExpertLayerTopology,
) -> ipc_protocol::WorkerExpertLayerTopology {
    ipc_protocol::WorkerExpertLayerTopology {
        layer_index: layer_topology.layer_index,
        retained_expert_ids: layer_topology.retained_expert_ids.clone(),
        retained_payload_bytes: layer_topology.retained_payload_bytes,
        is_complete_layer: layer_topology.is_complete_layer,
        covered_demand: layer_topology.covered_demand,
    }
}

/// What an engine observed after returning a finished request's memory, as
/// the snapshot its finalization event publishes: the state the next request
/// starts from.
pub(crate) fn finalized_memory_snapshot(
    post_cleanup_memory_telemetry: Option<MlxMemoryTelemetry>,
) -> Option<WorkerMlxMemorySnapshot> {
    let mlx_memory_telemetry = post_cleanup_memory_telemetry?;
    Some(worker_memory_snapshot(
        MlxMemorySnapshotSource::Finalized,
        mlx_memory_telemetry,
    ))
}

pub(crate) fn worker_memory_snapshot(
    mlx_memory_snapshot_source: MlxMemorySnapshotSource,
    mlx_memory_telemetry: MlxMemoryTelemetry,
) -> WorkerMlxMemorySnapshot {
    let mlx_active_memory_breakdown = mlx_memory_telemetry.active_memory_breakdown;
    WorkerMlxMemorySnapshot {
        source: mlx_memory_snapshot_source,
        active_memory_bytes: mlx_memory_telemetry.active_memory_bytes,
        mlx_buffer_cache_bytes: mlx_memory_telemetry.mlx_buffer_cache_bytes,
        peak_memory_bytes: mlx_memory_telemetry.peak_memory_bytes,
        expert_payload_bytes: mlx_active_memory_breakdown.expert_payload_bytes,
        model_core_payload_bytes: mlx_active_memory_breakdown.model_core_payload_bytes,
        context_state_payload_bytes: mlx_active_memory_breakdown.context_state_payload_bytes,
        memory_ceiling_utilization: mlx_memory_telemetry.memory_ceiling_utilization.map(
            |utilization| ipc_protocol::WorkerMemoryCeilingUtilizationSnapshot {
                unused_headroom_bytes: utilization.unused_headroom_bytes,
                reserved_model_core_slack_bytes: utilization.reserved_model_core_slack_bytes,
                reserved_context_growth_bytes: utilization.reserved_context_growth_bytes,
                reserved_activation_and_workspace_bytes: utilization
                    .reserved_activation_and_workspace_bytes,
                unseated_expert_entitlement_bytes: utilization.unseated_expert_entitlement_bytes,
                unneeded_headroom_bytes: utilization.unneeded_headroom_bytes,
                reserved_system_wired_ceiling_bytes: utilization
                    .reserved_system_wired_ceiling_bytes,
                reserved_mlx_buffer_cache_bytes: utilization.reserved_mlx_buffer_cache_bytes,
                reserved_neural_engine_wired_bytes: utilization.reserved_neural_engine_wired_bytes,
                unexplained_headroom_bytes: utilization.unexplained_headroom_bytes,
                owner_overrun_bytes: utilization.owner_overrun_bytes,
            },
        ),
        memory_ledger: mlx_memory_telemetry.memory_ledger_reading.map(
            crate::engine_backed_worker::memory_ledger_snapshot::worker_memory_ledger_snapshot,
        ),
    }
}

/// Logs a structured malformed-output diagnostic for the active generation.
pub(in crate::engine_backed_worker) fn log_malformed_model_output<RequestOutput>(
    active_generation: &ActiveEngineGeneration<RequestOutput>,
    diagnostic: &crate::model_generation_processor::MalformedModelOutputDiagnostic,
    context_message: &'static str,
) {
    let diagnostic_json = serde_json::to_string(diagnostic).unwrap_or_else(|serialization_error| {
        format!(
            r#"{{"diagnostic_serialization_error":"{}"}}"#,
            serialization_error
        )
    });
    tracing::warn!(
        request_id = active_generation.request_id.value(),
        generated_token_count = active_generation.generated_token_count,
        diagnostic_json = %diagnostic_json,
        "{context_message}"
    );
}

#[cfg(test)]
#[path = "output_tests.rs"]
mod tests;

/// The reports a reply sends just before its completion, each only when it
/// has something to say: the prompt work it reused and what drafting did.
fn reply_reports<RequestOutput>(
    active_generation: &ActiveEngineGeneration<RequestOutput>,
) -> [Option<WorkerEvent>; 2] {
    let prompt_work_reuse_report = (active_generation
        .prompt_work_reuse
        .target_eligible_token_count
        > 0)
    .then_some(WorkerEvent::PromptWorkReuse {
        request_id: active_generation.request_id,
        prompt_work_reuse: active_generation.prompt_work_reuse,
    });
    let drafting_report =
        active_generation
            .drafting_statistics
            .map(|drafting| WorkerEvent::DraftingReport {
                request_id: active_generation.request_id,
                drafting,
            });
    [prompt_work_reuse_report, drafting_report]
}
