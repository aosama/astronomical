//! Multi-slot autoregressive serving scheduler, cooperative chunked-prefill /
//! decode interleaving, and per-slot cancellation inside `EngineBackedWorker`
//! (#3093).

use ipc_protocol::{
    ChatGenerationCompletionReason, ChatGenerationFailureReason, ProtocolReader, ProtocolWriter,
    RequestId, WorkerCommand, WorkerEvent,
};
use memory_policy::parallel_slots::{
    MultiSlotScheduler, ScheduledSlot, SlotPhase, SlotScheduleDecision,
};
use tokio::io::{AsyncRead, AsyncWrite};

use crate::engine_backed_worker::EngineBackedWorker;
use crate::engine_backed_worker::support::{
    ActiveEngineGeneration, ActiveWorkerRequest, WorkerRuntimeError,
};
use crate::engine_backed_worker::worker_engines::{RequestOutputOf, WorkerEngines};

/// Active autoregressive chat requests (`1..=8` slots) scheduled cooperatively
/// inside the inference worker.
pub(crate) struct ActiveAutoregressiveSlots<RequestOutput> {
    slots: Vec<ActiveEngineGeneration<RequestOutput>>,
    scheduler: MultiSlotScheduler,
}

impl<RequestOutput> ActiveAutoregressiveSlots<RequestOutput> {
    pub(crate) fn solo(generation: ActiveEngineGeneration<RequestOutput>) -> Self {
        Self {
            slots: vec![generation],
            scheduler: MultiSlotScheduler::default(),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    pub(crate) fn active_slot_count(&self) -> usize {
        self.slots.len()
    }

    pub(crate) fn contains_request_id(&self, request_id: RequestId) -> bool {
        self.slots.iter().any(|slot| slot.request_id == request_id)
    }

    pub(crate) fn add_slot(&mut self, generation: ActiveEngineGeneration<RequestOutput>) {
        self.slots.push(generation);
    }

    pub(crate) fn take_by_request_id(
        &mut self,
        request_id: RequestId,
    ) -> Option<ActiveEngineGeneration<RequestOutput>> {
        let index = self
            .slots
            .iter()
            .position(|slot| slot.request_id == request_id)?;
        self.scheduler.forget_slot(request_id.value());
        Some(self.slots.remove(index))
    }

    /// Returns `(active_slots, decoding_slots, prefilling_slots)`.
    pub(crate) fn live_counts(&self) -> (u8, u8, u8) {
        let prefilling = self
            .slots
            .iter()
            .filter(|slot| is_slot_prefilling(slot))
            .count();
        let active = self.slots.len();
        let decoding = active.saturating_sub(prefilling);
        (
            u8::try_from(active).unwrap_or(u8::MAX),
            u8::try_from(decoding).unwrap_or(u8::MAX),
            u8::try_from(prefilling).unwrap_or(u8::MAX),
        )
    }

    /// Picks the next slot to advance and detaches it from `slots`.
    ///
    /// A slot currently mid-layer in a streamed layer-at-a-time prefill chunk
    /// finishes that chunk before yielding so shared layer-major state never
    /// interleaves mid-layer.
    pub(crate) fn pick_next_slot(
        &mut self,
    ) -> Option<(
        ActiveEngineGeneration<RequestOutput>,
        Option<SlotScheduleDecision>,
    )> {
        if let Some(mid_chunk_index) = self
            .slots
            .iter()
            .position(|slot| slot.is_mid_layer_prefill_chunk)
        {
            return Some((self.slots.remove(mid_chunk_index), None));
        }
        let snapshots: Vec<ScheduledSlot> = self.slots.iter().map(slot_snapshot).collect();
        let decision = self.scheduler.pick_next_slot(&snapshots)?;
        let selected_index = self
            .slots
            .iter()
            .position(|slot| slot.request_id.value() == decision.slot_id)?;
        Some((self.slots.remove(selected_index), Some(decision)))
    }
}

fn is_slot_prefilling<RequestOutput>(slot: &ActiveEngineGeneration<RequestOutput>) -> bool {
    slot.generation_started_at.is_none()
        && slot.required_prompt_processing_token_count > 1
        && slot.prefill_processed_tokens < slot.required_prompt_processing_token_count
}

fn slot_snapshot<RequestOutput>(slot: &ActiveEngineGeneration<RequestOutput>) -> ScheduledSlot {
    let phase = if is_slot_prefilling(slot) {
        let remaining_prompt_tokens = slot
            .required_prompt_processing_token_count
            .saturating_sub(slot.prefill_processed_tokens);
        SlotPhase::Prefilling {
            remaining_prompt_tokens,
            total_prompt_tokens: slot.required_prompt_processing_token_count,
        }
    } else {
        SlotPhase::Decoding
    };
    ScheduledSlot {
        slot_id: slot.request_id.value(),
        phase,
    }
}

impl<Engines: WorkerEngines> EngineBackedWorker<Engines> {
    pub(in crate::engine_backed_worker) fn admitted_parallel_slots(&self) -> usize {
        usize::from(
            self.parallel_slots_status
                .as_ref()
                .map_or(1, |status| status.admitted_slots.max(1)),
        )
    }

    pub(in crate::engine_backed_worker) async fn sync_active_slots_status<WriteTransport>(
        &mut self,
        active_slots: &ActiveAutoregressiveSlots<RequestOutputOf<Engines>>,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        let (active, decoding, prefilling) = active_slots.live_counts();
        self.emit_live_parallel_slots_status(active, decoding, prefilling, event_writer)
            .await
    }

    pub(in crate::engine_backed_worker) async fn emit_live_parallel_slots_status<WriteTransport>(
        &mut self,
        active_slots: u8,
        decoding_slots: u8,
        prefilling_slots: u8,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        let Some(status) = self.parallel_slots_status.as_mut() else {
            return Ok(());
        };
        if status.active_slots == active_slots
            && status.decoding_slots == decoding_slots
            && status.prefilling_slots == prefilling_slots
        {
            return Ok(());
        }
        status.active_slots = active_slots;
        status.decoding_slots = decoding_slots;
        status.prefilling_slots = prefilling_slots;
        event_writer
            .send_event(&WorkerEvent::ParallelSlotsChanged {
                parallel_slots: status.clone(),
            })
            .await?;
        Ok(())
    }

    /// Runs one tick of multi-slot autoregressive serving: processes an
    /// arriving worker command (including concurrent `Generate` admission and
    /// per-slot `Cancel`) or advances the next cooperatively scheduled slot.
    pub(in crate::engine_backed_worker) async fn serve_active_autoregressive_slots<
        ReadTransport,
        WriteTransport,
    >(
        &mut self,
        mut active_slots: Box<ActiveAutoregressiveSlots<RequestOutputOf<Engines>>>,
        command_reader: &mut ProtocolReader<ReadTransport>,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<Option<ActiveWorkerRequest<RequestOutputOf<Engines>>>, WorkerRuntimeError>
    where
        ReadTransport: AsyncRead + Unpin,
        WriteTransport: AsyncWrite + Unpin,
    {
        tokio::select! {
            biased;
            next_command = command_reader.next_command() => {
                let Some(worker_command) = next_command? else { return Ok(None); };
                self.dispatch_active_slot_command(
                    event_writer,
                    active_slots,
                    worker_command,
                )
                .await
            }
            () = tokio::task::yield_now() => {
                self.advance_next_scheduled_slot(&mut active_slots, event_writer).await?;
                self.sync_active_slots_status(&active_slots, event_writer).await?;
                if active_slots.is_empty() {
                    Ok(None)
                } else {
                    Ok(Some(ActiveWorkerRequest::Autoregressive(active_slots)))
                }
            }
        }
    }

    async fn dispatch_active_slot_command<WriteTransport: AsyncWrite + Unpin>(
        &mut self,
        event_writer: &mut ProtocolWriter<WriteTransport>,
        mut active_slots: Box<ActiveAutoregressiveSlots<RequestOutputOf<Engines>>>,
        worker_command: WorkerCommand,
    ) -> Result<Option<ActiveWorkerRequest<RequestOutputOf<Engines>>>, WorkerRuntimeError> {
        match worker_command {
            WorkerCommand::Cancel { request_id } => {
                self.cancel_matching_slot(event_writer, &mut active_slots, request_id)
                    .await?;
                if active_slots.is_empty() {
                    Ok(None)
                } else {
                    Ok(Some(ActiveWorkerRequest::Autoregressive(active_slots)))
                }
            }
            WorkerCommand::Generate(generation_command) => {
                self.admit_or_reject_concurrent_generation(
                    event_writer,
                    &mut active_slots,
                    generation_command,
                )
                .await?;
                Ok(Some(ActiveWorkerRequest::Autoregressive(active_slots)))
            }
            other_command => {
                self.handle_non_generate_active_slot_command(
                    event_writer,
                    active_slots.active_slot_count(),
                    other_command,
                )
                .await?;
                Ok(Some(ActiveWorkerRequest::Autoregressive(active_slots)))
            }
        }
    }

    async fn handle_non_generate_active_slot_command<WriteTransport: AsyncWrite + Unpin>(
        &mut self,
        event_writer: &mut ProtocolWriter<WriteTransport>,
        active_slot_count: usize,
        worker_command: WorkerCommand,
    ) -> Result<(), WorkerRuntimeError> {
        match worker_command {
            WorkerCommand::InitializeWorker(_) | WorkerCommand::SampleMlxMemory => Ok(()),
            WorkerCommand::CountChatTokens(count_command) => {
                event_writer
                    .send_event(&WorkerEvent::Failed {
                        request_id: count_command.request_id,
                        reason: ChatGenerationFailureReason::EngineBusy,
                    })
                    .await?;
                Ok(())
            }
            busy_command @ (WorkerCommand::GenerateImage(_)
            | WorkerCommand::GenerateEmbeddings(_)
            | WorkerCommand::GenerateDecisions(_)
            | WorkerCommand::TrainDecisionModel(_)
            | WorkerCommand::GenerateSpeech(_)
            | WorkerCommand::TranscribeAudio(_)) => {
                self.refuse_request_while_busy(busy_command, event_writer)
                    .await
            }
            WorkerCommand::UpdateMlxMemoryLimit {
                effective_mlx_memory_ceiling_bytes: ceiling_bytes,
                configuration_generation: generation,
            } => {
                self.update_mlx_memory_limit(ceiling_bytes, generation, event_writer)
                    .await
            }
            WorkerCommand::WarmZeroGpuModels { targets } => {
                self.enqueue_zero_gpu_warm_targets(targets);
                Ok(())
            }
            WorkerCommand::SwapModel { .. } | WorkerCommand::ClearAstroSsdPromptCache { .. } => {
                tracing::warn!(
                    active_slot_count,
                    "ignoring control command while autoregressive slots are active"
                );
                Ok(())
            }
            WorkerCommand::NgramDatabase { request_id, .. } => {
                event_writer
                    .send_event(&WorkerEvent::NgramDatabaseFailed {
                        request_id,
                        reason: "inference engine is busy serving active chat slots".to_owned(),
                    })
                    .await?;
                Ok(())
            }
            WorkerCommand::Generate(_) | WorkerCommand::Cancel { .. } => Ok(()),
        }
    }

    async fn admit_or_reject_concurrent_generation<WriteTransport: AsyncWrite + Unpin>(
        &mut self,
        event_writer: &mut ProtocolWriter<WriteTransport>,
        active_slots: &mut ActiveAutoregressiveSlots<RequestOutputOf<Engines>>,
        generation_command: ipc_protocol::ChatGenerationCommand,
    ) -> Result<(), WorkerRuntimeError> {
        let request_id = generation_command.request_id;
        if active_slots.active_slot_count() >= self.admitted_parallel_slots()
            || active_slots.contains_request_id(request_id)
        {
            event_writer
                .send_event(&WorkerEvent::Failed {
                    request_id,
                    reason: ChatGenerationFailureReason::EngineBusy,
                })
                .await?;
            return Ok(());
        }
        if let Some(started_slot) = self
            .start_generation(generation_command, event_writer)
            .await?
        {
            active_slots.add_slot(started_slot);
            self.sync_active_slots_status(active_slots, event_writer)
                .await?;
        }
        Ok(())
    }

    async fn cancel_matching_slot<WriteTransport: AsyncWrite + Unpin>(
        &mut self,
        event_writer: &mut ProtocolWriter<WriteTransport>,
        active_slots: &mut ActiveAutoregressiveSlots<RequestOutputOf<Engines>>,
        request_id: RequestId,
    ) -> Result<(), WorkerRuntimeError> {
        let Some(mut cancelled_slot) = active_slots.take_by_request_id(request_id) else {
            return Ok(());
        };
        let generation_finalization = self.cancel_active_engine_request(request_id).await?;
        self.emit_generation_finalization(
            &mut cancelled_slot,
            generation_finalization,
            event_writer,
        )
        .await?;
        self.send_completion(
            &cancelled_slot,
            ChatGenerationCompletionReason::Cancelled,
            event_writer,
        )
        .await?;
        self.sync_active_slots_status(active_slots, event_writer)
            .await?;
        Ok(())
    }

    async fn advance_next_scheduled_slot<WriteTransport>(
        &mut self,
        active_slots: &mut ActiveAutoregressiveSlots<RequestOutputOf<Engines>>,
        event_writer: &mut ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: AsyncWrite + Unpin,
    {
        let Some((selected_slot, schedule_decision)) = active_slots.pick_next_slot() else {
            return Ok(());
        };
        if let Some(decision) = schedule_decision
            && let Some(preempted_slot_id) = decision.preempted_prefill_slot_id
        {
            tracing::info!(
                preempting_request_id = decision.slot_id,
                preempted_request_id = preempted_slot_id,
                "cooperatively yielded long prefill at chunk boundary for shorter prompt"
            );
        }
        let selected_request_id = selected_slot.request_id;
        match self.advance_generation(selected_slot, event_writer).await? {
            Some(continuing_slot) => active_slots.add_slot(continuing_slot),
            None => active_slots
                .scheduler
                .forget_slot(selected_request_id.value()),
        }
        Ok(())
    }
}
