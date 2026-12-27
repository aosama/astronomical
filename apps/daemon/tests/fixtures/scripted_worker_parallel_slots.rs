use std::error::Error;

use ipc_protocol::{
    ChatGenerationCommand, ChatGenerationCompletionReason, ChatGenerationOutput,
    ParallelSlotsStatus, ProtocolWriter, RequestId, WorkerChunkingConfiguration, WorkerEvent,
    WorkerLoadedAutoregressiveModelRuntimeConfiguration, WorkerLoadedModelRuntimeConfiguration,
    WorkerRuntimeFeatureConfiguration, WorkerStartupConfiguration,
};

use crate::scripted_worker_chat::send_completion;

pub(crate) struct ParallelSlotsFixtureState {
    admitted_slots: u8,
    held_request_ids: Vec<RequestId>,
}

impl ParallelSlotsFixtureState {
    pub(crate) const fn new() -> Self {
        Self {
            admitted_slots: 1,
            held_request_ids: Vec::new(),
        }
    }

    pub(crate) async fn apply_startup_parallel_slots(
        &mut self,
        startup_configuration: WorkerStartupConfiguration,
        ready_model_id: &str,
        event_writer: &mut ProtocolWriter<tokio::io::Stdout>,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        let Some(admitted_slots) = startup_configuration
            .parallel_slots
            .filter(|slots| *slots >= 2)
        else {
            return Ok(());
        };
        event_writer
            .send_event(&WorkerEvent::RuntimeFeatureConfigurationApplied {
                worker_runtime_feature_configuration: WorkerRuntimeFeatureConfiguration {
                    configuration_generation: startup_configuration.configuration_generation,
                    astro_ssd_prompt_cache_enabled: startup_configuration
                        .astro_ssd_prompt_cache_enabled,
                    astro_ssd_prompt_cache_maximum_size_bytes: startup_configuration
                        .global_astro_ssd_prompt_cache_maximum_size_bytes,
                    loaded_model: Some(WorkerLoadedModelRuntimeConfiguration::Autoregressive(
                        WorkerLoadedAutoregressiveModelRuntimeConfiguration {
                            model_id: ready_model_id.to_owned(),
                            maximum_context_tokens: 262_144,
                            maximum_output_tokens: 20_480,
                            chunking: serde_json::from_str::<WorkerChunkingConfiguration>(
                                r#"{"prompt_processing_chunk_size_tokens":256,"fixed_ssd_streaming_prompt_processing_chunk_size_tokens":2048,"full_attention_key_value_growth_tokens":256,"prefill_graph_submission_layer_interval":0,"experimental_ssd_paging_generation_graph_submission_layer_interval":3,"ssd_prompt_cache_block_tokens":null,"ssd_prompt_cache_common_prefix_stride_blocks":4}"#,
                            )?,
                        },
                    )),
                },
            })
            .await?;
        self.admitted_slots = admitted_slots;
        self.emit_status(event_writer).await
    }

    pub(crate) async fn try_handle_generation(
        &mut self,
        generation_command: &ChatGenerationCommand,
        event_writer: &mut ProtocolWriter<tokio::io::Stdout>,
    ) -> Result<bool, Box<dyn Error + Send + Sync>> {
        let directive = first_user_message_text(generation_command);
        match directive {
            Some("parallel:hold") => {
                self.hold_slot(generation_command.request_id, "slot-a-0", event_writer)
                    .await?;
                Ok(true)
            }
            Some("parallel:hold-for-cancel") => {
                self.hold_slot(generation_command.request_id, "slot-b-0", event_writer)
                    .await?;
                Ok(true)
            }
            Some("parallel:release") => {
                self.release_with_held_siblings(generation_command.request_id, event_writer)
                    .await?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    pub(crate) async fn try_handle_cancellation(
        &mut self,
        request_id: RequestId,
        event_writer: &mut ProtocolWriter<tokio::io::Stdout>,
    ) -> Result<bool, Box<dyn Error + Send + Sync>> {
        let Some(position) = self
            .held_request_ids
            .iter()
            .position(|held| *held == request_id)
        else {
            return Ok(false);
        };
        self.held_request_ids.remove(position);
        send_completion(
            request_id,
            2,
            1,
            ChatGenerationCompletionReason::Cancelled,
            event_writer,
        )
        .await?;
        let surviving_siblings = std::mem::take(&mut self.held_request_ids);
        for sibling_id in surviving_siblings {
            send_text_fragment(sibling_id, 1, 2, "sibling-survived", event_writer).await?;
            send_completion(
                sibling_id,
                2,
                2,
                ChatGenerationCompletionReason::EndOfSequence,
                event_writer,
            )
            .await?;
        }
        self.emit_status(event_writer).await?;
        Ok(true)
    }

    async fn hold_slot(
        &mut self,
        request_id: RequestId,
        fragment: &str,
        event_writer: &mut ProtocolWriter<tokio::io::Stdout>,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        self.held_request_ids.push(request_id);
        self.emit_status(event_writer).await?;
        send_text_fragment(request_id, 0, 1, fragment, event_writer).await
    }

    async fn release_with_held_siblings(
        &mut self,
        request_id: RequestId,
        event_writer: &mut ProtocolWriter<tokio::io::Stdout>,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        let siblings = std::mem::take(&mut self.held_request_ids);
        let active_slots = u8::try_from(siblings.len() + 1).unwrap_or(u8::MAX);
        self.emit_status_with_active(active_slots, event_writer)
            .await?;
        send_text_fragment(request_id, 0, 1, "slot-b-0", event_writer).await?;
        for sibling_id in &siblings {
            send_text_fragment(*sibling_id, 1, 2, "slot-a-1", event_writer).await?;
            send_completion(
                *sibling_id,
                2,
                2,
                ChatGenerationCompletionReason::EndOfSequence,
                event_writer,
            )
            .await?;
        }
        send_completion(
            request_id,
            2,
            1,
            ChatGenerationCompletionReason::EndOfSequence,
            event_writer,
        )
        .await?;
        self.emit_status(event_writer).await
    }

    async fn emit_status(
        &self,
        event_writer: &mut ProtocolWriter<tokio::io::Stdout>,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        let active_slots = u8::try_from(self.held_request_ids.len()).unwrap_or(u8::MAX);
        self.emit_status_with_active(active_slots, event_writer)
            .await
    }

    async fn emit_status_with_active(
        &self,
        active_slots: u8,
        event_writer: &mut ProtocolWriter<tokio::io::Stdout>,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        event_writer
            .send_event(&WorkerEvent::ParallelSlotsChanged {
                parallel_slots: ParallelSlotsStatus {
                    admitted_slots: self.admitted_slots,
                    requested_slots: Some(self.admitted_slots),
                    active_slots,
                    decoding_slots: active_slots,
                    prefilling_slots: 0,
                    retained_session_count: active_slots,
                    protected_slot_zero_tokens: None,
                    clamp_reason: None,
                },
            })
            .await?;
        Ok(())
    }
}

fn first_user_message_text(command: &ChatGenerationCommand) -> Option<&str> {
    command.messages.iter().find_map(|message| match message {
        ipc_protocol::ChatMessage::User { content, .. } => Some(content.as_str()),
        _ => None,
    })
}

async fn send_text_fragment(
    request_id: RequestId,
    sequence_number: u16,
    generated_token_count: u16,
    text: &str,
    event_writer: &mut ProtocolWriter<tokio::io::Stdout>,
) -> Result<(), Box<dyn Error + Send + Sync>> {
    event_writer
        .send_event(&WorkerEvent::Output {
            request_id,
            sequence_number,
            generated_token_count,
            outputs: vec![ChatGenerationOutput::Text {
                text: text.to_owned(),
            }],
            mlx_memory_snapshot: None,
            expert_residency: None,
        })
        .await?;
    Ok(())
}
