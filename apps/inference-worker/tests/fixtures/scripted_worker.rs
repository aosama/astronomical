use ipc_protocol::{
    ChatGenerationCompletionReason, ChatModelCapabilities, ProtocolReader, ProtocolWriter,
    WorkerCommand, WorkerEvent,
};

#[tokio::main]
async fn main() {
    let mut command_reader = ProtocolReader::new(tokio::io::stdin());
    let mut event_writer = ProtocolWriter::new(tokio::io::stdout());
    if event_writer
        .send_event(&WorkerEvent::Ready {
            model_id: "astronomical/scripted-worker".to_owned(),
            capabilities: ChatModelCapabilities {
                supports_reasoning: false,
                supports_tool_calls: false,
                has_vision: false,
                max_input_tokens: 241_664,
                max_output_tokens: 20_480,
                context_window: 262_144,
                reasoning_efforts: Vec::new(),
                default_reasoning_effort: None,
            }
            .into(),
        })
        .await
        .is_err()
    {
        return;
    }
    while let Ok(Some(worker_command)) = command_reader.next_command().await {
        let (request_id, reason) = match worker_command {
            WorkerCommand::InitializeWorker(_) => continue,
            WorkerCommand::Generate(generation_command)
            | WorkerCommand::CountChatTokens(generation_command) => (
                generation_command.request_id,
                ChatGenerationCompletionReason::EndOfSequence,
            ),
            WorkerCommand::GenerateImage(_) => continue,
            WorkerCommand::GenerateEmbeddings(_)
            | WorkerCommand::GenerateDecisions(_)
            | WorkerCommand::TrainDecisionModel(_)
            | WorkerCommand::GenerateSpeech(_)
            | WorkerCommand::TranscribeAudio(_) => continue,
            WorkerCommand::Cancel { request_id } => {
                (request_id, ChatGenerationCompletionReason::Cancelled)
            }
            WorkerCommand::SwapModel { .. } => continue,
            WorkerCommand::SampleMlxMemory => continue,
            WorkerCommand::UpdateMlxMemoryLimit { .. }
            | WorkerCommand::ClearAstroSsdPromptCache { .. }
            | WorkerCommand::WarmZeroGpuModels { .. }
            | WorkerCommand::NgramDatabase { .. } => {
                continue;
            }
        };
        if event_writer
            .send_event(&WorkerEvent::Completed {
                request_id,
                prompt_token_count: 1,
                generated_token_count: 0,
                reasoning_token_count: 0,
                astro_ssd_prompt_cache_restored_token_count: 0,
                astro_ssd_prompt_cache_diagnostics: None,
                reason,
            })
            .await
            .is_err()
        {
            return;
        }
    }
}
