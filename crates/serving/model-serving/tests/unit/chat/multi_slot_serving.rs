//! Component tests for multi-slot concurrent serving, chunked-prefill decode
//! interleaving, per-slot cancellation, and overflow refusal inside
//! `EngineBackedWorker` (#3093).

use std::collections::{HashMap, VecDeque};

use ipc_protocol::{
    ChatGenerationCommand, ChatGenerationCompletionReason, ChatGenerationFailureReason,
    ChatGenerationOutput, ParallelSlotsStatus, ProtocolReader, ProtocolWriter, RequestId,
    WorkerCommand, WorkerEvent, WorkerPromptProcessingPhase,
};
use tokio::io::{DuplexStream, ReadHalf, WriteHalf};

use model_serving::{
    EngineBackedWorker, EngineGenerationStart, EngineLoadResult, GeneratedToken,
    GenerationFinalization, InferenceEngine, InferenceEngineError,
};

use super::ipc_worker_transport::open_ipc_worker_transport;
use super::scripted_chat_test_doubles::ScriptedChatProcessor;
use super::support::{ScriptedInferenceRequest, chat_command, close_worker_transport, next_event};

type SlotScript = (
    RequestId,
    Vec<GeneratedToken>,
    Option<WorkerPromptProcessingPhase>,
);

/// Multi-slot scripted engine keyed by `RequestId` so concurrent requests keep
/// independent token/prefill queues and independent cancellation state.
struct MultiSlotScriptedEngine {
    admitted_slots: u8,
    slot_queues: HashMap<RequestId, VecDeque<GeneratedToken>>,
    pending_scripts: VecDeque<(
        RequestId,
        VecDeque<GeneratedToken>,
        Option<WorkerPromptProcessingPhase>,
    )>,
}

impl MultiSlotScriptedEngine {
    fn new(admitted_slots: u8, scripts: Vec<SlotScript>) -> Self {
        let pending_scripts = scripts
            .into_iter()
            .map(|(request_id, tokens, phase)| (request_id, VecDeque::from(tokens), phase))
            .collect();
        Self {
            admitted_slots,
            slot_queues: HashMap::new(),
            pending_scripts,
        }
    }
}

impl InferenceEngine for MultiSlotScriptedEngine {
    type Request = ScriptedInferenceRequest;

    async fn load(&mut self) -> Result<EngineLoadResult, InferenceEngineError> {
        Ok(
            EngineLoadResult::new().with_parallel_slots_status(Some(ParallelSlotsStatus {
                admitted_slots: self.admitted_slots,
                requested_slots: Some(self.admitted_slots),
                active_slots: 0,
                decoding_slots: 0,
                prefilling_slots: 0,
                retained_session_count: 0,
                protected_slot_zero_tokens: None,
                clamp_reason: None,
            })),
        )
    }

    async fn start_generation(
        &mut self,
        _inference_request: Self::Request,
    ) -> Result<EngineGenerationStart, InferenceEngineError> {
        if self.slot_queues.len() >= usize::from(self.admitted_slots) {
            return Err(InferenceEngineError::EngineBusy);
        }
        let (request_id, queue, phase) = self
            .pending_scripts
            .pop_front()
            .expect("scripted slot must exist for admitted start_generation");
        self.slot_queues.insert(request_id, queue);
        Ok(EngineGenerationStart::new(0).with_prompt_processing_phase(phase))
    }

    async fn decode_next_token(
        &mut self,
        request_id: RequestId,
    ) -> Result<GeneratedToken, InferenceEngineError> {
        let Some(queue) = self.slot_queues.get_mut(&request_id) else {
            return Err(InferenceEngineError::Fatal {
                reason: "unknown request_id in multi-slot scripted engine".to_owned(),
            });
        };
        match queue.pop_front() {
            Some(token) => Ok(token),
            None => {
                self.slot_queues.remove(&request_id);
                Ok(GeneratedToken::EndOfSequence)
            }
        }
    }

    async fn inject_input_tokens(
        &mut self,
        _request_id: RequestId,
        _input_token_ids: Vec<u32>,
    ) -> Result<(), InferenceEngineError> {
        Ok(())
    }

    async fn cancel_generation(
        &mut self,
        request_id: RequestId,
    ) -> Result<GenerationFinalization, InferenceEngineError> {
        self.slot_queues.remove(&request_id);
        Ok(GenerationFinalization::default())
    }
}

fn command_with_budget(request_number: u64, max_output_tokens: u16) -> ChatGenerationCommand {
    let mut command = chat_command(request_number, 1);
    command.settings.max_output_tokens = Some(max_output_tokens);
    command
}

fn prefill_chunk_token(processed_tokens: u32) -> GeneratedToken {
    GeneratedToken::PrefillProgress {
        processed_token_count: processed_tokens,
        elapsed_millis: 5,
        forward_prefill_chunk_elapsed_millis: 5,
        completed_prefill_chunk_tokens: processed_tokens,
        mlx_memory_telemetry: None,
        expert_residency_telemetry: None,
        expert_memory_mode: None,
        prompt_work_reuse: Default::default(),
        astro_ssd_prompt_cache_diagnostics: None,
        neural_engine_chunk: None,
        prompt_layer_progress: None,
    }
}

fn plain_token(token_id: u32) -> GeneratedToken {
    GeneratedToken::TokenId {
        token_id,
        is_reasoning_token: false,
        expert_memory_mode: None,
        mlx_memory_telemetry: None,
        first_decode_forward_elapsed_millis: None,
        generation_finalization: None,
    }
}

async fn spawn_multi_slot_worker(
    admitted_slots: u8,
    prompt_token_count: usize,
    scripts: Vec<SlotScript>,
) -> (
    ProtocolReader<ReadHalf<DuplexStream>>,
    ProtocolWriter<WriteHalf<DuplexStream>>,
    tokio::task::JoinHandle<Result<(), model_serving::WorkerRuntimeError>>,
) {
    let worker = EngineBackedWorker::new(
        ScriptedChatProcessor::with_prompt_token_count(prompt_token_count),
        MultiSlotScriptedEngine::new(admitted_slots, scripts),
    );
    let (mut daemon_reader, daemon_writer, worker_read, worker_write) = open_ipc_worker_transport();
    let worker_task = tokio::spawn(worker.run(worker_read, worker_write));
    assert!(matches!(
        next_event(&mut daemon_reader).await,
        WorkerEvent::Ready { .. }
    ));
    assert!(matches!(
        next_event(&mut daemon_reader).await,
        WorkerEvent::ParallelSlotsChanged { parallel_slots }
            if parallel_slots.admitted_slots == admitted_slots
    ));
    (daemon_reader, daemon_writer, worker_task)
}

#[tokio::test]
async fn should_serve_two_concurrent_requests_and_reject_third_above_admitted_slots() {
    let (request_1, request_2, request_3) = (
        RequestId::new(101),
        RequestId::new(102),
        RequestId::new(103),
    );
    let (mut daemon_reader, mut daemon_writer, worker_task) = spawn_multi_slot_worker(
        2,
        1,
        vec![
            (request_1, vec![plain_token(10), plain_token(11)], None),
            (request_2, vec![plain_token(20), plain_token(21)], None),
            (request_3, vec![plain_token(30)], None),
        ],
    )
    .await;

    for request_number in [101_u64, 102, 103] {
        daemon_writer
            .send_command(&WorkerCommand::Generate(command_with_budget(
                request_number,
                16,
            )))
            .await
            .expect("Generate command should send");
    }

    let mut outputs_by_request: HashMap<RequestId, Vec<String>> = HashMap::new();
    let mut completed = HashMap::new();
    let mut failed = HashMap::new();
    let mut saw_two_active_slots = false;

    while completed.len() + failed.len() < 3 {
        match next_event(&mut daemon_reader).await {
            WorkerEvent::Output {
                request_id,
                outputs,
                ..
            } => {
                for output in outputs {
                    if let ChatGenerationOutput::Text { text } = output {
                        outputs_by_request.entry(request_id).or_default().push(text);
                    }
                }
            }
            WorkerEvent::Completed {
                request_id, reason, ..
            } => {
                completed.insert(request_id, reason);
            }
            WorkerEvent::Failed { request_id, reason } => {
                failed.insert(request_id, reason);
            }
            WorkerEvent::ParallelSlotsChanged { parallel_slots } => {
                saw_two_active_slots |= parallel_slots.active_slots == 2;
            }
            _ => {}
        }
    }

    assert!(saw_two_active_slots);
    assert_eq!(
        completed.get(&request_1),
        Some(&ChatGenerationCompletionReason::EndOfSequence)
    );
    assert_eq!(
        completed.get(&request_2),
        Some(&ChatGenerationCompletionReason::EndOfSequence)
    );
    assert_eq!(
        failed.get(&request_3),
        Some(&ChatGenerationFailureReason::EngineBusy)
    );
    assert_eq!(
        outputs_by_request.get(&request_1),
        Some(&vec!["tok-10".to_owned(), "tok-11".to_owned()])
    );
    assert_eq!(
        outputs_by_request.get(&request_2),
        Some(&vec!["tok-20".to_owned(), "tok-21".to_owned()])
    );
    close_worker_transport(daemon_writer, worker_task).await;
}

#[tokio::test]
async fn should_interleave_decoding_slot_between_prompt_prefill_chunks_of_concurrent_reader() {
    let (reader_id, writer_id) = (RequestId::new(201), RequestId::new(202));
    let (mut daemon_reader, mut daemon_writer, worker_task) = spawn_multi_slot_worker(
        2,
        8_192,
        vec![
            (
                writer_id,
                vec![
                    plain_token(20),
                    plain_token(21),
                    plain_token(22),
                    plain_token(23),
                ],
                None,
            ),
            (
                reader_id,
                vec![
                    prefill_chunk_token(2_048),
                    prefill_chunk_token(2_048),
                    prefill_chunk_token(2_048),
                    plain_token(10),
                ],
                Some(WorkerPromptProcessingPhase::Target),
            ),
        ],
    )
    .await;

    daemon_writer
        .send_command(&WorkerCommand::Generate(command_with_budget(202, 16)))
        .await
        .expect("writer sends");
    while !matches!(
        next_event(&mut daemon_reader).await,
        WorkerEvent::Output { request_id, .. } if request_id == writer_id
    ) {}
    daemon_writer
        .send_command(&WorkerCommand::Generate(command_with_budget(201, 16)))
        .await
        .expect("reader sends");

    let mut timeline = Vec::new();
    let mut completed_count = 0_usize;
    while completed_count < 2 {
        match next_event(&mut daemon_reader).await {
            WorkerEvent::PrefillProgress {
                request_id,
                processed_tokens,
                ..
            } if processed_tokens > 0 => timeline.push((request_id, "prefill_chunk")),
            WorkerEvent::Output { request_id, .. } => timeline.push((request_id, "decode_token")),
            WorkerEvent::Completed { .. } => completed_count += 1,
            _ => {}
        }
    }

    let first_reader_chunk = timeline
        .iter()
        .position(|&(id, kind)| id == reader_id && kind == "prefill_chunk")
        .expect("reader should emit prefill chunks");
    let last_reader_chunk = timeline
        .iter()
        .rposition(|&(id, kind)| id == reader_id && kind == "prefill_chunk")
        .expect("reader should emit multiple prefill chunks");
    let writer_tokens_during_reader_prefill = timeline[first_reader_chunk..=last_reader_chunk]
        .iter()
        .filter(|&&(id, kind)| id == writer_id && kind == "decode_token")
        .count();
    assert!(
        writer_tokens_during_reader_prefill > 0,
        "decoding writer must interleave between reader prefill chunks; timeline={timeline:?}"
    );
    close_worker_transport(daemon_writer, worker_task).await;
}

#[tokio::test]
async fn should_cancel_only_target_slot_without_disturbing_sibling_slot() {
    let (cancelled_id, survivor_id) = (RequestId::new(301), RequestId::new(302));
    let (mut daemon_reader, mut daemon_writer, worker_task) = spawn_multi_slot_worker(
        2,
        1,
        vec![
            (cancelled_id, (10..=30).map(plain_token).collect(), None),
            (
                survivor_id,
                vec![plain_token(50), plain_token(51), plain_token(52)],
                None,
            ),
        ],
    )
    .await;

    for request_number in [301_u64, 302] {
        daemon_writer
            .send_command(&WorkerCommand::Generate(command_with_budget(
                request_number,
                32,
            )))
            .await
            .expect("slot sends");
    }
    daemon_writer
        .send_command(&WorkerCommand::Cancel {
            request_id: cancelled_id,
        })
        .await
        .expect("cancel for slot 1 sends");

    let mut completions = HashMap::new();
    let mut survivor_token_count = 0_usize;
    while completions.len() < 2 {
        match next_event(&mut daemon_reader).await {
            WorkerEvent::Output { request_id, .. } if request_id == survivor_id => {
                survivor_token_count += 1;
            }
            WorkerEvent::Completed {
                request_id, reason, ..
            } => {
                completions.insert(request_id, reason);
            }
            _ => {}
        }
    }

    assert_eq!(
        completions.get(&cancelled_id),
        Some(&ChatGenerationCompletionReason::Cancelled)
    );
    assert_eq!(
        completions.get(&survivor_id),
        Some(&ChatGenerationCompletionReason::EndOfSequence)
    );
    assert_eq!(survivor_token_count, 3);
    close_worker_transport(daemon_writer, worker_task).await;
}

#[tokio::test]
async fn should_accept_large_concurrent_generate_frame_over_constrained_pipe_during_active_prefill()
{
    let (active_request_id, concurrent_request_id) = (RequestId::new(401), RequestId::new(402));
    let active_prefill_steps: Vec<GeneratedToken> = (1..=24)
        .map(|chunk_index| prefill_chunk_token(chunk_index * 512))
        .chain(std::iter::once(plain_token(10)))
        .collect();
    let worker = EngineBackedWorker::new(
        ScriptedChatProcessor::with_prompt_token_count(12_288),
        MultiSlotScriptedEngine::new(
            2,
            vec![
                (
                    active_request_id,
                    active_prefill_steps,
                    Some(WorkerPromptProcessingPhase::Target),
                ),
                (concurrent_request_id, vec![plain_token(20)], None),
            ],
        ),
    );
    // 4 KB duplex pipe mirrors real 64 KB OS pipe chunking so a ~260 KB frame
    // requires dozens of reads while slot 1 emits PrefillProgress bursts (#3620).
    let (daemon_transport, worker_transport) = tokio::io::duplex(4_096);
    let (daemon_read, daemon_write) = tokio::io::split(daemon_transport);
    let (worker_read, worker_write) = tokio::io::split(worker_transport);
    let mut daemon_reader = ProtocolReader::new(daemon_read);
    let mut daemon_writer = ProtocolWriter::new(daemon_write);
    let worker_task = tokio::spawn(worker.run(worker_read, worker_write));

    assert!(matches!(
        next_event(&mut daemon_reader).await,
        WorkerEvent::Ready { .. }
    ));
    assert!(matches!(
        next_event(&mut daemon_reader).await,
        WorkerEvent::ParallelSlotsChanged { parallel_slots } if parallel_slots.admitted_slots == 2
    ));

    daemon_writer
        .send_command(&WorkerCommand::Generate(command_with_budget(401, 16)))
        .await
        .expect("first slot Generate command should send");
    while !matches!(
        next_event(&mut daemon_reader).await,
        WorkerEvent::PrefillProgress { request_id, .. } if request_id == active_request_id
    ) {}

    let mut large_concurrent_command = command_with_budget(402, 16);
    large_concurrent_command.messages = vec![ipc_protocol::ChatMessage::User {
        content: "q".repeat(260_000),
        images: Vec::new(),
    }];
    let send_writer_task = tokio::spawn(async move {
        daemon_writer
            .send_command(&WorkerCommand::Generate(large_concurrent_command))
            .await
            .expect("large concurrent Generate frame must flush without starvation");
        daemon_writer
    });

    let mut completed_requests = HashMap::new();
    while completed_requests.len() < 2 {
        if let WorkerEvent::Completed {
            request_id, reason, ..
        } = next_event(&mut daemon_reader).await
        {
            completed_requests.insert(request_id, reason);
        }
    }

    let daemon_writer = send_writer_task
        .await
        .expect("concurrent writer task should finish cleanly");
    assert_eq!(
        completed_requests.get(&active_request_id),
        Some(&ChatGenerationCompletionReason::EndOfSequence)
    );
    assert_eq!(
        completed_requests.get(&concurrent_request_id),
        Some(&ChatGenerationCompletionReason::EndOfSequence)
    );
    close_worker_transport(daemon_writer, worker_task).await;
}
