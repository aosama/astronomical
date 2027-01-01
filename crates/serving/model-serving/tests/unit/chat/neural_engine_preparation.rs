//! Neural Engine programs prepared while the worker is idle, as the daemon sees it.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use ipc_protocol::{
    MAX_IPC_FRAME_BYTES, NeuralEnginePrefillStatus, ProtocolReader, ProtocolWriter, RequestId,
    WorkerCommand, WorkerEvent,
};
use tokio::io::{duplex, split};
use tokio::time::timeout;

use super::scripted_chat_test_doubles::ScriptedChatProcessor;
use super::support::{ScriptedInferenceRequest, chat_command, next_raw_event};
use engine_core::inference_engine::NeuralEngineVisionPrewarmStep;
use model_serving::{
    EngineBackedWorker, EngineGenerationStart, EngineLoadResult, GeneratedToken,
    GenerationFinalization, InferenceEngine, InferenceEngineError,
};

const STEP_LIMIT: Duration = Duration::from_secs(10);

fn preparing(completed_program_count: u32) -> NeuralEnginePrefillStatus {
    NeuralEnginePrefillStatus::Preparing {
        completed_program_count,
        total_program_count: 2,
        elapsed_ms: 0,
        estimated_remaining_ms: None,
        is_waiting_to_measure: false,
    }
}

fn active() -> NeuralEnginePrefillStatus {
    NeuralEnginePrefillStatus::Active {
        layer_program_count: 2,
        neural_engine_tokens_per_chunk: 64,
        chunk_token_count: 128,
        measured_memory_bytes: 1,
        measured_speed_percent: None,
    }
}

/// Answers each preparation step from a script, then with nothing new.
struct PreparingEngine {
    status_at_load: NeuralEnginePrefillStatus,
    vision_status_at_load: Option<ipc_protocol::NeuralEngineVisionStatus>,
    scripted_steps: VecDeque<Option<NeuralEnginePrefillStatus>>,
    step_count: Arc<AtomicUsize>,
    scripted_vision_prewarm_steps: VecDeque<NeuralEngineVisionPrewarmStep>,
    vision_prewarm_step_count: Arc<AtomicUsize>,
    owner_thread_has_stopped: bool,
    /// What `update_mlx_memory_limit` returns when the daemon lowers or raises
    /// the ceiling live; `None` keeps the default rejection.
    live_ceiling_status_after_change: VecDeque<Option<NeuralEnginePrefillStatus>>,
    scripted_tokens: VecDeque<GeneratedToken>,
    scripted_live_telemetry: VecDeque<(
        Option<NeuralEnginePrefillStatus>,
        Option<ipc_protocol::NeuralEngineVisionStatus>,
    )>,
}

impl InferenceEngine for PreparingEngine {
    type Request = ScriptedInferenceRequest;

    async fn load(&mut self) -> Result<EngineLoadResult, InferenceEngineError> {
        Ok(EngineLoadResult::new()
            .with_neural_engine_prefill_status(self.status_at_load.clone())
            .with_neural_engine_vision_status(self.vision_status_at_load.clone()))
    }

    async fn update_mlx_memory_limit(
        &mut self,
        requested_mlx_memory_ceiling_bytes: u64,
    ) -> Result<model_serving::MlxMemoryLimitAdjustment, InferenceEngineError> {
        if let Some(next_status) = self.live_ceiling_status_after_change.pop_front() {
            self.scripted_steps.push_front(next_status);
        }
        Ok(model_serving::MlxMemoryLimitAdjustment::resident(
            requested_mlx_memory_ceiling_bytes,
            requested_mlx_memory_ceiling_bytes,
            1_024,
            None,
        ))
    }

    async fn advance_neural_engine_preparation(
        &mut self,
    ) -> Result<Option<NeuralEnginePrefillStatus>, InferenceEngineError> {
        self.step_count.fetch_add(1, Ordering::SeqCst);
        if self.owner_thread_has_stopped {
            return Err(InferenceEngineError::Fatal {
                reason: "the owner thread stopped".to_owned(),
            });
        }
        Ok(self.scripted_steps.pop_front().flatten())
    }

    async fn advance_neural_engine_vision_prewarm(
        &mut self,
    ) -> Result<NeuralEngineVisionPrewarmStep, InferenceEngineError> {
        self.vision_prewarm_step_count
            .fetch_add(1, Ordering::SeqCst);
        if self.owner_thread_has_stopped {
            return Err(InferenceEngineError::Fatal {
                reason: "the owner thread stopped".to_owned(),
            });
        }
        Ok(self
            .scripted_vision_prewarm_steps
            .pop_front()
            .unwrap_or(NeuralEngineVisionPrewarmStep::DONE))
    }

    async fn poll_live_neural_engine_telemetry(
        &mut self,
    ) -> Result<
        (
            Option<NeuralEnginePrefillStatus>,
            Option<ipc_protocol::NeuralEngineVisionStatus>,
        ),
        InferenceEngineError,
    > {
        Ok(self
            .scripted_live_telemetry
            .pop_front()
            .unwrap_or((None, None)))
    }

    async fn start_generation(
        &mut self,
        _generation_request: ScriptedInferenceRequest,
    ) -> Result<EngineGenerationStart, InferenceEngineError> {
        Ok(EngineGenerationStart::new(0))
    }

    async fn decode_next_token(
        &mut self,
        _request_id: RequestId,
    ) -> Result<GeneratedToken, InferenceEngineError> {
        Ok(self
            .scripted_tokens
            .pop_front()
            .unwrap_or(GeneratedToken::EndOfSequence))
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
        _request_id: RequestId,
    ) -> Result<GenerationFinalization, InferenceEngineError> {
        Ok(GenerationFinalization::default())
    }
}

/// Everything the worker says about its programs, up to and including `last_status`.
async fn prefill_statuses_through<ReadTransport>(
    daemon_reader: &mut ProtocolReader<ReadTransport>,
    last_status: &NeuralEnginePrefillStatus,
) -> Vec<NeuralEnginePrefillStatus>
where
    ReadTransport: tokio::io::AsyncRead + Unpin,
{
    let mut prefill_statuses = Vec::new();
    loop {
        let worker_event = timeout(STEP_LIMIT, next_raw_event(daemon_reader))
            .await
            .expect("the worker should keep reporting");
        if let WorkerEvent::NeuralEnginePrefillChanged {
            neural_engine_prefill,
        } = worker_event
        {
            let is_last = &neural_engine_prefill == last_status;
            prefill_statuses.push(neural_engine_prefill);
            if is_last {
                return prefill_statuses;
            }
        }
    }
}

fn engine_with_steps(
    status_at_load: NeuralEnginePrefillStatus,
    scripted_steps: Vec<Option<NeuralEnginePrefillStatus>>,
) -> (PreparingEngine, Arc<AtomicUsize>) {
    let step_count = Arc::new(AtomicUsize::new(0));
    let engine = PreparingEngine {
        status_at_load,
        vision_status_at_load: None,
        scripted_steps: scripted_steps.into(),
        step_count: Arc::clone(&step_count),
        scripted_vision_prewarm_steps: VecDeque::new(),
        vision_prewarm_step_count: Arc::new(AtomicUsize::new(0)),
        owner_thread_has_stopped: false,
        live_ceiling_status_after_change: VecDeque::new(),
        scripted_tokens: VecDeque::new(),
        scripted_live_telemetry: VecDeque::new(),
    };
    (engine, step_count)
}

struct SpawnedPreparingWorker {
    daemon_reader: ProtocolReader<tokio::io::ReadHalf<tokio::io::DuplexStream>>,
    daemon_writer: ProtocolWriter<tokio::io::WriteHalf<tokio::io::DuplexStream>>,
    worker_task: tokio::task::JoinHandle<Result<(), model_serving::WorkerRuntimeError>>,
}

fn spawn_preparing_worker_with_prompt_tokens(
    engine: PreparingEngine,
    prompt_token_count: usize,
) -> SpawnedPreparingWorker {
    let worker = EngineBackedWorker::new(
        ScriptedChatProcessor::with_prompt_token_count(prompt_token_count),
        engine,
    )
    .with_mlx_memory_ceilings(48 * 1_073_741_824, 36 * 1_073_741_824);
    let (daemon_transport, worker_transport) = duplex(MAX_IPC_FRAME_BYTES * 2);
    let (daemon_read, daemon_write) = split(daemon_transport);
    let (worker_read, worker_write) = split(worker_transport);
    let worker_task = tokio::spawn(worker.run(worker_read, worker_write));
    SpawnedPreparingWorker {
        daemon_reader: ProtocolReader::new(daemon_read),
        daemon_writer: ProtocolWriter::new(daemon_write),
        worker_task,
    }
}

fn spawn_preparing_worker(engine: PreparingEngine) -> SpawnedPreparingWorker {
    spawn_preparing_worker_with_prompt_tokens(engine, 1)
}

#[tokio::test]
async fn should_report_each_step_in_order_until_the_programs_are_engaged() {
    let (engine, _step_count) = engine_with_steps(
        preparing(0),
        vec![None, Some(preparing(1)), None, Some(active())],
    );
    let mut spawned = spawn_preparing_worker(engine);

    let prefill_statuses = prefill_statuses_through(&mut spawned.daemon_reader, &active()).await;

    assert_eq!(prefill_statuses, vec![preparing(0), preparing(1), active()]);
    spawned.worker_task.abort();
}

#[tokio::test]
async fn should_stop_stepping_once_the_programs_are_settled() {
    let (engine, step_count) = engine_with_steps(preparing(0), vec![Some(active())]);
    let mut spawned = spawn_preparing_worker(engine);
    prefill_statuses_through(&mut spawned.daemon_reader, &active()).await;

    tokio::time::sleep(Duration::from_millis(300)).await;

    assert_eq!(step_count.load(Ordering::SeqCst), 1);
    spawned.worker_task.abort();
}

#[tokio::test]
async fn should_never_step_a_model_with_nothing_to_prepare() {
    let (engine, step_count) = engine_with_steps(
        NeuralEnginePrefillStatus::Unavailable {
            reason: "only dense models are supported".to_owned(),
        },
        vec![Some(active())],
    );
    let mut spawned = spawn_preparing_worker(engine);
    prefill_statuses_through(
        &mut spawned.daemon_reader,
        &NeuralEnginePrefillStatus::Unavailable {
            reason: "only dense models are supported".to_owned(),
        },
    )
    .await;

    tokio::time::sleep(Duration::from_millis(300)).await;

    assert_eq!(step_count.load(Ordering::SeqCst), 0);
    spawned.worker_task.abort();
}

#[tokio::test]
async fn should_end_cleanly_when_the_daemon_leaves_during_a_preparation() {
    let (engine, _step_count) = engine_with_steps(preparing(0), Vec::new());
    let mut spawned = spawn_preparing_worker(engine);
    prefill_statuses_through(&mut spawned.daemon_reader, &preparing(0)).await;

    drop(spawned.daemon_writer);
    drop(spawned.daemon_reader);

    timeout(STEP_LIMIT, spawned.worker_task)
        .await
        .expect("the worker should notice the daemon left")
        .expect("the worker task should not panic")
        .expect("the worker should end without an error");
}

#[tokio::test]
async fn should_end_the_count_when_the_owner_thread_has_stopped() {
    let (mut engine, step_count) = engine_with_steps(preparing(0), Vec::new());
    engine.owner_thread_has_stopped = true;
    let mut spawned = spawn_preparing_worker(engine);
    let stopped_status = NeuralEnginePrefillStatus::Unavailable {
        reason: "the Neural Engine preparation stopped".to_owned(),
    };

    let prefill_statuses =
        prefill_statuses_through(&mut spawned.daemon_reader, &stopped_status).await;
    tokio::time::sleep(Duration::from_millis(300)).await;

    assert_eq!(prefill_statuses, vec![preparing(0), stopped_status]);
    assert_eq!(step_count.load(Ordering::SeqCst), 1);
    spawned.worker_task.abort();
}

#[tokio::test]
async fn should_report_what_a_request_settled_about_running_programs() {
    let slower_status = NeuralEnginePrefillStatus::Unavailable {
        reason: "the Neural Engine ran this model at 0.91 times the speed of the GPU alone"
            .to_owned(),
    };
    let (engine, step_count) = engine_with_steps(active(), vec![Some(slower_status.clone())]);
    let mut spawned = spawn_preparing_worker(engine);
    prefill_statuses_through(&mut spawned.daemon_reader, &active()).await;
    assert_eq!(step_count.load(Ordering::SeqCst), 0);

    spawned
        .daemon_writer
        .send_command(&WorkerCommand::Generate(chat_command(811, 7)))
        .await
        .expect("the request is sent");
    let prefill_statuses =
        prefill_statuses_through(&mut spawned.daemon_reader, &slower_status).await;
    tokio::time::sleep(Duration::from_millis(300)).await;

    assert_eq!(prefill_statuses, vec![slower_status]);
    assert_eq!(step_count.load(Ordering::SeqCst), 1);
    spawned.worker_task.abort();
}

#[tokio::test]
async fn should_emit_neural_engine_prefill_changed_immediately_on_live_ceiling_drop_and_raise() {
    let stood_down = NeuralEnginePrefillStatus::Unavailable {
        reason: "Apple Neural Engine prefill stood down after the active memory limit dropped"
            .to_owned(),
    };
    let readmitted = active();
    let (mut engine, step_count) = engine_with_steps(active(), Vec::new());
    engine
        .live_ceiling_status_after_change
        .push_back(Some(stood_down.clone()));
    engine
        .live_ceiling_status_after_change
        .push_back(Some(readmitted.clone()));

    let mut spawned = spawn_preparing_worker(engine);
    prefill_statuses_through(&mut spawned.daemon_reader, &active()).await;
    assert_eq!(step_count.load(Ordering::SeqCst), 0);

    // Tier 2 ceiling drop: worker must emit MlxMemoryLimitChanged and
    // immediately follow with NeuralEnginePrefillChanged (Unavailable).
    spawned
        .daemon_writer
        .send_command(&WorkerCommand::UpdateMlxMemoryLimit {
            effective_mlx_memory_ceiling_bytes: 16 * 1_073_741_824,
            configuration_generation: "drop-gen".to_owned(),
        })
        .await
        .expect("send ceiling drop");
    let after_drop = prefill_statuses_through(&mut spawned.daemon_reader, &stood_down).await;
    assert_eq!(after_drop, vec![stood_down]);
    assert_eq!(step_count.load(Ordering::SeqCst), 1);

    // Tier 3 ceiling raise: worker re-emits active NeuralEnginePrefillChanged.
    spawned
        .daemon_writer
        .send_command(&WorkerCommand::UpdateMlxMemoryLimit {
            effective_mlx_memory_ceiling_bytes: 32 * 1_073_741_824,
            configuration_generation: "raise-gen".to_owned(),
        })
        .await
        .expect("send ceiling raise");
    let after_raise = prefill_statuses_through(&mut spawned.daemon_reader, &readmitted).await;
    assert_eq!(after_raise, vec![readmitted]);
    assert_eq!(step_count.load(Ordering::SeqCst), 2);
    spawned.worker_task.abort();
}

fn concurrent_overlap_prefill_status(
    offloaded_tokens_count: u64,
    total_ane_predict_ms: u64,
) -> NeuralEnginePrefillStatus {
    NeuralEnginePrefillStatus::ConcurrentOverlap {
        slice_name: "shared_expert+in_proj_z".to_owned(),
        layer_count: 80,
        loaded_layer_count: 80,
        tile_token_count: 512,
        weight_encoding: "fp16+pre_scaled_w8a8".to_owned(),
        prefill_flops_share_percent: 17,
        weight_payload_bytes: 587_984_475,
        offloaded_tokens_count,
        total_ane_predict_ms,
    }
}

fn vision_status_with_loaded_buckets(
    state: ipc_protocol::NeuralEngineVisionState,
    active_bucket_patches: Option<u32>,
    loaded_bucket_count: u32,
) -> ipc_protocol::NeuralEngineVisionStatus {
    let mut status = ipc_protocol::NeuralEngineVisionStatus::ready(
        27,
        "fp16",
        vec![1_024, 2_304, 4_096],
        901_720_481,
    );
    status.state = state;
    status.active_bucket_patches = active_bucket_patches;
    status.loaded_bucket_count = loaded_bucket_count;
    status
}

fn settled_live_vision_status() -> ipc_protocol::NeuralEngineVisionStatus {
    let mut status =
        vision_status_with_loaded_buckets(ipc_protocol::NeuralEngineVisionState::Ready, None, 2);
    status.images_encoded_count = 8;
    status.visual_tokens_encoded_count = 4_160;
    status.total_encode_ms = 6_800;
    status.last_encode_ms = Some(845);
    status.last_bucket_patches = Some(2_304);
    status.last_visual_token_count = Some(520);
    status
}

#[tokio::test]
async fn should_emit_live_neural_engine_prefill_and_vision_telemetry_during_prefill_progress_chunks()
 {
    let initial_overlap = concurrent_overlap_prefill_status(0, 0);
    let live_overlap = concurrent_overlap_prefill_status(4_096, 172);
    let live_vision = settled_live_vision_status();

    let (mut engine, _step_count) = engine_with_steps(initial_overlap.clone(), Vec::new());
    engine
        .scripted_tokens
        .push_back(GeneratedToken::PrefillProgress {
            processed_token_count: 4_096,
            elapsed_millis: 2_000,
            forward_prefill_chunk_elapsed_millis: 2_000,
            completed_prefill_chunk_tokens: 4_096,
            mlx_memory_telemetry: None,
            expert_residency_telemetry: None,
            expert_memory_mode: None,
            prompt_work_reuse: ipc_protocol::WorkerPromptWorkReuse {
                target_eligible_token_count: 8_192,
                target_restored_token_count: 0,
            },
            astro_ssd_prompt_cache_diagnostics: None,
            neural_engine_chunk: None,
            prompt_layer_progress: None,
        });
    engine
        .scripted_live_telemetry
        .push_back((Some(live_overlap.clone()), Some(live_vision.clone())));

    let mut spawned = spawn_preparing_worker_with_prompt_tokens(engine, 8_192);

    prefill_statuses_through(&mut spawned.daemon_reader, &initial_overlap).await;
    spawned
        .daemon_writer
        .send_command(&WorkerCommand::Generate(chat_command(901, 4)))
        .await
        .expect("send request");

    let mut saw_live_prefill_before_done = false;
    let mut saw_live_vision_before_done = false;
    loop {
        let ev = timeout(STEP_LIMIT, next_raw_event(&mut spawned.daemon_reader))
            .await
            .expect("worker event");
        match ev {
            WorkerEvent::NeuralEnginePrefillChanged {
                neural_engine_prefill,
            } if neural_engine_prefill == live_overlap => {
                saw_live_prefill_before_done = true;
            }
            WorkerEvent::NeuralEngineVisionChanged {
                neural_engine_vision,
            } if neural_engine_vision == live_vision => {
                saw_live_vision_before_done = true;
            }
            WorkerEvent::Completed { .. } => break,
            _ => {}
        }
    }
    assert!(saw_live_prefill_before_done);
    assert!(saw_live_vision_before_done);
    spawned.worker_task.abort();
}

#[tokio::test]
async fn should_prewarm_unloaded_ane_vision_buckets_after_prefill_prep_and_stop_when_complete() {
    let initial_vision =
        vision_status_with_loaded_buckets(ipc_protocol::NeuralEngineVisionState::Ready, None, 0);
    let compiling_vision = vision_status_with_loaded_buckets(
        ipc_protocol::NeuralEngineVisionState::Compiling,
        Some(1_024),
        0,
    );
    let warmed_vision =
        vision_status_with_loaded_buckets(ipc_protocol::NeuralEngineVisionState::Ready, None, 3);

    let (mut engine, prefill_steps) = engine_with_steps(preparing(0), vec![Some(active())]);
    let vision_steps = Arc::clone(&engine.vision_prewarm_step_count);
    engine.vision_status_at_load = Some(initial_vision.clone());
    engine.scripted_vision_prewarm_steps = VecDeque::from(vec![
        NeuralEngineVisionPrewarmStep::InProgress {
            status_update: Some(compiling_vision.clone()),
        },
        NeuralEngineVisionPrewarmStep::Complete {
            status_update: Some(warmed_vision.clone()),
        },
    ]);

    let mut spawned = spawn_preparing_worker(engine);
    let mut observed_vision = Vec::new();
    let mut saw_prefill_active = false;
    loop {
        let ev = timeout(STEP_LIMIT, next_raw_event(&mut spawned.daemon_reader))
            .await
            .expect("worker event");
        match ev {
            WorkerEvent::NeuralEnginePrefillChanged {
                neural_engine_prefill,
            } if neural_engine_prefill == active() => {
                saw_prefill_active = true;
            }
            WorkerEvent::NeuralEngineVisionChanged {
                neural_engine_vision,
            } => {
                if neural_engine_vision == compiling_vision {
                    assert!(
                        saw_prefill_active,
                        "vision prewarm must wait until prefill preparation finishes"
                    );
                }
                let is_done = neural_engine_vision == warmed_vision;
                observed_vision.push(neural_engine_vision);
                if is_done {
                    break;
                }
            }
            _ => {}
        }
    }
    tokio::time::sleep(Duration::from_millis(250)).await;
    assert_eq!(
        observed_vision,
        vec![initial_vision, compiling_vision, warmed_vision]
    );
    assert_eq!(prefill_steps.load(Ordering::SeqCst), 1);
    assert_eq!(vision_steps.load(Ordering::SeqCst), 2);
    spawned.worker_task.abort();
}

#[tokio::test]
async fn should_skip_vision_prewarm_when_all_buckets_loaded_and_stop_on_owner_error() {
    let already_warm =
        vision_status_with_loaded_buckets(ipc_protocol::NeuralEngineVisionState::Ready, None, 3);
    let (mut warm_engine, _) = engine_with_steps(active(), Vec::new());
    let warm_steps = Arc::clone(&warm_engine.vision_prewarm_step_count);
    warm_engine.vision_status_at_load = Some(already_warm);
    let mut warm_spawned = spawn_preparing_worker(warm_engine);
    prefill_statuses_through(&mut warm_spawned.daemon_reader, &active()).await;
    tokio::time::sleep(Duration::from_millis(250)).await;
    assert_eq!(warm_steps.load(Ordering::SeqCst), 0);
    warm_spawned.worker_task.abort();

    let cold_vision =
        vision_status_with_loaded_buckets(ipc_protocol::NeuralEngineVisionState::Ready, None, 0);
    let (mut broken_engine, _) = engine_with_steps(active(), Vec::new());
    let broken_steps = Arc::clone(&broken_engine.vision_prewarm_step_count);
    broken_engine.vision_status_at_load = Some(cold_vision);
    broken_engine.owner_thread_has_stopped = true;
    let mut broken_spawned = spawn_preparing_worker(broken_engine);
    prefill_statuses_through(&mut broken_spawned.daemon_reader, &active()).await;
    tokio::time::sleep(Duration::from_millis(350)).await;
    assert_eq!(
        broken_steps.load(Ordering::SeqCst),
        1,
        "owner failure must disarm vision prewarming immediately"
    );
    broken_spawned.worker_task.abort();
}
