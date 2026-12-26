use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use ipc_protocol::{WorkerCommand, WorkerEvent, WorkerModelConfiguration, ZeroGpuWarmTarget};

use super::ipc_worker_transport::open_ipc_worker_transport;
use super::scripted_chat_test_doubles::{ScriptedChatEngine, ScriptedChatProcessor};
use super::scripted_model_factory_test_doubles::ScriptedFactoryWorker;
use super::support::{
    close_worker_transport, next_event, next_raw_event, worker_model_configuration,
};
use crate::{EnginePlacement, ModelFactory, ModelFactoryRuntime};

const TWENTY_SIX_GIB: u64 = 26 * (1_u64 << 30);
const TWELVE_GIB: u64 = 12 * (1_u64 << 30);
const SIXTEEN_GIB: u64 = 16 * (1_u64 << 30);
const SIX_GIB: u64 = 6 * (1_u64 << 30);

struct MixedAneAndMlxFactory {
    factory_calls: Arc<AtomicUsize>,
    ane_a_drops: Arc<AtomicUsize>,
    ane_b_drops: Arc<AtomicUsize>,
    ane_c_drops: Arc<AtomicUsize>,
    mlx_drops: Arc<AtomicUsize>,
    ane_a_cache_clears: Arc<AtomicUsize>,
}

impl MixedAneAndMlxFactory {
    fn new(
        factory_calls: &Arc<AtomicUsize>,
        ane_a_drops: &Arc<AtomicUsize>,
        ane_b_drops: &Arc<AtomicUsize>,
        ane_c_drops: &Arc<AtomicUsize>,
        mlx_drops: &Arc<AtomicUsize>,
        ane_a_cache_clears: &Arc<AtomicUsize>,
    ) -> Self {
        Self {
            factory_calls: Arc::clone(factory_calls),
            ane_a_drops: Arc::clone(ane_a_drops),
            ane_b_drops: Arc::clone(ane_b_drops),
            ane_c_drops: Arc::clone(ane_c_drops),
            mlx_drops: Arc::clone(mlx_drops),
            ane_a_cache_clears: Arc::clone(ane_a_cache_clears),
        }
    }
}

impl ModelFactory<ScriptedChatProcessor, ScriptedChatEngine> for MixedAneAndMlxFactory {
    async fn create(
        &self,
        model_directory: &str,
        _model_configuration: WorkerModelConfiguration,
    ) -> Result<ModelFactoryRuntime<ScriptedChatProcessor, ScriptedChatEngine>, String> {
        self.factory_calls.fetch_add(1, Ordering::SeqCst);
        let mut engine = ScriptedChatEngine::new();
        match model_directory {
            "/models/ane-a" => {
                engine.reports_zero_mlx_gpu_memory = true;
                engine.drop_counter = Some(Arc::clone(&self.ane_a_drops));
                engine.cache_clear_calls = Some(Arc::clone(&self.ane_a_cache_clears));
                engine = engine.with_astro_ssd_prompt_cache_clear_event(
                    WorkerEvent::AstroSsdPromptCacheCleared {
                        model_id: None,
                        blocks_removed: 1,
                        bytes_freed: 1_024,
                    },
                );
            }
            "/models/ane-b" => {
                engine.reports_zero_mlx_gpu_memory = true;
                engine.drop_counter = Some(Arc::clone(&self.ane_b_drops));
            }
            "/models/ane-c" => {
                engine.reports_zero_mlx_gpu_memory = true;
                engine.drop_counter = Some(Arc::clone(&self.ane_c_drops));
            }
            _ => {
                engine.reports_zero_mlx_gpu_memory = false;
                engine.drop_counter = Some(Arc::clone(&self.mlx_drops));
            }
        }
        Ok(ModelFactoryRuntime::autoregressive(
            ScriptedChatProcessor::new(),
            engine,
            EnginePlacement::CompleteResidencyFits,
        ))
    }
}

async fn drain_until_model_swapped<R: tokio::io::AsyncRead + Unpin>(
    reader: &mut ipc_protocol::ProtocolReader<R>,
) -> bool {
    let mut saw_load_in_flight = false;
    loop {
        match next_raw_event(reader).await {
            WorkerEvent::ModelLoadInFlight { .. } => saw_load_in_flight = true,
            WorkerEvent::ModelSwapped { .. } => return saw_load_in_flight,
            _ => {}
        }
    }
}

async fn send_swap<W: tokio::io::AsyncWrite + Unpin>(
    writer: &mut ipc_protocol::ProtocolWriter<W>,
    reader: &mut ipc_protocol::ProtocolReader<impl tokio::io::AsyncRead + Unpin>,
    directory: &str,
    model_id: &str,
) -> bool {
    writer
        .send_command(&WorkerCommand::SwapModel {
            model_directory: directory.to_owned(),
            model_configuration: worker_model_configuration(model_id),
        })
        .await
        .expect("swap command sends");
    drain_until_model_swapped(reader).await
}

#[tokio::test]
async fn should_park_zero_gpu_runtime_across_mlx_swap_and_restore_without_recreating() {
    let factory_calls = Arc::new(AtomicUsize::new(0));
    let ane_a_drops = Arc::new(AtomicUsize::new(0));
    let zero = Arc::new(AtomicUsize::new(0));
    let mlx_drops = Arc::new(AtomicUsize::new(0));
    let ane_a_cache_clears = Arc::new(AtomicUsize::new(0));
    let worker = ScriptedFactoryWorker::idle_with_model_factory(
        MixedAneAndMlxFactory::new(
            &factory_calls,
            &ane_a_drops,
            &zero,
            &zero,
            &mlx_drops,
            &ane_a_cache_clears,
        ),
        SIXTEEN_GIB,
    );
    let (mut reader, mut writer, worker_r, worker_w) = open_ipc_worker_transport();
    let task = tokio::spawn(worker.run(worker_r, worker_w));
    assert!(matches!(
        next_event(&mut reader).await,
        WorkerEvent::Idle { .. }
    ));

    let _ = send_swap(&mut writer, &mut reader, "/models/ane-a", "ane-a").await;
    assert_eq!(factory_calls.load(Ordering::SeqCst), 1);

    let _ = send_swap(&mut writer, &mut reader, "/models/mlx-qwen", "mlx-qwen").await;
    assert_eq!(factory_calls.load(Ordering::SeqCst), 2);
    assert_eq!(ane_a_drops.load(Ordering::SeqCst), 0);

    writer
        .send_command(&WorkerCommand::ClearAstroSsdPromptCache { model_id: None })
        .await
        .expect("clear command sends");
    loop {
        if matches!(
            next_event(&mut reader).await,
            WorkerEvent::AstroSsdPromptCacheCleared { .. }
        ) {
            break;
        }
    }
    assert_eq!(ane_a_cache_clears.load(Ordering::SeqCst), 1);

    let saw_load = send_swap(&mut writer, &mut reader, "/models/ane-a", "ane-a").await;
    assert!(
        !saw_load,
        "restoring parked ANE runtime must not emit ModelLoadInFlight"
    );
    assert_eq!(factory_calls.load(Ordering::SeqCst), 2);
    assert_eq!(mlx_drops.load(Ordering::SeqCst), 1);

    close_worker_transport(writer, task).await;
}

#[tokio::test]
async fn should_keep_all_three_ane_tiers_warm_across_ane_and_mlx_swaps_and_evict_lru_under_tight_ceiling()
 {
    let factory_calls = Arc::new(AtomicUsize::new(0));
    let ane_a_drops = Arc::new(AtomicUsize::new(0));
    let ane_b_drops = Arc::new(AtomicUsize::new(0));
    let ane_c_drops = Arc::new(AtomicUsize::new(0));
    let mlx_drops = Arc::new(AtomicUsize::new(0));
    let zero = Arc::new(AtomicUsize::new(0));
    let worker = ScriptedFactoryWorker::idle_with_model_factory(
        MixedAneAndMlxFactory::new(
            &factory_calls,
            &ane_a_drops,
            &ane_b_drops,
            &ane_c_drops,
            &mlx_drops,
            &zero,
        ),
        TWENTY_SIX_GIB,
    );
    let (mut reader, mut writer, worker_r, worker_w) = open_ipc_worker_transport();
    let task = tokio::spawn(worker.run(worker_r, worker_w));
    let _ = next_event(&mut reader).await;

    // Load 2B (ane-a), 4B (ane-b), 9B (ane-c), and an MLX model: all 3 ANE models stay parked!
    let _ = send_swap(&mut writer, &mut reader, "/models/ane-a", "ane-a").await;
    let _ = send_swap(&mut writer, &mut reader, "/models/ane-b", "ane-b").await;
    let _ = send_swap(&mut writer, &mut reader, "/models/ane-c", "ane-c").await;
    let _ = send_swap(&mut writer, &mut reader, "/models/mlx-qwen", "mlx-qwen").await;
    assert_eq!(factory_calls.load(Ordering::SeqCst), 4);
    assert_eq!(ane_a_drops.load(Ordering::SeqCst), 0);
    assert_eq!(ane_b_drops.load(Ordering::SeqCst), 0);
    assert_eq!(ane_c_drops.load(Ordering::SeqCst), 0);

    // Switching back across ane-a -> ane-b -> ane-c hits parked pool with zero factory calls!
    assert!(!send_swap(&mut writer, &mut reader, "/models/ane-a", "ane-a").await);
    assert!(!send_swap(&mut writer, &mut reader, "/models/ane-b", "ane-b").await);
    assert!(!send_swap(&mut writer, &mut reader, "/models/ane-c", "ane-c").await);
    assert_eq!(factory_calls.load(Ordering::SeqCst), 4);

    // Lowering ceiling to 12 GiB reduces parked capacity to 1 slot, evicting LRU parked ane-a.
    writer
        .send_command(&WorkerCommand::UpdateMlxMemoryLimit {
            effective_mlx_memory_ceiling_bytes: TWELVE_GIB,
            configuration_generation: "gen-12g".to_owned(),
        })
        .await
        .expect("limit update");
    loop {
        if matches!(
            next_event(&mut reader).await,
            WorkerEvent::MlxMemoryLimitChanged { .. }
        ) {
            break;
        }
    }
    assert_eq!(ane_a_drops.load(Ordering::SeqCst), 1);
    assert_eq!(ane_b_drops.load(Ordering::SeqCst), 0);

    close_worker_transport(writer, task).await;
}

#[tokio::test]
async fn should_silently_preload_zero_gpu_models_while_idle_without_model_load_in_flight_events() {
    let factory_calls = Arc::new(AtomicUsize::new(0));
    let zero = Arc::new(AtomicUsize::new(0));
    let worker = ScriptedFactoryWorker::idle_with_model_factory(
        MixedAneAndMlxFactory::new(&factory_calls, &zero, &zero, &zero, &zero, &zero),
        TWENTY_SIX_GIB,
    );
    let (mut reader, mut writer, worker_r, worker_w) = open_ipc_worker_transport();
    let task = tokio::spawn(worker.run(worker_r, worker_w));
    let _ = next_event(&mut reader).await;

    writer
        .send_command(&WorkerCommand::WarmZeroGpuModels {
            targets: vec![
                ZeroGpuWarmTarget {
                    model_directory: "/models/ane-a".to_owned(),
                    model_configuration: worker_model_configuration("ane-a"),
                },
                ZeroGpuWarmTarget {
                    model_directory: "/models/ane-b".to_owned(),
                    model_configuration: worker_model_configuration("ane-b"),
                },
                ZeroGpuWarmTarget {
                    model_directory: "/models/ane-c".to_owned(),
                    model_configuration: worker_model_configuration("ane-c"),
                },
            ],
        })
        .await
        .expect("warm command sends");

    for _ in 0..50 {
        if factory_calls.load(Ordering::SeqCst) == 3 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert_eq!(factory_calls.load(Ordering::SeqCst), 3);

    // First foreground swap to ane-b and ane-c hits parked preloads with ZERO ModelLoadInFlight!
    assert!(!send_swap(&mut writer, &mut reader, "/models/ane-b", "ane-b").await);
    assert!(!send_swap(&mut writer, &mut reader, "/models/ane-c", "ane-c").await);
    assert!(!send_swap(&mut writer, &mut reader, "/models/ane-a", "ane-a").await);
    assert_eq!(factory_calls.load(Ordering::SeqCst), 3);

    close_worker_transport(writer, task).await;
}

#[tokio::test]
async fn should_evict_parked_zero_gpu_runtime_when_memory_ceiling_drops_below_threshold() {
    let factory_calls = Arc::new(AtomicUsize::new(0));
    let ane_a_drops = Arc::new(AtomicUsize::new(0));
    let zero = Arc::new(AtomicUsize::new(0));
    let worker = ScriptedFactoryWorker::idle_with_model_factory(
        MixedAneAndMlxFactory::new(&factory_calls, &ane_a_drops, &zero, &zero, &zero, &zero),
        SIXTEEN_GIB,
    );
    let (mut reader, mut writer, worker_r, worker_w) = open_ipc_worker_transport();
    let task = tokio::spawn(worker.run(worker_r, worker_w));
    let _ = next_event(&mut reader).await;

    let _ = send_swap(&mut writer, &mut reader, "/models/ane-a", "ane-a").await;
    let _ = send_swap(&mut writer, &mut reader, "/models/mlx-qwen", "mlx-qwen").await;
    assert_eq!(ane_a_drops.load(Ordering::SeqCst), 0);

    writer
        .send_command(&WorkerCommand::UpdateMlxMemoryLimit {
            effective_mlx_memory_ceiling_bytes: SIX_GIB,
            configuration_generation: "gen-low".to_owned(),
        })
        .await
        .expect("limit update sends");
    loop {
        if matches!(
            next_event(&mut reader).await,
            WorkerEvent::MlxMemoryLimitChanged { .. }
        ) {
            break;
        }
    }
    assert_eq!(ane_a_drops.load(Ordering::SeqCst), 1);

    let _ = send_swap(&mut writer, &mut reader, "/models/ane-a", "ane-a").await;
    assert_eq!(factory_calls.load(Ordering::SeqCst), 3);

    close_worker_transport(writer, task).await;
}

struct DelayedProgressZeroGpuFactory {
    factory_calls: Arc<AtomicUsize>,
}

impl ModelFactory<ScriptedChatProcessor, ScriptedChatEngine> for DelayedProgressZeroGpuFactory {
    async fn create(
        &self,
        _model_directory: &str,
        _model_configuration: WorkerModelConfiguration,
    ) -> Result<ModelFactoryRuntime<ScriptedChatProcessor, ScriptedChatEngine>, String> {
        self.factory_calls.fetch_add(1, Ordering::SeqCst);
        let mut engine = ScriptedChatEngine::new();
        engine.reports_zero_mlx_gpu_memory = true;
        engine.scripted_load_delay = Some((
            Duration::from_millis(25),
            vec![
                engine_core::inference_engine::LoadProgressUpdate {
                    completed_units: 1,
                    total_units: 2,
                    elapsed_millis: 8_500,
                    stage: Some(ipc_protocol::ModelLoadStage::CompilingNeuralEngine),
                },
                engine_core::inference_engine::LoadProgressUpdate {
                    completed_units: 2,
                    total_units: 2,
                    elapsed_millis: 17_000,
                    stage: Some(ipc_protocol::ModelLoadStage::CompilingNeuralEngine),
                },
            ],
        ));
        Ok(ModelFactoryRuntime::autoregressive(
            ScriptedChatProcessor::new(),
            engine,
            EnginePlacement::CompleteResidencyFits,
        ))
    }
}

#[tokio::test]
async fn should_adopt_in_flight_zero_gpu_preload_forwarding_unit_progress_without_compiling_stage()
{
    let factory_calls = Arc::new(AtomicUsize::new(0));
    let worker = ScriptedFactoryWorker::idle_with_model_factory(
        DelayedProgressZeroGpuFactory {
            factory_calls: Arc::clone(&factory_calls),
        },
        TWENTY_SIX_GIB,
    );
    let (mut reader, mut writer, worker_r, worker_w) = open_ipc_worker_transport();
    let task = tokio::spawn(worker.run(worker_r, worker_w));
    let _ = next_event(&mut reader).await;

    writer
        .send_command(&WorkerCommand::WarmZeroGpuModels {
            targets: vec![ZeroGpuWarmTarget {
                model_directory: "/models/ane-cold".to_owned(),
                model_configuration: worker_model_configuration("ane-cold"),
            }],
        })
        .await
        .expect("warm command sends");
    tokio::time::sleep(Duration::from_millis(10)).await;

    writer
        .send_command(&WorkerCommand::SwapModel {
            model_directory: "/models/ane-cold".to_owned(),
            model_configuration: worker_model_configuration("ane-cold"),
        })
        .await
        .expect("swap command sends");

    let mut observed_completed_units = Vec::new();
    loop {
        match next_raw_event(&mut reader).await {
            WorkerEvent::ModelLoadInFlight {
                model_load_in_flight,
            } => {
                assert_eq!(
                    model_load_in_flight.stage, None,
                    "adopted preload must keep stage=None so UI never flashes Compiling"
                );
                if let Some(done) = model_load_in_flight.completed_units {
                    observed_completed_units.push(done);
                }
            }
            WorkerEvent::ModelSwapped { .. } => break,
            _ => {}
        }
    }
    assert_eq!(
        factory_calls.load(Ordering::SeqCst),
        1,
        "foreground SwapModel must adopt the in-flight preload instead of duplicating it"
    );
    assert!(
        observed_completed_units.contains(&2),
        "adopted preload must relay completed_units ticks to extend ModelLoadBudget, got {observed_completed_units:?}"
    );

    close_worker_transport(writer, task).await;
}
