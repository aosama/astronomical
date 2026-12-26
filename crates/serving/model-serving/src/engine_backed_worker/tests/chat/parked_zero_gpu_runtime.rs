use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use ipc_protocol::{WorkerCommand, WorkerEvent, WorkerModelConfiguration};

use super::ipc_worker_transport::open_ipc_worker_transport;
use super::scripted_chat_test_doubles::{ScriptedChatEngine, ScriptedChatProcessor};
use super::scripted_model_factory_test_doubles::ScriptedFactoryWorker;
use super::support::{close_worker_transport, next_event, worker_model_configuration};
use crate::{EnginePlacement, ModelFactory, ModelFactoryRuntime};

const SIXTEEN_GIB: u64 = 16 * (1_u64 << 30);
const SIX_GIB: u64 = 6 * (1_u64 << 30);

struct MixedAneAndMlxFactory {
    factory_calls: Arc<AtomicUsize>,
    ane_a_drops: Arc<AtomicUsize>,
    ane_b_drops: Arc<AtomicUsize>,
    mlx_drops: Arc<AtomicUsize>,
    ane_a_cache_clears: Arc<AtomicUsize>,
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
) {
    loop {
        if matches!(next_event(reader).await, WorkerEvent::ModelSwapped { .. }) {
            break;
        }
    }
}

async fn send_swap<W: tokio::io::AsyncWrite + Unpin>(
    writer: &mut ipc_protocol::ProtocolWriter<W>,
    reader: &mut ipc_protocol::ProtocolReader<impl tokio::io::AsyncRead + Unpin>,
    directory: &str,
    model_id: &str,
) {
    writer
        .send_command(&WorkerCommand::SwapModel {
            model_directory: directory.to_owned(),
            model_configuration: worker_model_configuration(model_id),
        })
        .await
        .expect("swap command sends");
    drain_until_model_swapped(reader).await;
}

#[tokio::test]
async fn should_park_zero_gpu_runtime_across_mlx_swap_and_restore_without_recreating() {
    let factory_calls = Arc::new(AtomicUsize::new(0));
    let ane_a_drops = Arc::new(AtomicUsize::new(0));
    let mlx_drops = Arc::new(AtomicUsize::new(0));
    let ane_a_cache_clears = Arc::new(AtomicUsize::new(0));
    let worker = ScriptedFactoryWorker::idle_with_model_factory(
        MixedAneAndMlxFactory {
            factory_calls: Arc::clone(&factory_calls),
            ane_a_drops: Arc::clone(&ane_a_drops),
            ane_b_drops: Arc::new(AtomicUsize::new(0)),
            mlx_drops: Arc::clone(&mlx_drops),
            ane_a_cache_clears: Arc::clone(&ane_a_cache_clears),
        },
        SIXTEEN_GIB,
    );
    let (mut reader, mut writer, worker_r, worker_w) = open_ipc_worker_transport();
    let task = tokio::spawn(worker.run(worker_r, worker_w));
    assert!(matches!(
        next_event(&mut reader).await,
        WorkerEvent::Idle { .. }
    ));

    send_swap(&mut writer, &mut reader, "/models/ane-a", "ane-a").await;
    assert_eq!(factory_calls.load(Ordering::SeqCst), 1);

    send_swap(&mut writer, &mut reader, "/models/mlx-qwen", "mlx-qwen").await;
    assert_eq!(factory_calls.load(Ordering::SeqCst), 2);
    assert_eq!(
        ane_a_drops.load(Ordering::SeqCst),
        0,
        "ANE must stay parked"
    );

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

    send_swap(&mut writer, &mut reader, "/models/ane-a", "ane-a").await;
    assert_eq!(
        factory_calls.load(Ordering::SeqCst),
        2,
        "restoring parked ANE runtime must not invoke ModelFactory::create"
    );
    assert_eq!(mlx_drops.load(Ordering::SeqCst), 1, "outgoing MLX drops");

    close_worker_transport(writer, task).await;
}

#[tokio::test]
async fn should_evict_parked_zero_gpu_runtime_before_loading_a_different_zero_gpu_model() {
    let factory_calls = Arc::new(AtomicUsize::new(0));
    let ane_a_drops = Arc::new(AtomicUsize::new(0));
    let ane_b_drops = Arc::new(AtomicUsize::new(0));
    let worker = ScriptedFactoryWorker::idle_with_model_factory(
        MixedAneAndMlxFactory {
            factory_calls: Arc::clone(&factory_calls),
            ane_a_drops: Arc::clone(&ane_a_drops),
            ane_b_drops: Arc::clone(&ane_b_drops),
            mlx_drops: Arc::new(AtomicUsize::new(0)),
            ane_a_cache_clears: Arc::new(AtomicUsize::new(0)),
        },
        SIXTEEN_GIB,
    );
    let (mut reader, mut writer, worker_r, worker_w) = open_ipc_worker_transport();
    let task = tokio::spawn(worker.run(worker_r, worker_w));
    let _ = next_event(&mut reader).await;

    send_swap(&mut writer, &mut reader, "/models/ane-a", "ane-a").await;
    send_swap(&mut writer, &mut reader, "/models/mlx-qwen", "mlx-qwen").await;
    assert_eq!(ane_a_drops.load(Ordering::SeqCst), 0);

    send_swap(&mut writer, &mut reader, "/models/ane-b", "ane-b").await;
    assert_eq!(ane_a_drops.load(Ordering::SeqCst), 1);
    assert_eq!(ane_b_drops.load(Ordering::SeqCst), 0);
    assert_eq!(factory_calls.load(Ordering::SeqCst), 3);

    close_worker_transport(writer, task).await;
}

#[tokio::test]
async fn should_evict_parked_zero_gpu_runtime_when_memory_ceiling_drops_below_threshold() {
    let factory_calls = Arc::new(AtomicUsize::new(0));
    let ane_a_drops = Arc::new(AtomicUsize::new(0));
    let worker = ScriptedFactoryWorker::idle_with_model_factory(
        MixedAneAndMlxFactory {
            factory_calls: Arc::clone(&factory_calls),
            ane_a_drops: Arc::clone(&ane_a_drops),
            ane_b_drops: Arc::new(AtomicUsize::new(0)),
            mlx_drops: Arc::new(AtomicUsize::new(0)),
            ane_a_cache_clears: Arc::new(AtomicUsize::new(0)),
        },
        SIXTEEN_GIB,
    );
    let (mut reader, mut writer, worker_r, worker_w) = open_ipc_worker_transport();
    let task = tokio::spawn(worker.run(worker_r, worker_w));
    let _ = next_event(&mut reader).await;

    send_swap(&mut writer, &mut reader, "/models/ane-a", "ane-a").await;
    send_swap(&mut writer, &mut reader, "/models/mlx-qwen", "mlx-qwen").await;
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

    send_swap(&mut writer, &mut reader, "/models/ane-a", "ane-a").await;
    assert_eq!(factory_calls.load(Ordering::SeqCst), 3);

    close_worker_transport(writer, task).await;
}
