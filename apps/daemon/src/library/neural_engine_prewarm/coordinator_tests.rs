use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use config::DiscoveredModel;
use ipc_protocol::ModelLoadInFlight;
use tempfile::TempDir;
use tokio::sync::{Notify, watch};

use super::{
    NeuralEnginePrewarmError, NeuralEnginePrewarmRunner, PrewarmFuture, run_prewarm_coordinator,
    should_defer_for_active_worker, wait_for_shutdown,
};
use crate::library::neural_engine_prewarm::stamp_store::{
    NeuralEnginePrewarmStamp, NeuralEnginePrewarmStampStore, canonical_path_key,
    compute_manifest_sha256,
};
use crate::{
    ResolvedRuntimeConfig, ResolvedRuntimeConfigResolver, WorkerActivity, WorkerHandle,
    WorkerHealthSnapshot,
};

struct RecordingRunner {
    invocations: Mutex<Vec<PathBuf>>,
    fail_once_for: Mutex<Option<PathBuf>>,
    signing_identity: Mutex<Option<String>>,
    completion_notify: Notify,
}

impl RecordingRunner {
    fn new() -> Self {
        Self {
            invocations: Mutex::new(Vec::new()),
            fail_once_for: Mutex::new(None),
            signing_identity: Mutex::new(None),
            completion_notify: Notify::new(),
        }
    }

    fn with_signing_identity(signing_identity: &str) -> Self {
        Self {
            invocations: Mutex::new(Vec::new()),
            fail_once_for: Mutex::new(None),
            signing_identity: Mutex::new(Some(signing_identity.to_owned())),
            completion_notify: Notify::new(),
        }
    }

    fn failing_for(model_directory: PathBuf) -> Self {
        Self {
            invocations: Mutex::new(Vec::new()),
            fail_once_for: Mutex::new(Some(model_directory)),
            signing_identity: Mutex::new(None),
            completion_notify: Notify::new(),
        }
    }

    fn invocation_count(&self) -> usize {
        self.invocations.lock().expect("lock").len()
    }

    async fn wait_for_invocations(&self, expected_count: usize) {
        tokio::time::timeout(Duration::from_secs(2), async {
            while self.invocation_count() < expected_count {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("expected prewarm invocations should complete in time");
    }
}

impl NeuralEnginePrewarmRunner for RecordingRunner {
    fn prewarm_model(
        &self,
        _worker_executable_path: PathBuf,
        model_directory: PathBuf,
        _worker_handle: WorkerHandle,
        _shutdown_receiver: watch::Receiver<bool>,
    ) -> PrewarmFuture {
        self.invocations
            .lock()
            .expect("lock")
            .push(model_directory.clone());
        let should_fail = self
            .fail_once_for
            .lock()
            .expect("lock")
            .as_ref()
            .is_some_and(|path| path == &model_directory);
        self.completion_notify.notify_waiters();
        Box::pin(async move {
            if should_fail {
                Err(NeuralEnginePrewarmError::SubprocessFailed {
                    exit_status: "exit status: 1".to_owned(),
                    stderr_tail: "simulated compile error".to_owned(),
                })
            } else {
                Ok(())
            }
        })
    }

    fn worker_signing_identity(&self, _worker_executable_path: &Path) -> Option<String> {
        self.signing_identity.lock().expect("lock").clone()
    }
}

fn write_manifest(model_dir: &Path, body: &str) {
    fs::create_dir_all(model_dir).expect("model dir should create");
    fs::write(
        model_dir.join(config::BONSAI_ANE_MANIFEST_FILE_NAME),
        body.as_bytes(),
    )
    .expect("manifest should write");
}

fn discovered_bonsai_ane(model_id: &str, model_dir: &Path) -> DiscoveredModel {
    let mut model = crate::library::discovered_model_test_support::discovered_chat_model(
        model_id,
        None,
        "local",
        &model_dir.to_string_lossy(),
    );
    model.model_family = config::BONSAI_ANE_MODEL_FAMILY;
    model
}

const TEST_WORKER_PATH: &str =
    "/Applications/Astronomical.app/Contents/MacOS/astronomical-inference-worker";

fn resolved_config_with_models(
    home_dir: &Path,
    models: Vec<DiscoveredModel>,
) -> Arc<RwLock<ResolvedRuntimeConfig>> {
    let mut base = ResolvedRuntimeConfigResolver::for_development_home_directory(
        home_dir.to_path_buf(),
        PathBuf::from(TEST_WORKER_PATH),
    )
    .load()
    .expect("default test runtime config should resolve");
    base.discovered_models = models;
    Arc::new(RwLock::new(base))
}

fn expected_stamp_for(
    model_dir: &Path,
    os_build_version: &str,
    completed_at_unix_millis: u64,
) -> NeuralEnginePrewarmStamp {
    NeuralEnginePrewarmStamp {
        os_build_version: os_build_version.to_owned(),
        manifest_sha256: compute_manifest_sha256(model_dir).expect("manifest sha256"),
        worker_executable_path: canonical_path_key(Path::new(TEST_WORKER_PATH)),
        worker_signing_identity: None,
        prewarm_max_context_tier: config::BONSAI_ANE_DEFAULT_PREWARM_MAX_CONTEXT_TIER,
        completed_at_unix_millis,
    }
}

struct SpawnedPrewarmHarness {
    _temp: TempDir,
    reloadable_config: Arc<RwLock<ResolvedRuntimeConfig>>,
    stamp_store: NeuralEnginePrewarmStampStore,
    wakeup_notify: Arc<Notify>,
    in_flight_model_id: Arc<RwLock<Option<String>>>,
    shutdown_tx: watch::Sender<bool>,
    task: tokio::task::JoinHandle<()>,
}

impl SpawnedPrewarmHarness {
    fn start(
        temp: TempDir,
        models: Vec<DiscoveredModel>,
        os_build_version: &str,
        runner: Arc<dyn NeuralEnginePrewarmRunner>,
        preseed_stamp: Option<(&Path, NeuralEnginePrewarmStamp)>,
    ) -> Self {
        let state_dir = temp.path().join("state");
        let reloadable_config = resolved_config_with_models(temp.path(), models);
        let stamp_store = NeuralEnginePrewarmStampStore::in_state_directory(&state_dir);
        if let Some((model_dir, stamp)) = preseed_stamp {
            stamp_store
                .record_completed(canonical_path_key(model_dir), stamp)
                .expect("preseed stamp should persist");
        }
        let wakeup_notify = Arc::new(Notify::new());
        let in_flight_model_id = Arc::new(RwLock::new(None));
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let task = tokio::spawn(run_prewarm_coordinator(
            Arc::clone(&reloadable_config),
            WorkerHandle::unavailable(),
            stamp_store.clone(),
            os_build_version.to_owned(),
            Arc::clone(&wakeup_notify),
            Arc::clone(&in_flight_model_id),
            shutdown_rx,
            runner,
            Duration::from_millis(10),
        ));
        Self {
            _temp: temp,
            reloadable_config,
            stamp_store,
            wakeup_notify,
            in_flight_model_id,
            shutdown_tx,
            task,
        }
    }

    async fn shutdown(self) -> TempDir {
        self.shutdown_tx.send(true).expect("shutdown send");
        self.task.await.expect("coordinator should stop cleanly");
        self._temp
    }
}

#[tokio::test]
async fn should_prewarm_on_startup_skip_when_stamped_and_pick_up_newly_downloaded_model() {
    let temp = TempDir::new().expect("temp dir should create");
    let first_model_dir = temp.path().join("bonsai-a");
    let second_model_dir = temp.path().join("bonsai-b");
    write_manifest(&first_model_dir, r#"{"format_version":1,"v":1}"#);
    let runner = Arc::new(RecordingRunner::new());
    let harness = SpawnedPrewarmHarness::start(
        temp,
        vec![discovered_bonsai_ane("bonsai-a", &first_model_dir)],
        "26B131",
        Arc::clone(&runner) as Arc<dyn NeuralEnginePrewarmRunner>,
        None,
    );

    runner.wait_for_invocations(1).await;
    // Waking again without changes must not re-run the stamped model.
    harness.wakeup_notify.notify_one();
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert_eq!(runner.invocation_count(), 1);

    // Simulating a newly downloaded bonsai_ane model triggers background prewarm.
    write_manifest(&second_model_dir, r#"{"format_version":1,"v":2}"#);
    {
        let mut config_guard = harness.reloadable_config.write().expect("lock");
        config_guard
            .discovered_models
            .push(discovered_bonsai_ane("bonsai-b", &second_model_dir));
    }
    harness.wakeup_notify.notify_one();
    runner.wait_for_invocations(2).await;

    let stamp_store = harness.stamp_store.clone();
    let _temp = harness.shutdown().await;
    assert!(stamp_store.is_stamped_current(
        &canonical_path_key(&first_model_dir),
        &expected_stamp_for(&first_model_dir, "26B131", 0),
    ));
}

#[tokio::test]
async fn should_re_prewarm_installed_models_after_macos_os_update() {
    let temp = TempDir::new().expect("temp dir should create");
    let first_model_dir = temp.path().join("bonsai-a");
    let second_model_dir = temp.path().join("bonsai-b");
    write_manifest(&first_model_dir, r#"{"format_version":1,"v":1}"#);
    write_manifest(&second_model_dir, r#"{"format_version":1,"v":2}"#);
    let old_os_stamp = expected_stamp_for(&first_model_dir, "26B131", 1_700_000_000_000);
    let runner_after_os_update = Arc::new(RecordingRunner::new());
    let harness = SpawnedPrewarmHarness::start(
        temp,
        vec![
            discovered_bonsai_ane("bonsai-a", &first_model_dir),
            discovered_bonsai_ane("bonsai-b", &second_model_dir),
        ],
        "26C10",
        Arc::clone(&runner_after_os_update) as Arc<dyn NeuralEnginePrewarmRunner>,
        Some((&first_model_dir, old_os_stamp)),
    );

    runner_after_os_update.wait_for_invocations(2).await;
    harness.shutdown().await;
}

#[tokio::test]
async fn should_not_spin_in_a_retry_loop_when_a_model_prewarm_fails() {
    let temp = TempDir::new().expect("temp dir should create");
    let broken_model_dir = temp.path().join("bonsai-broken");
    write_manifest(&broken_model_dir, r#"{"format_version":1}"#);
    let runner = Arc::new(RecordingRunner::failing_for(broken_model_dir.clone()));
    let harness = SpawnedPrewarmHarness::start(
        temp,
        vec![discovered_bonsai_ane("bonsai-broken", &broken_model_dir)],
        "26B131",
        Arc::clone(&runner) as Arc<dyn NeuralEnginePrewarmRunner>,
        None,
    );

    runner.wait_for_invocations(1).await;
    // Additional wakeups must not retry the same failed manifest in this session.
    harness.wakeup_notify.notify_one();
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert_eq!(runner.invocation_count(), 1);
    harness.shutdown().await;
}

#[test]
fn should_defer_whenever_the_live_worker_is_loading_active_or_holding_an_ane_model() {
    let ane_ids: std::collections::BTreeSet<String> =
        ["bonsai-a".to_owned(), "bonsai-b".to_owned()]
            .into_iter()
            .collect();
    let mut snapshot = WorkerHealthSnapshot::ready_without_model(0);
    // An idle MLX GPU model does not block prewarming a pure-ANE bundle.
    snapshot.ready_model_id = Some("qwen4-mlx".to_owned());
    assert!(!should_defer_for_active_worker(&snapshot, &ane_ids));

    // A resident pure-ANE model defers external prewarm so its in-process
    // background warmup and `aned` cache entries are not evicted.
    snapshot.ready_model_id = Some("bonsai-a".to_owned());
    assert!(should_defer_for_active_worker(&snapshot, &ane_ids));

    // Any active generation defers background prewarm.
    snapshot.ready_model_id = Some("qwen4-mlx".to_owned());
    snapshot.activity = WorkerActivity::Generating;
    assert!(should_defer_for_active_worker(&snapshot, &ane_ids));

    // Any model load in flight defers background prewarm even while idle.
    snapshot.activity = WorkerActivity::Idle;
    snapshot.model_load_in_flight = Some(ModelLoadInFlight::for_model("bonsai-b"));
    assert!(should_defer_for_active_worker(&snapshot, &ane_ids));
}

struct YieldOnceThenSucceedRunner {
    attempts: std::sync::atomic::AtomicUsize,
    gate: Option<(Arc<Notify>, Arc<Notify>)>,
}

impl NeuralEnginePrewarmRunner for YieldOnceThenSucceedRunner {
    fn prewarm_model(
        &self,
        _worker_executable_path: PathBuf,
        _model_directory: PathBuf,
        _worker_handle: WorkerHandle,
        _shutdown_receiver: watch::Receiver<bool>,
    ) -> PrewarmFuture {
        let attempt = self
            .attempts
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let gate = self.gate.clone();
        Box::pin(async move {
            if let Some((entered, release)) = gate {
                entered.notify_waiters();
                release.notified().await;
            }
            if attempt == 0 {
                Err(NeuralEnginePrewarmError::YieldedToLiveRequest)
            } else {
                Ok(())
            }
        })
    }
}

#[tokio::test]
async fn should_defer_and_retry_without_recording_failure_when_prewarm_yields_to_live_request() {
    let temp = TempDir::new().expect("temp dir should create");
    let model_dir = temp.path().join("bonsai-yielded");
    write_manifest(&model_dir, r#"{"format_version":1}"#);
    let runner = Arc::new(YieldOnceThenSucceedRunner {
        attempts: std::sync::atomic::AtomicUsize::new(0),
        gate: None,
    });
    let harness = SpawnedPrewarmHarness::start(
        temp,
        vec![discovered_bonsai_ane("bonsai-yielded", &model_dir)],
        "26B131",
        Arc::clone(&runner) as Arc<dyn NeuralEnginePrewarmRunner>,
        None,
    );

    tokio::time::timeout(Duration::from_secs(2), async {
        while runner.attempts.load(std::sync::atomic::Ordering::SeqCst) < 2 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("yielded prewarm should defer and retry cleanly once idle");

    let expected_stamp = expected_stamp_for(&model_dir, "26B131", 0);
    tokio::time::timeout(Duration::from_secs(2), async {
        while !harness
            .stamp_store
            .is_stamped_current(&canonical_path_key(&model_dir), &expected_stamp)
        {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("retried prewarm should record completion stamp");
    harness.shutdown().await;
}

struct ShutdownCancellingRunner {
    started: Arc<Notify>,
}

impl NeuralEnginePrewarmRunner for ShutdownCancellingRunner {
    fn prewarm_model(
        &self,
        _worker_executable_path: PathBuf,
        _model_directory: PathBuf,
        _worker_handle: WorkerHandle,
        mut shutdown_receiver: watch::Receiver<bool>,
    ) -> PrewarmFuture {
        let started = Arc::clone(&self.started);
        Box::pin(async move {
            started.notify_one();
            wait_for_shutdown(&mut shutdown_receiver).await;
            Err(NeuralEnginePrewarmError::ShutdownRequested)
        })
    }
}

#[tokio::test]
async fn should_stop_cleanly_without_recording_stamp_when_shutdown_cancels_prewarm() {
    let temp = TempDir::new().expect("temp dir should create");
    let model_dir = temp.path().join("bonsai-cancelled");
    write_manifest(&model_dir, r#"{"format_version":1}"#);
    let started = Arc::new(Notify::new());
    let runner = Arc::new(ShutdownCancellingRunner {
        started: Arc::clone(&started),
    });
    let harness = SpawnedPrewarmHarness::start(
        temp,
        vec![discovered_bonsai_ane("bonsai-cancelled", &model_dir)],
        "26B131",
        runner as Arc<dyn NeuralEnginePrewarmRunner>,
        None,
    );

    started.notified().await;
    // Spurious `false` updates must not trigger shutdown cancellation.
    harness.shutdown_tx.send(false).expect("false send");
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(!harness.task.is_finished());

    let stamp_store = harness.stamp_store.clone();
    let _temp = harness.shutdown().await;
    assert!(!stamp_store.is_stamped_current(
        &canonical_path_key(&model_dir),
        &expected_stamp_for(&model_dir, "26B131", 0),
    ));
}

#[tokio::test]
async fn should_skip_candidate_missing_manifest_and_prewarm_valid_sibling() {
    let temp = TempDir::new().expect("temp dir should create");
    let missing_manifest_dir = temp.path().join("bonsai-missing");
    fs::create_dir_all(&missing_manifest_dir).expect("missing manifest dir should create");
    let valid_model_dir = temp.path().join("bonsai-valid");
    write_manifest(&valid_model_dir, r#"{"format_version":1}"#);
    let runner = Arc::new(RecordingRunner::new());
    let harness = SpawnedPrewarmHarness::start(
        temp,
        vec![
            discovered_bonsai_ane("bonsai-missing", &missing_manifest_dir),
            discovered_bonsai_ane("bonsai-valid", &valid_model_dir),
        ],
        "26B131",
        Arc::clone(&runner) as Arc<dyn NeuralEnginePrewarmRunner>,
        None,
    );

    runner.wait_for_invocations(1).await;
    harness.shutdown().await;
    assert_eq!(
        *runner.invocations.lock().expect("lock"),
        vec![valid_model_dir]
    );
}

#[tokio::test]
async fn should_re_prewarm_when_worker_signing_identity_changes_at_same_path() {
    let temp = TempDir::new().expect("temp dir should create");
    let model_dir = temp.path().join("bonsai-dev");
    write_manifest(&model_dir, r#"{"format_version":1}"#);
    let mut old_uuid_stamp = expected_stamp_for(&model_dir, "26B131", 1_700_000_000_000);
    old_uuid_stamp.worker_signing_identity =
        Some("astronomical-inference-worker-55554944deadbeef0000111122223333|not set".to_owned());

    let stable_identity = "dev.astronomical.app.development.astronomical-inference-worker|not set";
    let runner = Arc::new(RecordingRunner::with_signing_identity(stable_identity));
    let harness = SpawnedPrewarmHarness::start(
        temp,
        vec![discovered_bonsai_ane("bonsai-dev", &model_dir)],
        "26B131",
        Arc::clone(&runner) as Arc<dyn NeuralEnginePrewarmRunner>,
        Some((&model_dir, old_uuid_stamp)),
    );

    runner.wait_for_invocations(1).await;
    // Subsequent wakeups with the same stable signing identity must skip prewarm.
    harness.wakeup_notify.notify_one();
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert_eq!(runner.invocation_count(), 1);

    let stamp_store = harness.stamp_store.clone();
    let _temp = harness.shutdown().await;
    let mut expected_stable_stamp = expected_stamp_for(&model_dir, "26B131", 0);
    expected_stable_stamp.worker_signing_identity = Some(stable_identity.to_owned());
    assert!(
        stamp_store.is_stamped_current(&canonical_path_key(&model_dir), &expected_stable_stamp,)
    );
}

#[tokio::test]
async fn should_re_prewarm_when_default_max_context_tier_rises_above_existing_stamp() {
    let temp = TempDir::new().expect("temp dir should create");
    let model_dir = temp.path().join("bonsai-4k-stamped");
    write_manifest(&model_dir, r#"{"format_version":1}"#);
    let mut prior_4k_stamp = expected_stamp_for(&model_dir, "26B131", 1_700_000_000_000);
    prior_4k_stamp.prewarm_max_context_tier = 4_096;

    let runner = Arc::new(RecordingRunner::new());
    let harness = SpawnedPrewarmHarness::start(
        temp,
        vec![discovered_bonsai_ane("bonsai-4k-stamped", &model_dir)],
        "26B131",
        Arc::clone(&runner) as Arc<dyn NeuralEnginePrewarmRunner>,
        Some((&model_dir, prior_4k_stamp)),
    );

    runner.wait_for_invocations(1).await;
    // Once upgraded to 8K, subsequent wakeups must skip prewarm cleanly.
    harness.wakeup_notify.notify_one();
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert_eq!(runner.invocation_count(), 1);

    let stamp_store = harness.stamp_store.clone();
    let _temp = harness.shutdown().await;
    assert!(stamp_store.is_stamped_current(
        &canonical_path_key(&model_dir),
        &expected_stamp_for(&model_dir, "26B131", 0),
    ));
}

#[tokio::test]
async fn should_return_immediately_from_wait_for_shutdown_when_already_signaled() {
    let (_shutdown_tx, mut shutdown_rx) = watch::channel(true);
    tokio::time::timeout(
        Duration::from_millis(50),
        wait_for_shutdown(&mut shutdown_rx),
    )
    .await
    .expect("already-signaled shutdown must resolve immediately");
}

#[tokio::test]
async fn should_publish_in_flight_model_id_during_prewarm_and_clear_on_yield() {
    let temp = TempDir::new().expect("temp dir");
    let model_dir = temp.path().join("bonsai-live");
    write_manifest(&model_dir, r#"{"format_version":1}"#);
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let entered_wait = entered.notified();
    let runner: Arc<dyn NeuralEnginePrewarmRunner> = Arc::new(YieldOnceThenSucceedRunner {
        attempts: std::sync::atomic::AtomicUsize::new(0),
        gate: Some((Arc::clone(&entered), Arc::clone(&release))),
    });

    let harness = SpawnedPrewarmHarness::start(
        temp,
        vec![discovered_bonsai_ane("bonsai-live", &model_dir)],
        "26B131",
        runner,
        None,
    );
    tokio::time::timeout(Duration::from_secs(2), entered_wait)
        .await
        .expect("prewarm enters");
    assert_eq!(
        harness.in_flight_model_id.read().expect("lock").as_deref(),
        Some("bonsai-live")
    );

    let in_flight_ref = Arc::clone(&harness.in_flight_model_id);
    let shutdown_future = harness.shutdown();
    release.notify_waiters();
    let _temp = shutdown_future.await;
    assert_eq!(*in_flight_ref.read().expect("lock"), None);
}
