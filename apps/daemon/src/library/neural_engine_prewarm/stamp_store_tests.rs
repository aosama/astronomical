use std::collections::BTreeSet;
use std::fs;

use tempfile::TempDir;

use super::{
    NEURAL_ENGINE_PREWARM_STAMPS_FILE_NAME, NeuralEnginePrewarmStamp,
    NeuralEnginePrewarmStampStore, compute_manifest_sha256,
};

fn sample_stamp(os_build: &str, manifest_sha256: &str) -> NeuralEnginePrewarmStamp {
    NeuralEnginePrewarmStamp {
        os_build_version: os_build.to_owned(),
        manifest_sha256: manifest_sha256.to_owned(),
        worker_executable_path:
            "/Applications/Astronomical.app/Contents/MacOS/astronomical-inference-worker".to_owned(),
        worker_signing_identity: Some("astronomical-inference-worker|ABCDE12345".to_owned()),
        prewarm_max_context_tier: config::BONSAI_ANE_DEFAULT_PREWARM_MAX_CONTEXT_TIER,
        completed_at_unix_millis: 1_700_000_000_000,
    }
}

#[test]
fn should_record_verify_invalidate_on_os_or_manifest_change_and_prune_stamps() {
    let state_dir = TempDir::new().expect("temp state dir should create");
    let store = NeuralEnginePrewarmStampStore::in_state_directory(state_dir.path());
    let stamp = sample_stamp("26B131", "abc123");

    assert!(!store.is_stamped_current("/models/bonsai", &stamp));

    store
        .record_completed("/models/bonsai".to_owned(), stamp.clone())
        .expect("stamp record should persist");
    assert!(store.is_stamped_current("/models/bonsai", &stamp));

    // macOS OS update invalidates the existing stamp.
    assert!(!store.is_stamped_current("/models/bonsai", &sample_stamp("26C10", "abc123")));
    // Re-packaged manifest invalidates the existing stamp.
    assert!(!store.is_stamped_current("/models/bonsai", &sample_stamp("26B131", "def456")));
    // Different worker executable identity invalidates the existing stamp.
    let mut dev_stamp = stamp.clone();
    dev_stamp.worker_executable_path =
        "/Applications/Astronomical Development.app/worker".to_owned();
    assert!(!store.is_stamped_current("/models/bonsai", &dev_stamp));
    // Different code-signing identity at the same executable path invalidates the stamp.
    let mut re_signed_stamp = stamp.clone();
    re_signed_stamp.worker_signing_identity =
        Some("dev.astronomical.app.development.astronomical-inference-worker|not set".to_owned());
    assert!(!store.is_stamped_current("/models/bonsai", &re_signed_stamp));
    // Raising the target context tier invalidates a stamp warmed to a narrower tier,
    // whereas a lower target tier stays satisfied by the wider prefix-subset stamp.
    let mut higher_tier_stamp = stamp.clone();
    higher_tier_stamp.prewarm_max_context_tier = 65_536;
    assert!(!store.is_stamped_current("/models/bonsai", &higher_tier_stamp));
    let mut lower_tier_stamp = stamp.clone();
    lower_tier_stamp.prewarm_max_context_tier = 16_384;
    assert!(store.is_stamped_current("/models/bonsai", &lower_tier_stamp));

    // Pruning drops removed models while keeping live ones.
    store
        .record_completed("/models/removed".to_owned(), stamp.clone())
        .expect("second stamp should persist");
    let live_keys = BTreeSet::from(["/models/bonsai".to_owned()]);
    store
        .prune_missing_models(&live_keys)
        .expect("pruning should succeed");
    assert!(store.is_stamped_current("/models/bonsai", &stamp));
    assert!(!store.is_stamped_current("/models/removed", &stamp));
}

#[test]
fn should_recover_cleanly_from_corrupt_or_future_version_stamp_ledger() {
    let state_dir = TempDir::new().expect("temp state dir should create");
    let stamp_path = state_dir
        .path()
        .join(NEURAL_ENGINE_PREWARM_STAMPS_FILE_NAME);
    fs::write(&stamp_path, b"{not valid json").expect("corrupt ledger should write");

    let store = NeuralEnginePrewarmStampStore::in_state_directory(state_dir.path());
    let stamp = sample_stamp("26B131", "abc123");
    assert!(!store.is_stamped_current("/models/bonsai", &stamp));

    store
        .record_completed("/models/bonsai".to_owned(), stamp.clone())
        .expect("recording over a corrupt ledger should recover atomically");
    assert!(store.is_stamped_current("/models/bonsai", &stamp));
}

#[test]
fn should_invalidate_legacy_stamp_missing_signing_identity_or_context_tier() {
    let state_dir = TempDir::new().expect("temp state dir should create");
    let stamp_path = state_dir
        .path()
        .join(NEURAL_ENGINE_PREWARM_STAMPS_FILE_NAME);
    let legacy_json = r#"{
      "version": 1,
      "entries": {
        "/models/bonsai": {
          "os_build_version": "26B131",
          "manifest_sha256": "abc123",
          "worker_executable_path": "/Applications/Astronomical.app/Contents/MacOS/astronomical-inference-worker",
          "completed_at_unix_millis": 1700000000000
        }
      }
    }"#;
    fs::write(&stamp_path, legacy_json).expect("legacy stamp should write");

    let store = NeuralEnginePrewarmStampStore::in_state_directory(state_dir.path());
    assert!(!store.is_stamped_current("/models/bonsai", &sample_stamp("26B131", "abc123")));

    // Legacy stamps without `prewarm_max_context_tier` deserialize as `0`, so they
    // must re-prewarm even when signing identity is absent.
    let mut unsigned_expected = sample_stamp("26B131", "abc123");
    unsigned_expected.worker_signing_identity = None;
    assert!(!store.is_stamped_current("/models/bonsai", &unsigned_expected));

    unsigned_expected.prewarm_max_context_tier = 0;
    assert!(store.is_stamped_current("/models/bonsai", &unsigned_expected));
}

#[test]
fn should_compute_manifest_sha256_and_fail_when_manifest_is_missing() {
    let model_dir = TempDir::new().expect("temp model dir should create");
    assert!(compute_manifest_sha256(model_dir.path()).is_err());

    fs::write(
        model_dir.path().join(config::BONSAI_ANE_MANIFEST_FILE_NAME),
        br#"{"format_version":1}"#,
    )
    .expect("manifest should write");
    let digest = compute_manifest_sha256(model_dir.path()).expect("digest should compute");
    assert_eq!(digest.len(), 64);
    assert!(digest.chars().all(|ch| ch.is_ascii_hexdigit()));
}
