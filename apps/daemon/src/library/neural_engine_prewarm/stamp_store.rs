//! Durable ledger recording which `bonsai_ane` bundles have already been
//! pre-specialized for the current macOS build, bundle manifest, worker
//! executable and signing identity, and default prewarm context tier.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const STAMP_LEDGER_VERSION: u32 = 1;
pub(super) const NEURAL_ENGINE_PREWARM_STAMPS_FILE_NAME: &str = "neural-engine-prewarm-stamps.json";

/// Identity of one completed Neural Engine pre-specialization pass.
///
/// Any change to `os_build_version` (macOS update), `manifest_sha256`
/// (re-packaged or replaced bundle), `worker_executable_path` (different
/// app bundle / `coreml_model_cache` namespace), `worker_signing_identity`
/// (code-signing identifier or team governing `aned` / `coreml_model_cache`),
/// or a higher required `prewarm_max_context_tier` invalidates the stamp.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub(super) struct NeuralEnginePrewarmStamp {
    pub os_build_version: String,
    pub manifest_sha256: String,
    pub worker_executable_path: String,
    #[serde(default)]
    pub worker_signing_identity: Option<String>,
    /// Highest context tier pre-specialized by this pass (`0` for legacy stamps
    /// written before tier tracking, which forces one incremental pass to warm
    /// newly added default tiers such as `ctx32768`).
    #[serde(default)]
    pub prewarm_max_context_tier: usize,
    pub completed_at_unix_millis: u64,
}

impl NeuralEnginePrewarmStamp {
    pub(super) fn matches_expected(&self, expected: &Self) -> bool {
        // Context tiers are strict prefix subsets (`8K ⊂ 16K ⊂ 32K ⊂ ...`), so
        // a stored pass that already warmed at least `expected`'s ceiling keeps
        // every lower tier warm while raising the default ceiling invalidates
        // legacy (`0`) and narrower stamps.
        self.os_build_version == expected.os_build_version
            && self.manifest_sha256 == expected.manifest_sha256
            && self.worker_executable_path == expected.worker_executable_path
            && self.worker_signing_identity == expected.worker_signing_identity
            && self.prewarm_max_context_tier >= expected.prewarm_max_context_tier
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
struct NeuralEnginePrewarmStampLedger {
    version: u32,
    entries: BTreeMap<String, NeuralEnginePrewarmStamp>,
}

impl Default for NeuralEnginePrewarmStampLedger {
    fn default() -> Self {
        Self {
            version: STAMP_LEDGER_VERSION,
            entries: BTreeMap::new(),
        }
    }
}

/// Persists pre-specialization stamps atomically in the daemon state directory.
#[derive(Clone, Debug)]
pub(super) struct NeuralEnginePrewarmStampStore {
    file_path: PathBuf,
}

impl NeuralEnginePrewarmStampStore {
    pub(super) fn in_state_directory(state_directory: &Path) -> Self {
        Self {
            file_path: state_directory.join(NEURAL_ENGINE_PREWARM_STAMPS_FILE_NAME),
        }
    }

    pub(super) fn is_stamped_current(
        &self,
        model_key: &str,
        expected: &NeuralEnginePrewarmStamp,
    ) -> bool {
        let ledger = self.load_or_empty();
        ledger
            .entries
            .get(model_key)
            .is_some_and(|stored| stored.matches_expected(expected))
    }

    pub(super) fn record_completed(
        &self,
        model_key: String,
        stamp: NeuralEnginePrewarmStamp,
    ) -> io::Result<()> {
        let mut ledger = self.load_or_empty();
        ledger.entries.insert(model_key, stamp);
        self.save_atomically(&ledger)
    }

    pub(super) fn prune_missing_models(
        &self,
        live_model_keys: &BTreeSet<String>,
    ) -> io::Result<()> {
        if !self.file_path.is_file() {
            return Ok(());
        }
        let mut ledger = self.load_or_empty();
        let before_count = ledger.entries.len();
        ledger
            .entries
            .retain(|model_key, _| live_model_keys.contains(model_key));
        if ledger.entries.len() != before_count {
            self.save_atomically(&ledger)?;
        }
        Ok(())
    }

    fn load_or_empty(&self) -> NeuralEnginePrewarmStampLedger {
        let Ok(raw_bytes) = fs::read(&self.file_path) else {
            return NeuralEnginePrewarmStampLedger::default();
        };
        match serde_json::from_slice::<NeuralEnginePrewarmStampLedger>(&raw_bytes) {
            Ok(ledger) if ledger.version == STAMP_LEDGER_VERSION => ledger,
            Ok(_) | Err(_) => {
                tracing::warn!(
                    stamp_file = %self.file_path.display(),
                    "ignoring unreadable or outdated Neural Engine prewarm stamp ledger"
                );
                NeuralEnginePrewarmStampLedger::default()
            }
        }
    }

    fn save_atomically(&self, ledger: &NeuralEnginePrewarmStampLedger) -> io::Result<()> {
        if let Some(parent_directory) = self.file_path.parent() {
            fs::create_dir_all(parent_directory)?;
        }
        let serialized_bytes = serde_json::to_vec_pretty(ledger).map_err(io::Error::other)?;
        let temporary_path = self.file_path.with_extension("json.tmp");
        fs::write(&temporary_path, serialized_bytes)?;
        fs::rename(&temporary_path, &self.file_path)
    }
}

/// Computes the canonical ledger key for a filesystem path.
pub(super) fn canonical_path_key(path: &Path) -> String {
    fs::canonicalize(path)
        .unwrap_or_else(|_| path.to_path_buf())
        .to_string_lossy()
        .into_owned()
}

/// Computes the lowercase SHA-256 hex digest of `astronomical-ane-model.json`
/// inside `model_directory`.
pub(super) fn compute_manifest_sha256(model_directory: &Path) -> io::Result<String> {
    let manifest_bytes = fs::read(model_directory.join(config::BONSAI_ANE_MANIFEST_FILE_NAME))?;
    let digest = Sha256::digest(&manifest_bytes);
    Ok(lowercase_hex::encode_lowercase_hex(digest.as_slice()))
}

#[cfg(test)]
#[path = "stamp_store_tests.rs"]
mod tests;
