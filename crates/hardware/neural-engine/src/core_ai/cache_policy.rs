//! `AIModelCache` retention policy and specialization options for macOS 27+
//! `CoreAI.framework`.
//!
//! Unlike Core ML's system-managed `coreml_model_cache` (which macOS `aned`
//! evicts around `~3.50 GB` per application), `CoreAI` supports
//! `AIModelCache.Policy.persistent`, keeping specialized Neural Engine assets
//! across launches without background storage-pressure eviction until the
//! owning application deletes the bookmark or the source `.aimodel` changes.

use super::error::CoreAiError;
use super::native_calls::delete_bookmark_entry;

/// Retention policy passed to `AIModel.specialize(contentsOf:options:cache:cachePolicy:)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoreAiCachePolicy {
    /// Standard system-managed purge policy (`AIModelCache.Policy.default`).
    Default,
    /// Persistent retention across launches (`AIModelCache.Policy.persistent`),
    /// exempt from automatic storage-pressure eviction.
    Persistent,
}

/// Configuration controlling how a portable `.aimodel` is specialized into
/// `AIModelCache` on macOS 27+.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreAiSpecializationConfig {
    pub cache_policy: CoreAiCachePolicy,
    pub prefer_neural_engine: bool,
    /// Optional macOS App Group identifier (`AIModelCache(appGroup:)`) allowing
    /// the daemon and inference worker to share one persistent specialization
    /// cache inside the Mac App Store sandbox.
    pub app_group_identifier: Option<String>,
}

impl Default for CoreAiSpecializationConfig {
    fn default() -> Self {
        Self {
            cache_policy: CoreAiCachePolicy::Persistent,
            prefer_neural_engine: true,
            app_group_identifier: None,
        }
    }
}

/// Removes a previously specialized `CoreAI` cache entry referenced by its
/// `AIModel.bookmarkData` bytes.
pub fn delete_cached_bookmark(bookmark_data: &[u8]) -> Result<(), CoreAiError> {
    delete_bookmark_entry(bookmark_data)
}
