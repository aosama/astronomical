//! Refresh callback invoked after download publication or model removal so
//! callers can update live discovery catalogs without coupling the store to
//! daemon state.

use std::error::Error;
use std::path::Path;

pub trait DownloadPublicationRefresh: Send + Sync {
    fn refresh(&self, published_directory: &Path) -> Result<(), Box<dyn Error + Send + Sync>>;

    /// Re-runs discovery after a published model was removed from disk, so the
    /// served model list and the worker's policies stop naming it. Required,
    /// not defaulted: a wrapper that forgot to forward it would leave a removed
    /// model requestable until the next restart.
    fn refresh_after_removal(&self) -> Result<(), Box<dyn Error + Send + Sync>>;
}
