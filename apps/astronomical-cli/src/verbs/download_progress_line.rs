//! The live model-download line CLI verbs show while `ModelLifecycle` fetches
//! their model: each report rewrites it in place on standard error.

use std::io::Write;

use crate::model_lifecycle::{ModelLifecycleError, ProgressSink};
use crate::{ModelLifecycle, RequiredCapability};

pub(crate) struct DownloadProgressLine<'a> {
    stderr: &'a mut dyn Write,
    has_written: bool,
}

impl<'a> DownloadProgressLine<'a> {
    pub(crate) fn new(stderr: &'a mut dyn Write) -> Self {
        Self {
            stderr,
            has_written: false,
        }
    }

    /// Ends a line that was written, so the next message starts on its own.
    pub(crate) fn finish(self) {
        if self.has_written {
            let _ = writeln!(self.stderr);
        }
    }
}

impl ProgressSink for DownloadProgressLine<'_> {
    fn report(&mut self, progress_line: &str) {
        self.has_written = true;
        let _ = write!(self.stderr, "\r{progress_line}");
        let _ = self.stderr.flush();
    }
}

/// Resolves and, if absent on disk, downloads a model matching `capability`
/// while writing in-place progress to `stderr`.
pub(crate) async fn prepare_model_with_stderr_progress(
    model_lifecycle: &ModelLifecycle,
    requested_model_id: Option<&str>,
    capability: RequiredCapability,
    stderr: &mut dyn Write,
) -> Result<String, ModelLifecycleError> {
    let mut download_progress = DownloadProgressLine::new(stderr);
    let prepared_model_id = model_lifecycle
        .prepare_model_id(requested_model_id, capability, &mut download_progress)
        .await?;
    download_progress.finish();
    Ok(prepared_model_id)
}
