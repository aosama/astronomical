use serde::{Deserialize, Serialize};

use crate::WorkerModelConfiguration;

/// One zero-GPU Neural Engine model candidate eligible for silent background
/// in-memory warming and parking inside an idle worker process (issue #3547).
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ZeroGpuWarmTarget {
    /// Canonical filesystem directory holding the zero-GPU model bundle.
    pub model_directory: String,
    /// Fully resolved worker execution policy matching foreground `SwapModel`.
    pub model_configuration: WorkerModelConfiguration,
}
