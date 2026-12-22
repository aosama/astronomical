use std::ops::Deref;
#[cfg(target_os = "macos")]
use std::path::PathBuf;

use mlx_bridge::MlxBindingsContext;

use crate::MlxMemoryLimits;

/// Process-global official MLX C runtime configured for one isolated worker.
///
/// The runtime is Astronomical policy over the bindings context: it owns the
/// memory-limit enforcement and the metallib path selection, and it composes
/// the bindings context (`MlxBindingsContext`) that carries the GPU stream and
/// the linked upstream version. Operation wrappers live on the context; this
/// dereferences to it so policy and operations read as one runtime surface.
#[derive(Debug)]
pub struct MlxRuntime {
    pub(super) context: MlxBindingsContext,
    pub(super) memory_limits: MlxMemoryLimits,
    #[cfg(target_os = "macos")]
    pub(super) metallib_path: PathBuf,
}

impl Deref for MlxRuntime {
    type Target = MlxBindingsContext;

    /// Deliberate ownership deref, not a compatibility alias: the policy owner
    /// IS a configured bindings context plus Astronomical policy, so operation
    /// calls read identically on both sides of the ownership boundary.
    fn deref(&self) -> &Self::Target {
        &self.context
    }
}
