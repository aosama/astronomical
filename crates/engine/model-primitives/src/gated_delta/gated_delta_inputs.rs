//! Input structs for gated-delta recurrences and deferred rank-`a` draft-tree
//! commits, passed together so each kernel and fallback names them once.

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntimeError;

/// Borrowed views of one recurrence's inputs. The struct only groups them: it
/// holds no copy, so building one costs nothing and every field stays the
/// caller's own array, in the order the fused kernels take them.
#[derive(Clone, Copy)]
pub struct GatedDeltaInputs<'arrays> {
    pub queries: &'arrays MlxArray,
    pub keys: &'arrays MlxArray,
    pub values: &'arrays MlxArray,
    pub decays: &'arrays MlxArray,
    pub update_rates: &'arrays MlxArray,
    pub recurrent_state: &'arrays MlxArray,
}

impl<'arrays> GatedDeltaInputs<'arrays> {
    /// Groups borrowed recurrence tensors in the order the fused kernels take them.
    #[must_use]
    pub const fn new(
        queries: &'arrays MlxArray,
        keys: &'arrays MlxArray,
        values: &'arrays MlxArray,
        decays: &'arrays MlxArray,
        update_rates: &'arrays MlxArray,
        recurrent_state: &'arrays MlxArray,
    ) -> Self {
        Self {
            queries,
            keys,
            values,
            decays,
            update_rates,
            recurrent_state,
        }
    }
}

/// Deferred rank-`a` WY residual update recorded at draft-tree commit time
/// (`#3573`) so the next draft-tree round can fold it directly into its
/// register load prologue without a separate 60 MiB DRAM state read/write.
pub struct PendingGatedDeltaRankACommit {
    pub base_state: MlxArray,
    pub keys: MlxArray,
    pub decays: MlxArray,
    pub deltas: MlxArray,
    pub kept_rows: MlxArray,
}

impl PendingGatedDeltaRankACommit {
    /// Retains all five underlying MLX array handles for transactional rollback.
    pub fn retain(&self) -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            base_state: self.base_state.retain()?,
            keys: self.keys.retain()?,
            decays: self.decays.retain()?,
            deltas: self.deltas.retain()?,
            kept_rows: self.kept_rows.retain()?,
        })
    }
}
