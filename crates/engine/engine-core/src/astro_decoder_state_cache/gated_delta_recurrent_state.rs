use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

const GATED_DELTA_RECURRENT_OPERATION: &str =
    "fetch or allocate the in-memory gated-delta recurrent state";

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

/// Single owner for one gated-delta layer's recurrent state.
///
/// The recurrent state is always float32 and has shape
/// `[1, value_head_count, value_dimension, key_dimension]`. The empty state
/// allocates nothing; the first `current_or_zero` call materializes a zero
/// tensor of the requested shape. After the recurrent step runs, the layer
/// stores the next state with `set_next` (or `set_next_with_lazy_commit`
/// during draft-tree commit so consecutive tree rounds fuse the rank-`a`
/// update into the next tree walk's register prologue).
pub struct GatedDeltaRecurrentState {
    state: Option<MlxArray>,
    pending_lazy_commit: Option<PendingGatedDeltaRankACommit>,
    linear_value_head_count: i32,
    linear_value_head_dimension: i32,
    linear_key_head_dimension: i32,
}

/// Retained checkpoint of one gated-delta recurrent state tensor.
pub struct GatedDeltaRecurrentStateCheckpoint {
    state: Option<MlxArray>,
    pending_lazy_commit: Option<PendingGatedDeltaRankACommit>,
}

impl GatedDeltaRecurrentStateCheckpoint {
    /// Returns whether this checkpoint holds an initialized recurrent state.
    #[must_use]
    pub const fn is_present(&self) -> bool {
        self.state.is_some()
    }

    /// Clones this checkpoint by retaining the underlying MLX array handle.
    pub fn retain(&self) -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            state: self.state.as_ref().map(MlxArray::retain).transpose()?,
            pending_lazy_commit: self
                .pending_lazy_commit
                .as_ref()
                .map(PendingGatedDeltaRankACommit::retain)
                .transpose()?,
        })
    }
}

impl GatedDeltaRecurrentState {
    /// Creates empty recurrent state without allocating MLX arrays.
    ///
    /// Uses the Qwen3.5-MoE shape `[1, 32, 128, 128]` for the two GPU
    /// unit tests that exercise this owner in isolation. Production code
    /// should use `empty_with_shape` with config-derived dimensions.
    #[must_use]
    pub fn empty() -> Self {
        Self::empty_with_shape(32, 128, 128)
    }

    /// Creates empty recurrent state with config-derived dimensions, without
    /// allocating MLX arrays. The first `current_or_zero` call materializes a
    /// zero tensor of shape
    /// `[1, linear_value_head_count, linear_value_head_dimension, linear_key_head_dimension]`.
    #[must_use]
    pub fn empty_with_shape(
        linear_value_head_count: i32,
        linear_value_head_dimension: i32,
        linear_key_head_dimension: i32,
    ) -> Self {
        Self {
            state: None,
            pending_lazy_commit: None,
            linear_value_head_count,
            linear_value_head_dimension,
            linear_key_head_dimension,
        }
    }

    /// True when no MLX array has been allocated or restored yet.
    #[must_use]
    pub fn is_unallocated(&self) -> bool {
        self.state.is_none()
    }

    /// Returns the current recurrent state, allocating a zero tensor of the
    /// requested shape on first use. The caller takes a logical view: when the
    /// state already exists, the stored tensor is returned (it must be
    /// retained before mutation); when the state is absent, a fresh zero
    /// tensor is returned and stored.
    pub fn current_or_zero(&mut self, runtime: &MlxRuntime) -> Result<MlxArray, MlxRuntimeError> {
        self.pending_lazy_commit = None;
        match self.state.as_ref() {
            Some(existing_state) => {
                existing_state
                    .retain()
                    .map_err(|source| MlxRuntimeError::RuntimeOperation {
                        operation: GATED_DELTA_RECURRENT_OPERATION,
                        description: format!(
                            "failed to retain the existing recurrent state: {source}"
                        ),
                    })
            }
            None => {
                let recurrent_state_shape = [
                    1,
                    self.linear_value_head_count,
                    self.linear_value_head_dimension,
                    self.linear_key_head_dimension,
                ];
                let zero_state = runtime.zeros(&recurrent_state_shape, MlxDtype::Float32)?;
                self.state = Some(zero_state.retain()?);
                Ok(zero_state)
            }
        }
    }

    /// Stores the recurrent state produced by the gated-delta step. Replaces
    /// the previous state unconditionally.
    pub fn set_next(&mut self, next_state: MlxArray) {
        self.pending_lazy_commit = None;
        self.state = Some(next_state);
    }

    /// Stages both a lazy fallback materialized state (for non-tree callers,
    /// turn end, or persistence) and a `PendingGatedDeltaRankACommit` consumed
    /// by the next draft-tree round's prologue-fused verification kernel (`#3573`).
    pub fn set_next_with_lazy_commit(
        &mut self,
        fallback_materialized_state: MlxArray,
        pending: PendingGatedDeltaRankACommit,
    ) {
        self.state = Some(fallback_materialized_state);
        self.pending_lazy_commit = Some(pending);
    }

    /// Consumes and returns any pending rank-`a` draft-tree commit so the next
    /// tree pass can fold it directly in registers without evaluating the
    /// standalone fallback state tensor.
    pub fn take_pending_lazy_commit(&mut self) -> Option<PendingGatedDeltaRankACommit> {
        self.pending_lazy_commit.take()
    }

    /// Whether an unconsumed rank-`a` lazy commit is currently staged.
    #[must_use]
    pub const fn has_pending_lazy_commit(&self) -> bool {
        self.pending_lazy_commit.is_some()
    }

    /// Borrows the staged rank-`a` lazy commit without consuming it so callers
    /// can check dtype compatibility before taking ownership.
    #[must_use]
    pub const fn pending_lazy_commit(&self) -> Option<&PendingGatedDeltaRankACommit> {
        self.pending_lazy_commit.as_ref()
    }

    /// Read-only access to the current recurrent state. Used by the SSD
    /// astro SSD prompt cache bridge to snapshot recurrent state for persistence.
    #[must_use]
    pub fn state(&self) -> Option<&MlxArray> {
        self.state.as_ref()
    }

    #[must_use]
    /// Returns the logical payload bytes owned by the live recurrent state.
    pub fn payload_byte_count(&self) -> u64 {
        self.state
            .as_ref()
            .map_or(0, |state| state.byte_count() as u64)
    }

    /// Retains the current recurrent tensor for transactional rollback.
    pub fn checkpoint(&self) -> Result<GatedDeltaRecurrentStateCheckpoint, MlxRuntimeError> {
        Ok(GatedDeltaRecurrentStateCheckpoint {
            state: self.state.as_ref().map(MlxArray::retain).transpose()?,
            pending_lazy_commit: self
                .pending_lazy_commit
                .as_ref()
                .map(PendingGatedDeltaRankACommit::retain)
                .transpose()?,
        })
    }

    /// Restores a retained checkpoint.
    pub fn restore_checkpoint(&mut self, checkpoint: GatedDeltaRecurrentStateCheckpoint) {
        self.state = checkpoint.state;
        self.pending_lazy_commit = checkpoint.pending_lazy_commit;
    }

    /// Replaces the recurrent state from a restored SSD astro SSD prompt cache snapshot.
    /// Called by the SSD bridge after it has loaded the snapshot tensor.
    pub fn restore_from_snapshot(&mut self, restored_state: MlxArray) {
        self.pending_lazy_commit = None;
        self.state = Some(restored_state);
    }
}
