//! Whether the limit a model was loaded under holds it whole.
//!
//! Derived directly from the memory governor's own accounts (limit less core
//! weights, margin, probed MLX working buffers, `mlx_buffer_cache` room, and
//! any system wired reserve) so startup placement and runtime serving share
//! one piece of arithmetic (issue #2679). One engine serves either way; the
//! placement settles the prompt chunk size and reports how the load started.

use crate::admission::complete_residency::CompleteResidencyDecision;
use crate::ledger::{LedgerAccounts, LedgerPhase, MemoryGovernor, ModelMemoryShape};
use crate::reclamation::ExpertMemoryAdmissionError;

/// Why the loaded engine holds its current placement.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EnginePlacement {
    /// The startup limit holds the whole model: every expert of a sparse
    /// model, or every text weight of a dense one.
    CompleteResidencyFits,
    /// The startup limit does not hold the whole model, so part of it is
    /// read from the SSD as it is needed.
    CompleteResidencyDoesNotFit {
        /// Bytes short of complete residency plus its required headroom at
        /// the startup ceiling.
        shortfall_bytes: u64,
    },
}

impl EnginePlacement {
    /// Derives startup placement directly from the memory governor's composed
    /// `ReadingPrompt` and `WritingReply` accounts so startup placement and
    /// runtime serving never disagree near the memory ceiling (issue #2679).
    #[must_use]
    pub const fn from_governor_accounts(
        model_shape: &ModelMemoryShape,
        reading_prompt_accounts: &LedgerAccounts,
        writing_reply_accounts: &LedgerAccounts,
    ) -> Self {
        let reading_shortfall_bytes =
            complete_residency_shortfall_bytes(model_shape, reading_prompt_accounts);
        let writing_shortfall_bytes =
            complete_residency_shortfall_bytes(model_shape, writing_reply_accounts);
        let shortfall_bytes = if reading_shortfall_bytes > writing_shortfall_bytes {
            reading_shortfall_bytes
        } else {
            writing_shortfall_bytes
        };
        if shortfall_bytes == 0 {
            Self::CompleteResidencyFits
        } else {
            Self::CompleteResidencyDoesNotFit { shortfall_bytes }
        }
    }

    /// Pre-load placement seed before MLX layer working buffers have been
    /// probed on the GPU: composes the exact same `MemoryGovernor` ledger with
    /// zero working buffers so startup never uses a second reserve formula.
    /// Once loading finishes probing, [`MemoryGovernor::startup_engine_placement`]
    /// settles the final placement with the measured working buffers and wired
    /// reserve.
    #[must_use]
    pub fn from_unprobed_governor_limit(limit_bytes: u64, model_shape: ModelMemoryShape) -> Self {
        let Ok(mut memory_governor) = MemoryGovernor::new(limit_bytes, model_shape) else {
            let total_weight_bytes = model_shape
                .core_weight_bytes
                .saturating_add(model_shape.streamable_weight_bytes);
            return if total_weight_bytes == 0 {
                Self::CompleteResidencyFits
            } else {
                Self::CompleteResidencyDoesNotFit {
                    shortfall_bytes: total_weight_bytes,
                }
            };
        };
        let _ = memory_governor.record_probe(
            LedgerPhase::ReadingPrompt {
                span_token_count: 1,
            },
            0,
        );
        let _ = memory_governor.record_probe(LedgerPhase::WritingReply, 0);
        memory_governor.startup_engine_placement(1)
    }

    /// Maps a complete-residency admission decision onto the placement
    /// lifecycle. `RejectInvalidObservation` has no placement, so the
    /// observation error is returned for the caller to surface.
    ///
    /// # Errors
    ///
    /// Returns the invalid-observation error the decision carried.
    pub const fn from_startup_complete_residency_decision(
        decision: CompleteResidencyDecision,
    ) -> Result<Self, ExpertMemoryAdmissionError> {
        match decision {
            CompleteResidencyDecision::Admit { .. } => Ok(Self::CompleteResidencyFits),
            CompleteResidencyDecision::DoesNotFit {
                shortfall_bytes, ..
            } => Ok(Self::CompleteResidencyDoesNotFit { shortfall_bytes }),
            CompleteResidencyDecision::RejectInvalidObservation { error } => Err(error),
        }
    }

    /// Whether the startup limit holds the whole model.
    #[must_use]
    pub const fn holds_whole_model(self) -> bool {
        matches!(self, Self::CompleteResidencyFits)
    }

    /// Returns the established placement label for worker lifecycle logs.
    #[must_use]
    pub const fn log_label(self) -> &'static str {
        match self {
            Self::CompleteResidencyFits => "complete_residency_fits",
            Self::CompleteResidencyDoesNotFit { .. } => "complete_residency_does_not_fit",
        }
    }
}

/// Bytes short of holding every streamable weight without streaming slots
/// under `accounts`.
const fn complete_residency_shortfall_bytes(
    model_shape: &ModelMemoryShape,
    accounts: &LedgerAccounts,
) -> u64 {
    if !accounts.mlx_working_buffers_are_measured && model_shape.streamable_weight_bytes == 0 {
        return accounts.shortfall_bytes;
    }
    if accounts.mlx_working_buffers_are_measured
        && accounts.keeps_every_weight(model_shape)
        && accounts.shortfall_bytes == 0
    {
        return 0;
    }
    let needed_without_slots_bytes = accounts
        .set_aside_bytes()
        .saturating_sub(accounts.stream_slot_bytes);
    let needed_with_weights_bytes =
        needed_without_slots_bytes.saturating_add(model_shape.streamable_weight_bytes);
    let shortfall_bytes = needed_with_weights_bytes.saturating_sub(accounts.limit_bytes);
    if shortfall_bytes > 0 {
        shortfall_bytes
    } else {
        1
    }
}
