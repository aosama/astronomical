//! Post-forward MLX sampling: what a forward left in memory and how high it
//! peaked.
//!
//! The memory governor is told about every completed forward and answers
//! with how much the kept weights may hold (issue #2221). Nothing else is
//! learned here: the MLX working buffers a step needs is what the governor
//! measured, not an estimate fitted to earlier forwards.
//!
//! The sequence:
//!
//! 1. Sample active and peak MLX bytes under attribution.
//! 2. Tell the governor, which applies the capacity it answers with.
//! 3. In the reply phase, resize the hot-expert tables to that capacity.

use runtime_integration::MlxMemorySnapshot;

use crate::qwen3_5_text::model::Qwen3_5Model;
use crate::qwen3_5_text::model::memory_governance::CompletedForwardMemoryReadings;
use crate::{InferenceEngineError, MemoryPhase, PerformanceAttribution, PerformanceOperation};

use crate::qwen3_5_text::inference_execution::fatal_runtime_error;

/// A memory observation whose raw MLX snapshot is captured at one owner-thread
/// instant. The residency claim paired with this snapshot is derived from the
/// reconciled breakdown of this exact snapshot at emission time, so a claim
/// can never disagree with its own measurement (issue #337).
#[derive(Debug)]
pub(in crate::qwen3_5_text) struct CompletedForwardMemoryObservation {
    pub(in crate::qwen3_5_text) mlx_memory_snapshot: MlxMemorySnapshot,
}

/// Which forward was measured: its phase and how many tokens it ran.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::qwen3_5_text) struct MeasuredForward {
    pub(in crate::qwen3_5_text) memory_phase: MemoryPhase,
    pub(in crate::qwen3_5_text) forward_token_count: usize,
}

impl MeasuredForward {
    /// A prompt forward over `forward_token_count` tokens.
    pub(in crate::qwen3_5_text) const fn prompt(forward_token_count: usize) -> Self {
        Self {
            memory_phase: MemoryPhase::Prefill,
            forward_token_count,
        }
    }

    /// One reply token through every layer.
    pub(in crate::qwen3_5_text) const fn reply_token() -> Self {
        Self {
            memory_phase: MemoryPhase::Decode,
            forward_token_count: 1,
        }
    }
}

/// Captures the raw MLX snapshot at one instant.
pub(in crate::qwen3_5_text) fn capture_completed_forward_memory_observation(
    model: &Qwen3_5Model,
) -> Result<CompletedForwardMemoryObservation, InferenceEngineError> {
    let mlx_memory_snapshot = model
        .memory_snapshot_with_forward_peak()
        .map_err(fatal_runtime_error)?;
    Ok(CompletedForwardMemoryObservation {
        mlx_memory_snapshot,
    })
}

/// Measures a completed forward that wrote reply tokens, against the
/// active memory before it and the request's stored state.
pub(in crate::qwen3_5_text) fn measure_completed_reply_forward(
    model: &Qwen3_5Model,
    active_request: &mut crate::qwen3_5_text::inference_execution::engine_request::Qwen3_5EngineRequest,
    active_memory_bytes_before_forward: usize,
) -> Result<CompletedForwardMemoryObservation, InferenceEngineError> {
    measure_completed_forward(
        model,
        MeasuredForward::reply_token(),
        request_stored_state_bytes(active_request),
        active_memory_bytes_before_forward,
        &mut active_request.performance_attribution,
    )
}

/// Bytes the request keeps from one forward to the next: the target's
/// stored state and, while a hosted drafter drafts, the rows kept for it.
/// The drafter's rows are about 47 MB on a dense 27B after a 2,600-token
/// prompt and grow with the context up to the drafter's row limit, so they
/// are counted, not left to the ledger's margin (issue #2572).
pub(in crate::qwen3_5_text) fn request_stored_state_bytes(
    active_request: &crate::qwen3_5_text::inference_execution::engine_request::Qwen3_5EngineRequest,
) -> u64 {
    let drafter_kept_row_bytes = active_request
        .engine_extension
        .draft_tree_drafting
        .as_ref()
        .map_or(
            0,
            crate::qwen3_5_text::inference_execution::draft_tree_reply_drafting::DraftTreeReplyDrafting::kept_row_byte_count,
        );
    active_request
        .request_decoder_state
        .payload_byte_count()
        .saturating_add(drafter_kept_row_bytes)
}

/// Samples MLX after a forward, tells the memory governor what the forward
/// measured, and returns the sample.
///
/// The returned snapshot is also used for user-visible memory telemetry.
/// Returning the exact sample the governor was told about prevents status
/// from presenting a different instant than the one that moved the kept
/// weights' capacity.
pub(in crate::qwen3_5_text) fn measure_completed_forward(
    model: &Qwen3_5Model,
    measured_forward: MeasuredForward,
    live_context_state_payload_bytes: u64,
    active_memory_bytes_before_forward: usize,
    performance_attribution: &mut PerformanceAttribution,
) -> Result<CompletedForwardMemoryObservation, InferenceEngineError> {
    let observation = performance_attribution.measure_operation(
        PerformanceOperation::CompletedForwardMemorySnapshot,
        |_performance_attribution| capture_completed_forward_memory_observation(model),
    )?;
    let memory_snapshot_after_forward = &observation.mlx_memory_snapshot;
    model.govern_completed_forward(CompletedForwardMemoryReadings {
        memory_phase: measured_forward.memory_phase,
        forward_token_count: measured_forward.forward_token_count,
        live_context_state_payload_bytes,
        active_bytes_before_forward: u64::try_from(active_memory_bytes_before_forward)
            .unwrap_or(u64::MAX),
        active_bytes_after_forward: u64::try_from(
            memory_snapshot_after_forward.active_memory_bytes(),
        )
        .unwrap_or(u64::MAX),
        peak_bytes_during_forward: u64::try_from(memory_snapshot_after_forward.peak_memory_bytes())
            .unwrap_or(u64::MAX),
    });
    model.govern_system_wired_memory();
    if measured_forward.memory_phase == MemoryPhase::Decode {
        resize_hot_expert_tables_to_the_capacity(model);
    }
    Ok(observation)
}

/// Issue #512: the hot-expert tables are sized at the reply's start, before
/// any reply step has been measured. The governor's reply-step measurement
/// settles within a few tokens and the capacity rises with it; a slot count
/// frozen at the first size kept the tables churning while the capacity
/// admitted gigabytes more. Every completed reply step re-sizes here once the
/// capacity moves by at least one expert's worth of bytes.
fn resize_hot_expert_tables_to_the_capacity(model: &Qwen3_5Model) {
    // Per-token `astro_decoder_state_cache` growth moves `kept_expert_capacity_bytes`
    // down by ~10–60 KB on every decode step. Applying a one-expert hysteresis
    // band prevents per-round target jitter and trim/grow ping-pong while still
    // reacting immediately to genuine governor capacity moves or over-budget
    // residency.
    let current_capacity_bytes = model.kept_expert_capacity_bytes();
    let previous_capacity_bytes = model.hot_expert_warm_slot_budget_capacity_bytes.get();
    let resident_payload_bytes = model
        .astro_expert_cache_statistics()
        .resident_payload_byte_count;
    let hysteresis_bytes = model
        .expert_pager
        .as_ref()
        .map_or(1, crate::qwen3_5_text::inference_execution::decode_whole_layer_keep::mean_expert_payload_bytes)
        .max(1);
    let has_existing_targets = !model
        .hot_expert_warm_slot_counts_by_layer
        .borrow()
        .is_empty();
    if !should_recompute_decode_warm_slot_targets(
        current_capacity_bytes,
        previous_capacity_bytes,
        resident_payload_bytes,
        hysteresis_bytes,
        has_existing_targets,
    ) {
        return;
    }
    let per_layer_warm_slots =
        crate::qwen3_5_text::inference_execution::decode_expert_memory_handoff::decode_warm_slot_counts_by_layer(model);
    let summary_slot_count =
        crate::qwen3_5_text::inference_execution::decode_expert_memory_handoff::summary_warm_slot_count(&per_layer_warm_slots);
    model.set_hot_expert_warm_slot_counts_by_layer(
        per_layer_warm_slots,
        summary_slot_count,
        current_capacity_bytes,
    );
}

#[must_use]
pub(in crate::qwen3_5_text) const fn should_recompute_decode_warm_slot_targets(
    current_capacity_bytes: u64,
    previous_capacity_bytes: u64,
    resident_payload_bytes: u64,
    hysteresis_bytes: u64,
    has_existing_targets: bool,
) -> bool {
    if !has_existing_targets || resident_payload_bytes > current_capacity_bytes {
        return true;
    }
    let minimum_move_bytes = if hysteresis_bytes == 0 {
        1
    } else {
        hysteresis_bytes
    };
    current_capacity_bytes.abs_diff(previous_capacity_bytes) >= minimum_move_bytes
}

#[cfg(test)]
mod tests {
    use super::should_recompute_decode_warm_slot_targets;

    #[test]
    fn should_skip_recompute_for_sub_expert_context_ticks_and_trigger_on_real_moves() {
        let one_expert_bytes = 1_900_000_u64;
        let capacity_bytes = 13_000_000_000_u64;
        // Positive: move >= 1 expert triggers recompute.
        assert!(should_recompute_decode_warm_slot_targets(
            capacity_bytes - one_expert_bytes,
            capacity_bytes,
            12_000_000_000,
            one_expert_bytes,
            true,
        ));
        // Negative: 40 KB per-round KV context tick stays below 1-expert hysteresis.
        assert!(!should_recompute_decode_warm_slot_targets(
            capacity_bytes - 40_960,
            capacity_bytes,
            12_000_000_000,
            one_expert_bytes,
            true,
        ));
        // Boundary: uninitialized targets or over-capacity residency always recomputes.
        assert!(should_recompute_decode_warm_slot_targets(
            capacity_bytes,
            capacity_bytes,
            12_000_000_000,
            one_expert_bytes,
            false,
        ));
        assert!(should_recompute_decode_warm_slot_targets(
            capacity_bytes - 40_960,
            capacity_bytes,
            capacity_bytes,
            one_expert_bytes,
            true,
        ));
    }
}
