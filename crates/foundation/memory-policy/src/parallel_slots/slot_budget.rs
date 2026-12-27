//! `MemoryLedger`-governed parallel slot admission (`1..=8` slots, #3093).
//!
//! Keeps `1` slot as the zero-overhead solo fast path and admits `2..=8`
//! slots only when each additional slot's `astro_decoder_state_cache` budget
//! leaves sufficient `astro_expert_cache` capacity and allocator headroom.

use crate::ledger::{LedgerAccounts, ModelMemoryShape};

/// Lower bound on serving slots (zero-overhead solo fast path).
pub const MINIMUM_PARALLEL_SLOTS: u8 = 1;
/// Hard upper bound on concurrent serving slots.
pub const MAXIMUM_PARALLEL_SLOTS: u8 = 8;
/// Default ceiling for automatic (`None`) multi-slot admission when ample
/// memory headroom is available.
pub const DEFAULT_AUTO_MAXIMUM_PARALLEL_SLOTS: u8 = 4;
/// Conversations with at least this many committed tokens keep slot 0
/// protected against non-continuing short helper/title side requests.
pub const LONG_CONVERSATION_PROTECTION_THRESHOLD_TOKENS: usize = 2_048;
/// Reference context window used to price one additional slot's
/// `astro_decoder_state_cache` footprint when sizing slot admission.
pub const DEFAULT_SECONDARY_SLOT_CONTEXT_TOKENS: u64 = 4_096;
/// Floor for per-slot recurrent/attention state and working metadata so tiny
/// byte-per-token models never over-admit slots on tight limits.
pub const MINIMUM_PER_SLOT_DECODER_STATE_BYTES: u64 = 64 * 1_024 * 1_024;
/// Maximum share of unassigned resident headroom dedicated to extra slots
/// (50%), keeping half free for allocator spikes and macOS.
const RESIDENT_EXTRA_SLOT_HEADROOM_DIVISOR: u64 = 2;
/// Maximum share of `astro_expert_cache` capacity an extra slot may borrow on
/// a streamed model (10%), preventing decoder state from starving hot experts.
const STREAMED_EXPERT_CACHE_BORROW_DIVISOR: u64 = 10;

/// Inputs to [`evaluate_parallel_slot_budget`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ParallelSlotBudgetInputs {
    /// Explicit configuration (`Some(1..=8)`) or automatic (`None`).
    pub requested_parallel_slots: Option<u8>,
    pub model_shape: ModelMemoryShape,
    /// `MemoryGovernor` reply-phase accounts with zero active context.
    pub writing_reply_accounts: LedgerAccounts,
    /// Estimated `astro_decoder_state_cache` bytes required by one extra slot.
    pub per_slot_decoder_state_bytes: u64,
    /// Minimum `astro_expert_cache` bytes that extra slots must leave untouched
    /// when serving a streamed model.
    pub minimum_astro_expert_cache_bytes: u64,
}

/// Outcome of `MemoryLedger`-governed parallel slot admission.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParallelSlotBudgetDecision {
    pub admitted_slots: u8,
    pub requested_slots: Option<u8>,
    pub clamped: bool,
    pub clamp_reason: Option<String>,
    pub per_slot_decoder_state_bytes: u64,
    pub available_extra_slot_budget_bytes: u64,
}

/// Estimates one additional slot's `astro_decoder_state_cache` budget from the
/// artifact's per-token context reservation, floored by
/// [`MINIMUM_PER_SLOT_DECODER_STATE_BYTES`].
#[must_use]
pub const fn estimate_per_slot_decoder_state_bytes(
    context_bytes_per_token: u64,
    reference_context_tokens: u64,
) -> u64 {
    let estimated = context_bytes_per_token.saturating_mul(reference_context_tokens);
    if estimated > MINIMUM_PER_SLOT_DECODER_STATE_BYTES {
        estimated
    } else {
        MINIMUM_PER_SLOT_DECODER_STATE_BYTES
    }
}

/// Decides how many parallel serving slots (`1..=8`) may be admitted without
/// starving `astro_expert_cache` or breaching the `MemoryLedger` ceiling.
#[must_use]
pub fn evaluate_parallel_slot_budget(
    inputs: ParallelSlotBudgetInputs,
) -> ParallelSlotBudgetDecision {
    let per_slot_bytes = inputs.per_slot_decoder_state_bytes.max(1);
    if inputs.requested_parallel_slots == Some(MINIMUM_PARALLEL_SLOTS) {
        return ParallelSlotBudgetDecision {
            admitted_slots: MINIMUM_PARALLEL_SLOTS,
            requested_slots: inputs.requested_parallel_slots,
            clamped: false,
            clamp_reason: None,
            per_slot_decoder_state_bytes: per_slot_bytes,
            available_extra_slot_budget_bytes: 0,
        };
    }

    let target_slots = inputs
        .requested_parallel_slots
        .map_or(DEFAULT_AUTO_MAXIMUM_PARALLEL_SLOTS, |requested| {
            requested.clamp(MINIMUM_PARALLEL_SLOTS, MAXIMUM_PARALLEL_SLOTS)
        });
    let (available_extra_slot_budget_bytes, constraint_label) =
        compute_extra_slot_budget_bytes(&inputs);

    let max_additional_slots = u64::from(target_slots.saturating_sub(MINIMUM_PARALLEL_SLOTS));
    let affordable_additional_slots =
        (available_extra_slot_budget_bytes / per_slot_bytes).min(max_additional_slots) as u8;
    let admitted_slots = MINIMUM_PARALLEL_SLOTS.saturating_add(affordable_additional_slots);
    let explicit_request_clamped = inputs
        .requested_parallel_slots
        .is_some_and(|requested| admitted_slots < requested.min(MAXIMUM_PARALLEL_SLOTS));
    let clamped = explicit_request_clamped || admitted_slots < target_slots;
    let clamp_reason = build_clamp_reason(
        inputs.requested_parallel_slots,
        target_slots,
        admitted_slots,
        constraint_label,
    );

    ParallelSlotBudgetDecision {
        admitted_slots,
        requested_slots: inputs.requested_parallel_slots,
        clamped,
        clamp_reason,
        per_slot_decoder_state_bytes: per_slot_bytes,
        available_extra_slot_budget_bytes,
    }
}

/// Conservative fallback allowance for reply-step `mlx_working_buffers` plus
/// `mlx_buffer_cache` room before the first reply step is measured on GPU.
const UNMEASURED_REPLY_WORKING_BUFFER_FLOOR_BYTES: u64 = 256 * 1_024 * 1_024;

fn compute_extra_slot_budget_bytes(inputs: &ParallelSlotBudgetInputs) -> (u64, &'static str) {
    let accounts = inputs.writing_reply_accounts;
    if accounts.shortfall_bytes > 0 || accounts.limit_bytes == 0 {
        return (
            0,
            "memory ceiling has no spare headroom for extra astro_decoder_state_cache slots",
        );
    }
    if !accounts.mlx_working_buffers_are_measured {
        return compute_unmeasured_extra_slot_budget_bytes(inputs);
    }
    if accounts.keeps_every_weight(&inputs.model_shape) {
        return (
            accounts.unassigned_bytes / RESIDENT_EXTRA_SLOT_HEADROOM_DIVISOR,
            "limited by remaining resident memory headroom beyond model weights",
        );
    }
    streamed_extra_slot_budget_bytes(
        accounts.kept_weight_capacity_bytes,
        inputs.minimum_astro_expert_cache_bytes,
    )
}

fn compute_unmeasured_extra_slot_budget_bytes(
    inputs: &ParallelSlotBudgetInputs,
) -> (u64, &'static str) {
    let accounts = inputs.writing_reply_accounts;
    let reply_working_estimate = inputs
        .model_shape
        .writing_reply_stream_slot_bytes
        .max(UNMEASURED_REPLY_WORKING_BUFFER_FLOOR_BYTES)
        .saturating_mul(2);
    let fixed_and_working = accounts
        .core_weight_bytes
        .saturating_add(accounts.context_bytes)
        .saturating_add(accounts.lease_bytes)
        .saturating_add(accounts.margin_bytes)
        .saturating_add(accounts.system_wired_reserve_bytes)
        .saturating_add(reply_working_estimate);
    let room_without_slots = accounts.limit_bytes.saturating_sub(fixed_and_working);
    if room_without_slots >= inputs.model_shape.streamable_weight_bytes {
        let unassigned = room_without_slots - inputs.model_shape.streamable_weight_bytes;
        return (
            unassigned / RESIDENT_EXTRA_SLOT_HEADROOM_DIVISOR,
            "limited by remaining resident memory headroom beyond model weights",
        );
    }
    let projected_kept_capacity =
        room_without_slots.saturating_sub(inputs.model_shape.writing_reply_stream_slot_bytes);
    streamed_extra_slot_budget_bytes(
        projected_kept_capacity,
        inputs.minimum_astro_expert_cache_bytes,
    )
}

fn streamed_extra_slot_budget_bytes(
    kept_weight_capacity_bytes: u64,
    minimum_astro_expert_cache_bytes: u64,
) -> (u64, &'static str) {
    // Streamed sparse/dense models must never let extra decoder slots starve
    // `astro_expert_cache`: only allow borrowing above the expert-cache floor
    // and never more than 10% of the kept-weight capacity.
    let surplus_above_floor =
        kept_weight_capacity_bytes.saturating_sub(minimum_astro_expert_cache_bytes);
    let bounded_borrow = kept_weight_capacity_bytes / STREAMED_EXPERT_CACHE_BORROW_DIVISOR;
    (
        surplus_above_floor.min(bounded_borrow),
        "preserved astro_expert_cache capacity under streaming memory limit",
    )
}

fn build_clamp_reason(
    requested_slots: Option<u8>,
    target_slots: u8,
    admitted_slots: u8,
    constraint_label: &'static str,
) -> Option<String> {
    if admitted_slots >= target_slots {
        return None;
    }
    match requested_slots {
        Some(requested) => Some(format!(
            "clamped from {requested} to {admitted_slots} slots ({constraint_label})"
        )),
        None if admitted_slots == MINIMUM_PARALLEL_SLOTS => {
            Some(format!("limited to 1 slot ({constraint_label})"))
        }
        None => Some(format!(
            "auto-sized to {admitted_slots} of {target_slots} slots ({constraint_label})"
        )),
    }
}
