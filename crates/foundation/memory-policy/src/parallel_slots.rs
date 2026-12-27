//! Memory-governed multi-slot admission (`1..=8` slots) and cooperative
//! chunked-prefill / decode interleaving policy (#3093).

mod scheduler;
mod slot_budget;

pub use scheduler::{
    DEFAULT_DECODE_SHARE_STEPS_PER_PREFILL_CHUNK, MAXIMUM_COOPERATIVE_PREFILL_YIELDS,
    MultiSlotScheduler, ScheduledSlot, SlotExecutionMode, SlotPhase, SlotScheduleDecision,
};
pub use slot_budget::{
    DEFAULT_AUTO_MAXIMUM_PARALLEL_SLOTS, DEFAULT_SECONDARY_SLOT_CONTEXT_TOKENS,
    LONG_CONVERSATION_PROTECTION_THRESHOLD_TOKENS, MAXIMUM_PARALLEL_SLOTS, MINIMUM_PARALLEL_SLOTS,
    MINIMUM_PER_SLOT_DECODER_STATE_BYTES, ParallelSlotBudgetDecision, ParallelSlotBudgetInputs,
    estimate_per_slot_decoder_state_bytes, evaluate_parallel_slot_budget,
};

#[cfg(test)]
mod scheduler_tests;
#[cfg(test)]
mod slot_budget_tests;
