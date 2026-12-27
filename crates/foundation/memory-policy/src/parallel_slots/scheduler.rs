//! Pure cooperative multi-slot scheduling policy: solo zero-overhead fast path,
//! chunked-prefill decode interleaving, and short-prompt chunk-boundary
//! preemption (#3093).

/// Maximum number of times one long prompt prefill will cooperatively yield at
/// a chunk boundary to newly arrived shorter prompts before finishing uninterrupted.
pub const MAXIMUM_COOPERATIVE_PREFILL_YIELDS: u8 = 2;

/// Default number of decode steps granted per active decoding slot between
/// consecutive prompt-prefill chunks of a concurrent reader.
pub const DEFAULT_DECODE_SHARE_STEPS_PER_PREFILL_CHUNK: u32 = 4;

/// A waiting prompt preempts an active prefill only when its remaining prompt
/// tokens are strictly below half (`50%`) of the running prefill's remaining tokens.
const SHORT_PREFILL_PREEMPTION_RATIO_NUMERATOR: u64 = 1;
const SHORT_PREFILL_PREEMPTION_RATIO_DENOMINATOR: u64 = 2;

/// Current execution phase of one admitted slot.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SlotPhase {
    Prefilling {
        remaining_prompt_tokens: u32,
        total_prompt_tokens: u32,
    },
    Decoding,
}

/// Snapshot of one active slot handed to [`MultiSlotScheduler::pick_next_slot`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScheduledSlot {
    pub slot_id: u64,
    pub phase: SlotPhase,
}

/// How the scheduler chose to execute the selected slot.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SlotExecutionMode {
    /// Only one slot is active: full solo fast path (full MTP / DFlash2 trees).
    SoloFastPath,
    /// Interleaved decode step running within the `decode_share` window between
    /// prompt-prefill chunks of a concurrent reader.
    InterleavedDecodeDuringPrefill,
    /// Concurrent multi-slot decode step eligible for shared-weight verify windows.
    MultiSlotDecode,
    /// One bounded prompt-prefill chunk for a prefilling slot.
    PrefillChunk,
}

/// Scheduling choice for the next worker step.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SlotScheduleDecision {
    pub slot_id: u64,
    pub execution_mode: SlotExecutionMode,
    /// When a short prompt cooperatively preempted a longer prefill at a chunk
    /// boundary, identifies the yielded long-prefill slot.
    pub preempted_prefill_slot_id: Option<u64>,
}

/// Stateful, deterministic cooperative scheduler across `1..=8` active slots.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MultiSlotScheduler {
    decode_share_steps_per_prefill_chunk: u32,
    active_prefill_owner: Option<u64>,
    prefill_yield_counts: Vec<(u64, u8)>,
    pending_decode_share_steps: u32,
    decode_round_robin_cursor: usize,
}

impl Default for MultiSlotScheduler {
    fn default() -> Self {
        Self::new(DEFAULT_DECODE_SHARE_STEPS_PER_PREFILL_CHUNK)
    }
}

impl MultiSlotScheduler {
    #[must_use]
    pub fn new(decode_share_steps_per_prefill_chunk: u32) -> Self {
        Self {
            decode_share_steps_per_prefill_chunk: decode_share_steps_per_prefill_chunk.max(1),
            active_prefill_owner: None,
            prefill_yield_counts: Vec::new(),
            pending_decode_share_steps: 0,
            decode_round_robin_cursor: 0,
        }
    }

    /// Removes per-slot scheduling state when a slot completes or is cancelled.
    pub fn forget_slot(&mut self, slot_id: u64) {
        if self.active_prefill_owner == Some(slot_id) {
            self.active_prefill_owner = None;
        }
        self.prefill_yield_counts
            .retain(|(tracked_id, _)| *tracked_id != slot_id);
    }

    /// Number of cooperative chunk-boundary yields already performed by `slot_id`.
    #[must_use]
    pub fn prefill_yield_count(&self, slot_id: u64) -> u8 {
        self.prefill_yield_counts
            .iter()
            .find_map(|(tracked_id, count)| (*tracked_id == slot_id).then_some(*count))
            .unwrap_or(0)
    }

    /// Picks the next slot to advance on this worker tick.
    #[must_use]
    pub fn pick_next_slot(&mut self, slots: &[ScheduledSlot]) -> Option<SlotScheduleDecision> {
        if slots.is_empty() {
            self.reset_when_idle();
            return None;
        }
        self.prune_absent_slots(slots);
        if slots.len() == 1 {
            let solo = slots[0];
            self.pending_decode_share_steps = 0;
            self.active_prefill_owner =
                matches!(solo.phase, SlotPhase::Prefilling { .. }).then_some(solo.slot_id);
            return Some(SlotScheduleDecision {
                slot_id: solo.slot_id,
                execution_mode: SlotExecutionMode::SoloFastPath,
                preempted_prefill_slot_id: None,
            });
        }

        let decoding_slots: Vec<ScheduledSlot> = slots
            .iter()
            .copied()
            .filter(|slot| matches!(slot.phase, SlotPhase::Decoding))
            .collect();
        let prefilling_slots: Vec<ScheduledSlot> = slots
            .iter()
            .copied()
            .filter(|slot| matches!(slot.phase, SlotPhase::Prefilling { .. }))
            .collect();

        if self.pending_decode_share_steps > 0 && !decoding_slots.is_empty() {
            self.pending_decode_share_steps -= 1;
            let chosen = self.next_round_robin_decode(&decoding_slots);
            return Some(SlotScheduleDecision {
                slot_id: chosen.slot_id,
                execution_mode: SlotExecutionMode::InterleavedDecodeDuringPrefill,
                preempted_prefill_slot_id: None,
            });
        }

        if !prefilling_slots.is_empty() {
            return Some(self.pick_prefill_slot(&prefilling_slots, decoding_slots.len()));
        }

        let chosen = self.next_round_robin_decode(&decoding_slots);
        Some(SlotScheduleDecision {
            slot_id: chosen.slot_id,
            execution_mode: SlotExecutionMode::MultiSlotDecode,
            preempted_prefill_slot_id: None,
        })
    }

    fn pick_prefill_slot(
        &mut self,
        prefilling_slots: &[ScheduledSlot],
        decoding_slot_count: usize,
    ) -> SlotScheduleDecision {
        let current_owner = self
            .active_prefill_owner
            .and_then(|owner_id| {
                prefilling_slots
                    .iter()
                    .copied()
                    .find(|slot| slot.slot_id == owner_id)
            })
            .unwrap_or(prefilling_slots[0]);

        let (selected_slot, preempted_prefill_slot_id) =
            self.maybe_preempt_for_shorter_prompt(current_owner, prefilling_slots);
        self.active_prefill_owner = Some(selected_slot.slot_id);
        // After this prefill chunk completes, grant every active decoding slot
        // a bounded decode window before starting the next prefill chunk.
        self.pending_decode_share_steps = self
            .decode_share_steps_per_prefill_chunk
            .saturating_mul(u32::try_from(decoding_slot_count).unwrap_or(u32::MAX));

        SlotScheduleDecision {
            slot_id: selected_slot.slot_id,
            execution_mode: SlotExecutionMode::PrefillChunk,
            preempted_prefill_slot_id,
        }
    }

    fn maybe_preempt_for_shorter_prompt(
        &mut self,
        current_owner: ScheduledSlot,
        prefilling_slots: &[ScheduledSlot],
    ) -> (ScheduledSlot, Option<u64>) {
        let SlotPhase::Prefilling {
            remaining_prompt_tokens: owner_remaining,
            ..
        } = current_owner.phase
        else {
            return (current_owner, None);
        };
        if self.prefill_yield_count(current_owner.slot_id) >= MAXIMUM_COOPERATIVE_PREFILL_YIELDS {
            return (current_owner, None);
        }

        let shortest_challenger = prefilling_slots
            .iter()
            .copied()
            .filter(|candidate| candidate.slot_id != current_owner.slot_id)
            .filter_map(|candidate| match candidate.phase {
                SlotPhase::Prefilling {
                    remaining_prompt_tokens,
                    ..
                } if is_short_prompt_challenger(remaining_prompt_tokens, owner_remaining) => {
                    Some((candidate, remaining_prompt_tokens))
                }
                _ => None,
            })
            .min_by_key(|(_, remaining)| *remaining);

        let Some((challenger, _)) = shortest_challenger else {
            return (current_owner, None);
        };
        self.increment_yield_count(current_owner.slot_id);
        (challenger, Some(current_owner.slot_id))
    }

    fn next_round_robin_decode(&mut self, decoding_slots: &[ScheduledSlot]) -> ScheduledSlot {
        let index = self.decode_round_robin_cursor % decoding_slots.len();
        self.decode_round_robin_cursor = index + 1;
        decoding_slots[index]
    }

    fn increment_yield_count(&mut self, slot_id: u64) {
        if let Some((_, count)) = self
            .prefill_yield_counts
            .iter_mut()
            .find(|(tracked_id, _)| *tracked_id == slot_id)
        {
            *count = count.saturating_add(1);
        } else {
            self.prefill_yield_counts.push((slot_id, 1));
        }
    }

    fn prune_absent_slots(&mut self, slots: &[ScheduledSlot]) {
        if let Some(owner_id) = self.active_prefill_owner
            && !slots.iter().any(|slot| slot.slot_id == owner_id)
        {
            self.active_prefill_owner = None;
        }
        self.prefill_yield_counts
            .retain(|(tracked_id, _)| slots.iter().any(|slot| slot.slot_id == *tracked_id));
    }

    fn reset_when_idle(&mut self) {
        self.active_prefill_owner = None;
        self.prefill_yield_counts.clear();
        self.pending_decode_share_steps = 0;
        self.decode_round_robin_cursor = 0;
    }
}

const fn is_short_prompt_challenger(challenger_remaining: u32, owner_remaining: u32) -> bool {
    if owner_remaining == 0 {
        return false;
    }
    (challenger_remaining as u64) * SHORT_PREFILL_PREEMPTION_RATIO_DENOMINATOR
        < (owner_remaining as u64) * SHORT_PREFILL_PREEMPTION_RATIO_NUMERATOR
}
