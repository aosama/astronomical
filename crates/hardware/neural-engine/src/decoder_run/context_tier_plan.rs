//! Pure scheduling and tier-selection math for banked long-context ANE stacks.
//!
//! Splits a model's maximum context window (e.g. `131,072` tokens) into
//! fixed-size `bank_slots` KV banks (e.g. `8,192`) served by ascending context
//! tiers (e.g. `[8192, 16384, 32768, 65536, 131072]`). Keeping all step-width
//! clamping, progressive-prefill bucket planning, and tier promotion arithmetic
//! here separates scheduling logic from Core ML FFI and IOSurface wiring.

use super::run_error::DecoderRunError;

/// Validated ascending context-tier schedule backed by uniform `bank_slots`
/// active and frozen archive KV banks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContextTierLayout {
    bank_slots: usize,
    floor_tier_slots: usize,
    tiers_ascending: Vec<usize>,
}

impl ContextTierLayout {
    /// Constructs a single-tier layout (`tiers = [context_slots]`, zero archive
    /// banks), matching legacy 8K bundles.
    pub fn single_tier(context_slots: usize) -> Result<Self, DecoderRunError> {
        Self::new(context_slots, vec![context_slots])
    }

    /// Validates `bank_slots` and `tiers_ascending`.
    pub fn new(bank_slots: usize, tiers_ascending: Vec<usize>) -> Result<Self, DecoderRunError> {
        if bank_slots == 0 {
            return Err(DecoderRunError::InvalidContextTierLayout {
                reason: "bank_slots must be greater than zero",
            });
        }
        if tiers_ascending.is_empty() {
            return Err(DecoderRunError::InvalidContextTierLayout {
                reason: "context tiers must contain at least one tier",
            });
        }
        if tiers_ascending[0] != bank_slots {
            return Err(DecoderRunError::InvalidContextTierLayout {
                reason: "first context tier must equal bank_slots",
            });
        }
        let mut previous_tier = 0_usize;
        for &tier_slots in &tiers_ascending {
            if tier_slots <= previous_tier {
                return Err(DecoderRunError::InvalidContextTierLayout {
                    reason: "context tiers must be strictly ascending",
                });
            }
            if !tier_slots.is_multiple_of(bank_slots) {
                return Err(DecoderRunError::InvalidContextTierLayout {
                    reason: "every context tier must be an exact multiple of bank_slots",
                });
            }
            previous_tier = tier_slots;
        }
        let floor_tier_slots = tiers_ascending[0];
        Ok(Self {
            bank_slots,
            floor_tier_slots,
            tiers_ascending,
        })
    }

    /// Raises the minimum execution and `MLState` tier to `floor_tier_slots`
    /// (which must appear in `tiers_ascending`), allowing sub-tier token
    /// positions (`filled_archive_banks == 0`) to execute directly on an
    /// already-resident higher tier with unpopulated archive banks masked out
    /// (issue #3538).
    pub fn with_floor_tier_slots(
        mut self,
        floor_tier_slots: usize,
    ) -> Result<Self, DecoderRunError> {
        if !self.tiers_ascending.contains(&floor_tier_slots) {
            return Err(DecoderRunError::InvalidContextTierLayout {
                reason: "floor_tier_slots must appear in context_tiers",
            });
        }
        self.floor_tier_slots = floor_tier_slots;
        Ok(self)
    }

    #[must_use]
    pub const fn bank_slots(&self) -> usize {
        self.bank_slots
    }

    #[must_use]
    pub fn tiers_ascending(&self) -> &[usize] {
        &self.tiers_ascending
    }

    #[must_use]
    pub fn base_tier_slots(&self) -> usize {
        self.tiers_ascending[0]
    }

    #[must_use]
    pub const fn floor_tier_slots(&self) -> usize {
        self.floor_tier_slots
    }

    #[must_use]
    pub fn max_context_slots(&self) -> usize {
        *self
            .tiers_ascending
            .last()
            .expect("validated layout is non-empty")
    }

    #[must_use]
    pub fn max_archive_banks(&self) -> usize {
        self.archive_banks_for_tier(self.max_context_slots())
    }

    /// Number of frozen archive banks read by `tier_slots` in addition to the
    /// single mutable active bank.
    #[must_use]
    pub fn archive_banks_for_tier(&self, tier_slots: usize) -> usize {
        (tier_slots / self.bank_slots).saturating_sub(1)
    }

    /// Smallest tier (`>= floor_tier_slots`) whose archive bank capacity can
    /// attend over `filled_archive_banks` frozen banks plus the active bank.
    #[must_use]
    pub fn tier_for_filled_archives(&self, filled_archive_banks: usize) -> usize {
        for &tier_slots in &self.tiers_ascending {
            if tier_slots >= self.floor_tier_slots
                && self.archive_banks_for_tier(tier_slots) >= filled_archive_banks
            {
                return tier_slots;
            }
        }
        self.max_context_slots()
    }

    /// Smallest tier (`>= floor_tier_slots`) that can hold `total_tokens`
    /// tokens (clamped to [`Self::max_context_slots`]).
    #[must_use]
    pub fn tier_for_token_count(&self, total_tokens: usize) -> usize {
        let required_tokens = total_tokens.max(1);
        for &tier_slots in &self.tiers_ascending {
            if tier_slots >= self.floor_tier_slots && tier_slots >= required_tokens {
                return tier_slots;
            }
        }
        self.max_context_slots()
    }

    /// Picks the largest width in `widths_descending` that fits inside both
    /// `remaining_tokens` and the remaining free slots in the current active
    /// bank (`bank_slots - active_slot`), so no prefill step ever straddles a
    /// bank rollover boundary.
    #[must_use]
    pub fn next_prefill_step_width(
        &self,
        widths_descending: &[usize],
        active_slot: usize,
        remaining_tokens: usize,
    ) -> usize {
        let bank_remaining = self.bank_slots.saturating_sub(active_slot);
        let max_step = remaining_tokens.min(bank_remaining);
        largest_fitting_width(widths_descending, max_step)
    }

    /// Maps an absolute token position `0..=max_context_slots()` to its
    /// `(filled_archive_banks, active_slot)` coordinates after bank rollover.
    #[must_use]
    pub fn position_to_bank_coordinates(&self, position: usize) -> (usize, usize) {
        let clamped_position = position.min(self.max_context_slots());
        let filled_archives = (clamped_position / self.bank_slots).min(self.max_archive_banks());
        let active_slot = clamped_position.saturating_sub(filled_archives * self.bank_slots);
        (filled_archives, active_slot)
    }

    /// Returns the deduplicated `(tier_slots, token_count)` buckets executed
    /// while progressively prefilling `prompt_len` tokens from position 0 and
    /// preparing the single-token decode bucket for the first reply token.
    ///
    /// Intermediate full banks only execute the largest prompt width (e.g.
    /// `128`), so cold requests never waste time compiling unused `prompt_32`
    /// or `reply_1` buckets on intermediate tiers.
    #[must_use]
    pub fn required_buckets_for_prompt(
        &self,
        widths_descending: &[usize],
        prompt_len: usize,
    ) -> Vec<(usize, usize)> {
        self.required_buckets_for_prompt_stops(widths_descending, 0, &[prompt_len])
    }

    /// Returns the deduplicated `(tier_slots, token_count)` buckets executed
    /// while prefilling from `start_position` across each ascending checkpoint
    /// in `stop_positions` (e.g. `astro_ssd_prompt_cache` block boundaries and
    /// partial-tail stops), plus the single-token decode bucket at the final
    /// target tier.
    ///
    /// Starting from `start_position` (the prefix restored from
    /// `astro_ssd_prompt_cache`) avoids compiling skipped lower context tiers.
    #[must_use]
    pub fn required_buckets_for_prompt_stops(
        &self,
        widths_descending: &[usize],
        start_position: usize,
        stop_positions: &[usize],
    ) -> Vec<(usize, usize)> {
        let mut required = Vec::new();
        let max_slots = self.max_context_slots();
        let clamped_start = start_position.min(max_slots);
        let (mut filled_archives, mut active_slot) =
            self.position_to_bank_coordinates(clamped_start);
        let max_archives = self.max_archive_banks();
        let mut cursor = clamped_start;

        for &raw_stop in stop_positions {
            let stop_position = raw_stop.min(max_slots);
            if stop_position <= cursor {
                continue;
            }
            let mut remaining_in_segment = stop_position - cursor;
            while remaining_in_segment > 0 {
                let tier_slots = self.tier_for_filled_archives(filled_archives);
                let step_width = self.next_prefill_step_width(
                    widths_descending,
                    active_slot,
                    remaining_in_segment,
                );
                push_unique_bucket(&mut required, (tier_slots, step_width));
                remaining_in_segment -= step_width;
                cursor += step_width;
                active_slot += step_width;
                if active_slot == self.bank_slots && filled_archives < max_archives {
                    filled_archives += 1;
                    active_slot = 0;
                }
            }
        }

        // Ensure the single-token bucket for the target post-prompt tier is
        // compiled in parallel so `MLState` allocation and token #1 decode stay
        // instant even when `prompt_len` lands right on a bank boundary.
        let target_decode_tier = self.tier_for_token_count(cursor.saturating_add(1).min(max_slots));
        push_unique_bucket(&mut required, (target_decode_tier, 1));
        required
    }
}

/// Picks the largest supported bucket width `<= remaining_tokens` (assuming
/// `widths_descending` is sorted largest-first and ends with `1`), returning
/// `0` when `remaining_tokens == 0`.
#[must_use]
pub fn largest_fitting_width(widths_descending: &[usize], remaining_tokens: usize) -> usize {
    if remaining_tokens == 0 {
        return 0;
    }
    for &width in widths_descending {
        if width <= remaining_tokens {
            return width;
        }
    }
    1
}

fn push_unique_bucket(buckets: &mut Vec<(usize, usize)>, entry: (usize, usize)) {
    if !buckets.contains(&entry) {
        buckets.push(entry);
    }
}

#[cfg(test)]
#[path = "context_tier_plan_tests.rs"]
mod tests;
