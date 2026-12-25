//! Preserves every layer's warm table when `astro_expert_cache` capacity dips
//! during `LedgerPhase::WritingReply`.
//!
//! Dropping a whole layer table during decode forces that layer out of
//! `in_graph_table_serving` (`TableNotLookedUp::NoTable`), stops the GPU graph
//! at the host, and starves the recreated 8-slot table into
//! `TableRefusal::CannotSeatEveryExpert` exponential backoff while sibling
//! tables hold 98% of the ceiling. Instead, decode capacity dips shed cold and
//! unused slots from the widest surplus tables in batched waves so all warm
//! tables stay seated and balanced.

use engine_core::expert_paging::{ExpertSlotPage, RetainedExpertReclamation};
use runtime_integration::MlxRuntime;

use super::hot_expert_trim::{
    OversizeLayerTrimCandidate, TableTrimView, select_top_demanded_slots,
};
use super::AstroExpertCache;

/// Maximum tables rebuilt per batched GPU evaluation wave during decode trims.
const DECODE_SURPLUS_TRIM_WAVE_LAYERS: usize = 4;

/// Target occupancy percentage after a decode trim so minor subsequent KV-slab
/// or wired-memory ticks absorb into the 2% cushion without re-trimming.
const DECODE_TRIM_TARGET_OCCUPANCY_PERCENT: u64 = 98;

struct SurplusLayerBudget {
    layer_index: usize,
    slot_bytes: u64,
    slot_count: usize,
    held_count: usize,
    max_releasable_slots: usize,
    released_slots: usize,
}

/// Plans `OversizeLayerTrimCandidate`s releasing at least `bytes_to_release`
/// from the widest tables without dropping any table below
/// `minimum_slots_per_table`.
///
/// Pass 1 caps each touched table at half its surplus above
/// `minimum_slots_per_table` so a few widest tables absorb typical 50–200 MB
/// capacity dips in one 4-layer GPU wave without crushing a single layer down
/// to the floor. Pass 2 consumes remaining surplus down to the floor only when
/// a larger capacity drop requires it.
pub(super) fn plan_decode_surplus_trim(
    table_views: &[Option<TableTrimView>],
    bytes_to_release: u64,
    minimum_slots_per_table: usize,
) -> Vec<OversizeLayerTrimCandidate> {
    if bytes_to_release == 0 {
        return Vec::new();
    }
    let mut budgets = collect_surplus_layer_budgets(table_views, minimum_slots_per_table);
    if budgets.is_empty() {
        return Vec::new();
    }
    let mut released_bytes = allocate_surplus_release(&mut budgets, bytes_to_release, true);
    if released_bytes < bytes_to_release {
        released_bytes = released_bytes.saturating_add(allocate_surplus_release(
            &mut budgets,
            bytes_to_release - released_bytes,
            false,
        ));
    }
    let _ = released_bytes;
    build_trim_candidates_from_budgets(table_views, &budgets)
}

fn collect_surplus_layer_budgets(
    table_views: &[Option<TableTrimView>],
    minimum_slots_per_table: usize,
) -> Vec<SurplusLayerBudget> {
    let mut budgets = Vec::new();
    for (layer_index, table_view) in table_views.iter().enumerate() {
        let Some(table_view) = table_view else {
            continue;
        };
        let held_count = table_view.held_slot_demand.len();
        if held_count == 0 || table_view.slot_bytes == 0 {
            continue;
        }
        let floor_slots = minimum_slots_per_table.min(held_count).max(1);
        if table_view.slot_count <= floor_slots {
            continue;
        }
        budgets.push(SurplusLayerBudget {
            layer_index,
            slot_bytes: table_view.slot_bytes,
            slot_count: table_view.slot_count,
            held_count,
            max_releasable_slots: table_view.slot_count - floor_slots,
            released_slots: 0,
        });
    }
    budgets.sort_unstable_by(|left, right| {
        let left_surplus_bytes = (left.max_releasable_slots as u64).saturating_mul(left.slot_bytes);
        let right_surplus_bytes =
            (right.max_releasable_slots as u64).saturating_mul(right.slot_bytes);
        right_surplus_bytes
            .cmp(&left_surplus_bytes)
            .then_with(|| left.layer_index.cmp(&right.layer_index))
    });
    budgets
}

fn allocate_surplus_release(
    budgets: &mut [SurplusLayerBudget],
    needed_bytes: u64,
    half_surplus_cap: bool,
) -> u64 {
    let mut released_bytes = 0_u64;
    for budget in budgets.iter_mut() {
        if released_bytes >= needed_bytes {
            break;
        }
        let layer_cap = if half_surplus_cap {
            (budget.max_releasable_slots / 2).max(1)
        } else {
            budget.max_releasable_slots
        };
        let available_slots = layer_cap.saturating_sub(budget.released_slots);
        if available_slots == 0 {
            continue;
        }
        let remaining_bytes = needed_bytes - released_bytes;
        let slots_for_remaining = usize::try_from(
            remaining_bytes
                .saturating_add(budget.slot_bytes - 1)
                .checked_div(budget.slot_bytes)
                .unwrap_or(0),
        )
        .unwrap_or(usize::MAX);
        let taken_slots = available_slots.min(slots_for_remaining.max(1));
        budget.released_slots += taken_slots;
        released_bytes =
            released_bytes.saturating_add((taken_slots as u64).saturating_mul(budget.slot_bytes));
    }
    released_bytes
}

fn build_trim_candidates_from_budgets(
    table_views: &[Option<TableTrimView>],
    budgets: &[SurplusLayerBudget],
) -> Vec<OversizeLayerTrimCandidate> {
    let mut candidates = Vec::new();
    for budget in budgets {
        if budget.released_slots == 0 {
            continue;
        }
        let Some(Some(table_view)) = table_views.get(budget.layer_index) else {
            continue;
        };
        let target_slot_count = budget
            .slot_count
            .saturating_sub(budget.released_slots)
            .min(budget.held_count)
            .max(1);
        let kept_slots =
            select_top_demanded_slots(&table_view.held_slot_demand, target_slot_count);
        candidates.push(OversizeLayerTrimCandidate {
            layer_index: budget.layer_index,
            rebuilt_table_bytes: budget.slot_bytes.saturating_mul(kept_slots.len() as u64),
            kept_slots,
        });
    }
    candidates.sort_unstable_by_key(|candidate| candidate.layer_index);
    candidates
}

impl<Page: ExpertSlotPage> AstroExpertCache<Page> {
    /// Applies a decode-phase capacity ceiling while preserving every layer's
    /// warm table above `minimum_slots_per_table` whenever the budget fits the
    /// floor across layers, falling back to `set_capacity_keeping_hot_experts`
    /// only when the ceiling itself is smaller than the sum of table floors.
    pub fn set_capacity_preserving_decode_tables(
        &mut self,
        runtime: &MlxRuntime,
        capacity_bytes: u64,
        minimum_slots_per_table: usize,
    ) -> RetainedExpertReclamation {
        self.capacity_bytes = capacity_bytes;
        let resident_before = self.resident_payload_bytes;
        if resident_before <= capacity_bytes {
            return RetainedExpertReclamation::default();
        }
        let target_ceiling_bytes =
            capacity_bytes.saturating_mul(DECODE_TRIM_TARGET_OCCUPANCY_PERCENT) / 100;
        let bytes_to_release = resident_before.saturating_sub(target_ceiling_bytes);
        let candidates = plan_decode_surplus_trim(
            &self.table_trim_views(),
            bytes_to_release,
            minimum_slots_per_table,
        );
        let trimmed_layers = self.execute_trim_candidate_waves(
            runtime,
            &candidates,
            DECODE_SURPLUS_TRIM_WAVE_LAYERS,
        );
        if trimmed_layers > 0 {
            // Rebuilding allocates the gathered replacement beside the retired
            // table; clear peak memory so the governor does not double-charge
            // that one-time shrink transient to `WritingReply` working buffers.
            let _ = runtime.reset_peak_memory();
        }
        if self.resident_payload_bytes <= capacity_bytes {
            return RetainedExpertReclamation {
                released_partial_layer_count: trimmed_layers,
                released_partial_payload_bytes: resident_before
                    .saturating_sub(self.resident_payload_bytes),
                released_complete_layer_count: 0,
                released_complete_payload_bytes: 0,
            };
        }
        let fallback = self.set_capacity_keeping_hot_experts(runtime, capacity_bytes);
        RetainedExpertReclamation {
            released_partial_layer_count: trimmed_layers
                .saturating_add(fallback.released_partial_layer_count),
            released_partial_payload_bytes: resident_before
                .saturating_sub(self.resident_payload_bytes),
            released_complete_layer_count: 0,
            released_complete_payload_bytes: 0,
        }
    }
}
