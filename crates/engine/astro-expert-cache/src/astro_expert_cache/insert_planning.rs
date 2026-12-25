//! Slot-insert planning for the warm-table astro expert cache: the free functions the
//! routed-expert insert sequences. They take the table (or the astro expert cache, for
//! the immutable pre-borrow snapshot) and return plans, counts, and grown
//! payloads; every `astro_expert_cache`-wide counter write stays with the caller that owns
//! the mutable table borrow.

use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::decayed_frequency::LayerDecayedFrequency;
use super::decode_astro_expert_cache_policy::{
    DecodeExpertSlotState, MAXIMUM_CANDIDATE_SLOT_REPLACEMENTS_PER_DECODE_STEP,
    available_probationary_slot_count,
};
use super::demand_history::HISTORICAL_HOT_DEMAND_COUNT;
use engine_core::expert_paging::ExpertSlotPage;

use super::slot_writes::materialize_and_detach_table_weights;
use super::{AstroExpertCache, ExpertSlotTable};

/// Snapshots the eviction-planning inputs from the `astro_expert_cache` before the table
/// borrow: the layer's prefetched-but-unconsumed experts and the incoming
/// set's historically hot members.
pub(super) fn snapshot_insert_planning_inputs<Page: ExpertSlotPage>(
    astro_expert_cache: &AstroExpertCache<Page>,
    layer_index: usize,
    expert_ids: &[usize],
) -> (Vec<usize>, Vec<usize>) {
    let layer_prefetched_unconsumed_expert_ids: Vec<usize> = astro_expert_cache
        .prefetched_unconsumed_experts
        .iter()
        .filter(|(prefetched_layer_index, _)| *prefetched_layer_index == layer_index)
        .map(|(_, prefetched_expert_id)| *prefetched_expert_id)
        .collect();
    let historically_hot_expert_ids: Vec<usize> = expert_ids
        .iter()
        .copied()
        .filter(|expert_id| {
            astro_expert_cache.historical_demand_count(layer_index, *expert_id)
                >= HISTORICAL_HOT_DEMAND_COUNT
        })
        .collect();
    (
        layer_prefetched_unconsumed_expert_ids,
        historically_hot_expert_ids,
    )
}

/// Plans the incoming expert rows that are not already contained in the
/// table, truncated to the probationary budget when a decode epoch governs
/// the insert.
pub(super) fn plan_new_expert_rows<Page: ExpertSlotPage>(
    table: &ExpertSlotTable<Page>,
    expert_ids: &[usize],
    candidate_decode_step_epoch: Option<u64>,
) -> Vec<(usize, usize)> {
    let mut new_expert_rows: Vec<(usize, usize)> = expert_ids
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, expert_id)| !table.slot_by_expert_id.contains_key(expert_id))
        .collect();
    if let Some(decode_step_epoch) = candidate_decode_step_epoch {
        let available_probationary_slot_count = available_probationary_slot_count(
            &table.decode_policy_by_slot,
            decode_step_epoch,
            table.decode_step_row_count,
        );
        new_expert_rows.truncate(available_probationary_slot_count);
    }
    new_expert_rows
}

/// Grows the table within the astro expert cache budget to cover the free-slot deficit.
/// The returned free-slot list is the caller's own list when growth was
/// refused, and a recomputed list when the table tensor grew; the grown
/// payload carries back to the caller so the `astro_expert_cache`-wide accounting moves
/// with the tensor even if slot planning below gives up.
#[allow(clippy::too_many_arguments)]
pub(super) fn grow_free_slots_within_budget<Page: ExpertSlotPage>(
    runtime: &MlxRuntime,
    table: &mut ExpertSlotTable<Page>,
    resident_payload_bytes: u64,
    astro_expert_cache_ceiling_bytes: u64,
    warm_slot_count: usize,
    free_slot_deficit: usize,
    free_slots: Vec<usize>,
) -> Result<(Vec<usize>, Option<u64>), MlxRuntimeError> {
    let growth_outcome = grow_table_within_budget(
        runtime,
        table,
        resident_payload_bytes,
        astro_expert_cache_ceiling_bytes,
        warm_slot_count,
        free_slot_deficit,
    )?;
    if let Some(grown_resident_payload_bytes) = growth_outcome {
        let grown_free_slots: Vec<usize> = (0..table.slot_count())
            .filter(|slot| table.expert_id_by_slot[*slot].is_none())
            .collect();
        return Ok((grown_free_slots, Some(grown_resident_payload_bytes)));
    }
    Ok((free_slots, None))
}

/// Plans the eviction candidates when free slots alone cannot seat the
/// incoming set: routed and protected experts are never victims,
/// prefetched-but-unconsumed experts are never victims, and a decode epoch
/// bounds and prioritizes replacements per step.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_evictable_slots<Page: ExpertSlotPage>(
    table: &ExpertSlotTable<Page>,
    layer_decayed_frequency: Option<&LayerDecayedFrequency>,
    expert_ids: &[usize],
    protected_expert_ids: &[usize],
    layer_prefetched_unconsumed_expert_ids: &[usize],
    candidate_decode_step_epoch: Option<u64>,
    free_slot_count: usize,
    new_expert_count: usize,
) -> Vec<usize> {
    if free_slot_count >= new_expert_count {
        return Vec::new();
    }
    let mut protected_expert_ids = protected_expert_ids.to_vec();
    protected_expert_ids.sort_unstable();
    protected_expert_ids.dedup();
    let mut evictable_slots: Vec<usize> = (0..table.slot_count())
        .filter(|slot| {
            table.expert_id_by_slot[*slot].is_some_and(|retained_expert_id| {
                !expert_ids.contains(&retained_expert_id)
                    && protected_expert_ids
                        .binary_search(&retained_expert_id)
                        .is_err()
                    && !layer_prefetched_unconsumed_expert_ids.contains(&retained_expert_id)
                    && candidate_decode_step_epoch.is_none_or(|decode_step_epoch| {
                        table.decode_policy_by_slot[*slot].is_evictable(decode_step_epoch)
                    })
            })
        })
        .collect();
    if let Some(decode_step_epoch) = candidate_decode_step_epoch {
        rank_and_cap_candidate_victims(
            &mut evictable_slots,
            &table.decode_policy_by_slot,
            decode_step_epoch,
            table.per_expert_payload_bytes,
            MAXIMUM_CANDIDATE_SLOT_REPLACEMENTS_PER_DECODE_STEP
                .saturating_mul(table.decode_step_row_count),
        );
    } else if let Some(layer_decayed_frequency) = layer_decayed_frequency {
        evictable_slots.sort_unstable_by(|left_slot, right_slot| {
            layer_decayed_frequency.compare_eviction_priority(
                table.expert_id_by_slot[*left_slot],
                *left_slot,
                table.expert_id_by_slot[*right_slot],
                *right_slot,
            )
        });
    } else {
        evictable_slots.sort_unstable_by_key(|slot| {
            table
                .read_count_by_slot
                .get(*slot)
                .copied()
                .unwrap_or(u64::MAX)
        });
    }
    evictable_slots
}

/// Pure: orders the candidate policy's victims, the lowest priority first,
/// and keeps at most `replacement_cap` of them. Beyond the cap the insert
/// refuses and the streamed page stays operation-local: unbounded
/// swap-for-admission measured 492 evictions in 200 tokens and a 4.4x
/// decode source-byte blowup. The cap is per reply token, so a drafted
/// forward's rows raise it. Ordering comes first, so the cap keeps the
/// lowest-priority victims rather than the lowest-numbered slots.
pub(super) fn rank_and_cap_candidate_victims(
    evictable_slots: &mut Vec<usize>,
    decode_policy_by_slot: &[DecodeExpertSlotState],
    decode_step_epoch: u64,
    per_expert_payload_bytes: u64,
    replacement_cap: usize,
) {
    evictable_slots.sort_unstable_by(|left_slot, right_slot| {
        decode_policy_by_slot[*left_slot].compare_eviction_priority(
            *left_slot,
            decode_policy_by_slot[*right_slot],
            *right_slot,
            decode_step_epoch,
            per_expert_payload_bytes,
            per_expert_payload_bytes,
        )
    });
    evictable_slots.truncate(replacement_cap);
}

/// Pure: fills the plan from free slots first, then eviction candidates, and
/// never overfills past the incoming expert count.
pub(super) fn assemble_planned_slots(
    free_slots: &[usize],
    evictable_slots: &[usize],
    new_expert_count: usize,
) -> Vec<usize> {
    let mut planned_slots: Vec<usize> = free_slots.iter().copied().take(new_expert_count).collect();
    if planned_slots.len() < new_expert_count {
        for victim_slot in evictable_slots {
            if planned_slots.len() == new_expert_count {
                break;
            }
            planned_slots.push(*victim_slot);
        }
    }
    planned_slots
}

/// Claims each incoming expert's planned slot, tracking evictions and
/// per-slot decode policy, and copies its row there when the rows come from
/// a page in memory. Returns each expert with its slot, and the slot
/// replacement count for the caller's `astro_expert_cache`-wide counters.
#[allow(clippy::too_many_arguments)]
pub(super) fn write_planned_experts<Page: ExpertSlotPage>(
    runtime: &MlxRuntime,
    layer_index: usize,
    table: &mut ExpertSlotTable<Page>,
    row_source: PlannedRowSource<'_, Page>,
    new_expert_rows: Vec<(usize, usize)>,
    planned_slots: Vec<usize>,
    historically_hot_expert_ids: &[usize],
    candidate_decode_step_epoch: Option<u64>,
) -> Result<(Vec<(usize, usize)>, u64), MlxRuntimeError> {
    let mut planned_slot_iter = planned_slots.into_iter();
    let mut claimed_expert_slots = Vec::with_capacity(new_expert_rows.len());
    let mut slot_replacement_count = 0_u64;
    for (expert_row, expert_id) in new_expert_rows {
        let slot = planned_slot_iter
            .next()
            .expect("planned slots match the counted new expert set");
        let evicted = table.expert_id_by_slot[slot].take();
        if let Some(evicted_id) = evicted {
            table.slot_by_expert_id.remove(&evicted_id);
            slot_replacement_count = slot_replacement_count.saturating_add(1);
            // The victim's slot is refilled by this same iteration, so the
            // occupied payload stays net-constant: decrementing here leaked
            // one expert of payload per evict-refill cycle and drifted the
            // table's accounting away from its slot map (issue #955).
        } else {
            table.occupied_slot_count += 1;
            // Filling a free slot: the zero padding is overwritten by real expert
            // data, so we count the per-expert payload.
            table.payload_bytes = table
                .payload_bytes
                .saturating_add(table.per_expert_payload_bytes);
        }
        copy_row_when_the_page_is_in_memory(
            runtime,
            layer_index,
            &mut table.weights,
            row_source,
            expert_row,
            expert_id,
            slot,
        )?;
        table.expert_id_by_slot[slot] = Some(expert_id);
        table.slot_by_expert_id.insert(expert_id, slot);
        table.read_count_by_slot[slot] = 0;
        if let Some(decode_step_epoch) = candidate_decode_step_epoch {
            if historically_hot_expert_ids.contains(&expert_id) {
                table.decode_policy_by_slot[slot].mark_historically_hot(decode_step_epoch);
            } else {
                table.decode_policy_by_slot[slot].mark_probationary(decode_step_epoch);
            }
        } else {
            table.decode_policy_by_slot[slot] = DecodeExpertSlotState::default();
        }
        claimed_expert_slots.push((expert_id, slot));
    }
    Ok((claimed_expert_slots, slot_replacement_count))
}

/// Copies one row of a page already in memory into its slot; a planned
/// insert whose rows come from storage has nothing to copy here.
fn copy_row_when_the_page_is_in_memory<Page: ExpertSlotPage>(
    runtime: &MlxRuntime,
    layer_index: usize,
    table_weights: &mut Page,
    row_source: PlannedRowSource<'_, Page>,
    expert_row: usize,
    expert_id: usize,
    slot: usize,
) -> Result<(), MlxRuntimeError> {
    let PlannedRowSource::StreamedPage(streamed_weights) = row_source else {
        return Ok(());
    };
    let write_started_at = std::time::Instant::now();
    table_weights.write_expert_into_slot(runtime, streamed_weights, expert_row, slot)?;
    let write_elapsed = write_started_at.elapsed();
    if write_elapsed > std::time::Duration::from_millis(5) {
        tracing::info!(
            layer_index,
            expert_id,
            slot,
            write_elapsed_millis = write_elapsed.as_millis(),
            "slow write_expert_into_slot"
        );
    }
    Ok(())
}

impl<Page: ExpertSlotPage> AstroExpertCache<Page> {
    /// The layer's table, right after slots were planned in it.
    pub(super) fn planned_table_mut(&mut self, layer_index: usize) -> &mut ExpertSlotTable<Page> {
        self.tables_by_layer
            .get_mut(layer_index)
            .and_then(|table| table.as_mut())
            .expect("slot table was just planned")
    }

    /// `write_planned_experts` for the table `planned_insert` was planned in.
    pub(super) fn write_planned_insert(
        &mut self,
        runtime: &MlxRuntime,
        layer_index: usize,
        row_source: PlannedRowSource<'_, Page>,
        planned_insert: PlannedSlotInsert,
        historically_hot_expert_ids: &[usize],
        candidate_decode_step_epoch: Option<u64>,
    ) -> Result<(Vec<(usize, usize)>, u64), MlxRuntimeError> {
        write_planned_experts(
            runtime,
            layer_index,
            self.planned_table_mut(layer_index),
            row_source,
            planned_insert.new_expert_rows,
            planned_insert.planned_slots,
            historically_hot_expert_ids,
            candidate_decode_step_epoch,
        )
    }
}

/// The slots planned for the experts a table does not hold yet.
pub(super) struct PlannedSlotInsert {
    /// Each new expert's row in the incoming list, with its id.
    pub(super) new_expert_rows: Vec<(usize, usize)>,
    /// One slot per new expert, in the same order.
    pub(super) planned_slots: Vec<usize>,
    /// Whether planning replaced the table with a larger one, which is a
    /// lazy copy until it is evaluated.
    pub(super) table_grew: bool,
}

/// Where the rows of a planned insert come from.
pub(super) enum PlannedRowSource<'page, Page> {
    /// A page already in memory: each row is copied into its slot here.
    StreamedPage(&'page Page),
    /// Storage: the slots are only claimed here, and the caller reads the
    /// experts straight into them.
    Storage,
}

// Written by hand: a derive would ask the page itself to be `Copy`, and
// the source only borrows it.
impl<Page> Clone for PlannedRowSource<'_, Page> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Page> Copy for PlannedRowSource<'_, Page> {}

/// A growth the budget allows: how many slots the table will have, and
/// what the added slots are estimated to weigh.
pub(super) struct PlannedTableGrowth {
    pub(super) target_slot_count: usize,
    pub(super) estimated_payload_bytes: u64,
}

/// The growth `table` would get for `free_slot_deficit` more experts, or
/// `None` when it stays as it is: it is already as large as the reply's plan
/// allows, or the added slots do not fit under the `astro_expert_cache`
/// ceiling. Pure, so callers can inspect growth before allocating.
pub(super) fn planned_table_growth<Page: ExpertSlotPage>(
    table: &ExpertSlotTable<Page>,
    resident_payload_bytes: u64,
    astro_expert_cache_ceiling_bytes: u64,
    warm_slot_count: usize,
    free_slot_deficit: usize,
) -> Option<PlannedTableGrowth> {
    if warm_slot_count == 0 || table.slot_count() >= warm_slot_count {
        return None;
    }
    let target_slot_count = (table
        .slot_count()
        .saturating_mul(2)
        .max(table.slot_count() + free_slot_deficit))
    .min(warm_slot_count);
    let estimated_payload_bytes = table
        .per_expert_payload_bytes
        .saturating_mul(u64::try_from(target_slot_count - table.slot_count()).unwrap_or(0));
    if estimated_payload_bytes > 0
        && resident_payload_bytes.saturating_add(estimated_payload_bytes)
            > astro_expert_cache_ceiling_bytes
    {
        return None;
    }
    Some(PlannedTableGrowth {
        target_slot_count,
        estimated_payload_bytes,
    })
}

/// Growth planner shared by `grow_table_ahead_of_lookups` and
/// `would_grow_table_for` for decode in-graph lookups.
///
/// Caps growth to what fits in the remaining `astro_expert_cache` budget
/// instead of refusing all-or-nothing, so pre-forward growth (asking for a
/// multi-row `free_slot_floor`) can never return `None` while an in-graph
/// lookup (asking for a smaller `missing_expert_count`) sees `Some` and
/// triggers a `WouldGrow` refusal that discards and reruns the whole forward.
pub(super) fn planned_decode_lookup_table_growth<Page: ExpertSlotPage>(
    table: &ExpertSlotTable<Page>,
    resident_payload_bytes: u64,
    astro_expert_cache_ceiling_bytes: u64,
    warm_slot_count: usize,
    free_slot_deficit: usize,
) -> Option<PlannedTableGrowth> {
    const MINIMUM_PARTIAL_GROWTH_SLOTS: usize = 8;
    if warm_slot_count == 0 || table.slot_count() >= warm_slot_count {
        return None;
    }
    let desired_slot_count = (table
        .slot_count()
        .saturating_mul(2)
        .max(table.slot_count() + free_slot_deficit))
    .min(warm_slot_count);
    let remaining_budget_bytes =
        astro_expert_cache_ceiling_bytes.saturating_sub(resident_payload_bytes);
    let target_slot_count = match remaining_budget_bytes.checked_div(table.per_expert_payload_bytes)
    {
        None => desired_slot_count,
        Some(0) => return None,
        Some(affordable_slots_u64) => {
            let affordable_new_slots = usize::try_from(affordable_slots_u64).unwrap_or(usize::MAX);
            let capped_target =
                desired_slot_count.min(table.slot_count().saturating_add(affordable_new_slots));
            let added_slots = capped_target.saturating_sub(table.slot_count());
            // Avoid copying an entire table just to add a tiny sliver unless that
            // reaches the desired/warm target or we are bootstrapping a tiny table.
            if capped_target < desired_slot_count
                && added_slots < MINIMUM_PARTIAL_GROWTH_SLOTS
                && table.slot_count() >= MINIMUM_PARTIAL_GROWTH_SLOTS
            {
                return None;
            }
            capped_target
        }
    };
    if target_slot_count <= table.slot_count() {
        return None;
    }
    let estimated_payload_bytes = table
        .per_expert_payload_bytes
        .saturating_mul(u64::try_from(target_slot_count - table.slot_count()).unwrap_or(0));
    Some(PlannedTableGrowth {
        target_slot_count,
        estimated_payload_bytes,
    })
}

pub(super) fn grow_table_with_plan<Page: ExpertSlotPage>(
    runtime: &MlxRuntime,
    table: &mut ExpertSlotTable<Page>,
    resident_payload_bytes: u64,
    astro_expert_cache_ceiling_bytes: u64,
    planned_growth: PlannedTableGrowth,
) -> Result<u64, MlxRuntimeError> {
    let grown_weights =
        table
            .weights
            .extend_table_slots(runtime, planned_growth.target_slot_count)?;
    // Until the copies evaluate, the retired tensor stays alive in active
    // memory while the `astro_expert_cache` claims only its replacement, and the lazy graph
    // would pin it for the grown table's lifetime. Paying one eager evaluation
    // and a detach here keeps both the buffers and the published decomposition
    // exact (issue #955).
    materialize_and_detach_table_weights(runtime, &grown_weights)?;
    Ok(commit_grown_table_weights(
        table,
        grown_weights,
        resident_payload_bytes,
        astro_expert_cache_ceiling_bytes,
        planned_growth,
    ))
}

pub(super) fn commit_grown_table_weights<Page: ExpertSlotPage>(
    table: &mut ExpertSlotTable<Page>,
    grown_weights: Page,
    resident_payload_bytes: u64,
    astro_expert_cache_ceiling_bytes: u64,
    planned_growth: PlannedTableGrowth,
) -> u64 {
    let PlannedTableGrowth {
        target_slot_count: growth_target_slot_count,
        estimated_payload_bytes: estimated_growth_payload_bytes,
    } = planned_growth;
    let previous_slot_count = table.slot_count();
    let previous_full_padded_payload_bytes = table.full_padded_payload_bytes;
    let grown_full_padded_payload_bytes = grown_weights.resident_payload_byte_count();
    let measured_growth_payload_bytes =
        grown_full_padded_payload_bytes.saturating_sub(previous_full_padded_payload_bytes);
    let projected_resident_payload_bytes =
        resident_payload_bytes.saturating_add(measured_growth_payload_bytes);
    if measured_growth_payload_bytes > estimated_growth_payload_bytes
        && projected_resident_payload_bytes > astro_expert_cache_ceiling_bytes
    {
        tracing::warn!(
            measured_growth_payload_bytes,
            estimated_growth_payload_bytes,
            projected_resident_payload_bytes,
            astro_expert_cache_ceiling_bytes,
            "warm-table growth measured above the budget estimate"
        );
    }
    table.weights = grown_weights;
    table
        .expert_id_by_slot
        .resize(growth_target_slot_count, None);
    table.read_count_by_slot.resize(growth_target_slot_count, 0);
    table
        .decode_policy_by_slot
        .resize(growth_target_slot_count, DecodeExpertSlotState::default());
    table.full_padded_payload_bytes = grown_full_padded_payload_bytes;
    tracing::debug!(
        previous_slot_count,
        growth_target_slot_count,
        measured_growth_payload_bytes,
        "grew a decode warm table for demonstrated demand"
    );
    projected_resident_payload_bytes
}

pub(super) fn grow_table_within_budget<Page: ExpertSlotPage>(
    runtime: &MlxRuntime,
    table: &mut ExpertSlotTable<Page>,
    resident_payload_bytes: u64,
    astro_expert_cache_ceiling_bytes: u64,
    warm_slot_count: usize,
    free_slot_deficit: usize,
) -> Result<Option<u64>, MlxRuntimeError> {
    let Some(planned_growth) = planned_table_growth(
        table,
        resident_payload_bytes,
        astro_expert_cache_ceiling_bytes,
        warm_slot_count,
        free_slot_deficit,
    ) else {
        return Ok(None);
    };
    Ok(Some(grow_table_with_plan(
        runtime,
        table,
        resident_payload_bytes,
        astro_expert_cache_ceiling_bytes,
        planned_growth,
    )?))
}

#[cfg(test)]
#[path = "insert_planning_tests.rs"]
mod insert_planning_tests;
