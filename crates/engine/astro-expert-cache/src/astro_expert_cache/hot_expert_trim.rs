//! Gives back the least-demanded experts across every layer when the person
//! lowers the memory limit, rather than whole layers (issue #2681).
//!
//! Only a live limit change trims this way. Every other capacity move the
//! memory governor makes on its own (a request starting, a prompt span)
//! drops whole tables, which is free: rebuilding tables on those moves cost
//! 36 to 44% of prompt reading on a 35B-A3B at 16 GB.
//!
//! A layer's table is one block of slots, so emptying a slot frees nothing:
//! giving back part of a layer means building a smaller table that holds only
//! the experts the layer keeps. Dropping whole layers instead, least occupied
//! tables instead, least occupied first, left an `astro_expert_cache` that had
//! grown under a raised limit with some layers complete and the rest empty
//! after the limit came back down. A reply then read every empty layer from
//! the SSD on every token, and on the 35B-A3B at 10.3 GB that needed more
//! memory than the lowered limit left. Keeping each layer's most-read experts
//! leaves the shape a reply settles into when the limit never moved: every
//! layer holding its hot experts.
//!
//! The slots given back are ranked across all layers by how often the
//! reply's tokens routed to each expert (the `astro_expert_cache`'s decode
//! demand), then by this request's prompt demand, then by how often the slot
//! was read. Read counts alone are not comparable across layers: a layer the
//! prompt seated whole carries the prompt's many reads on experts no reply
//! token uses, and ranking by them emptied other layers' hot experts first.
//! Unused slots go first of all, since they hold no expert. Tables are rebuilt
//! one at a time after the layers left with nothing are dropped, so the memory
//! a rebuild needs beside the table it replaces is at most one layer's table.

use engine_core::expert_paging::ExpertSlotPage;
use engine_core::expert_paging::RetainedExpertReclamation;
use runtime_integration::MlxRuntime;

use super::slot_writes::{
    materialize_and_detach_table_weight_batch, materialize_and_detach_table_weights,
};
use super::{AstroExpertCache, ExpertSlotTable};

/// One layer's table as the trim plan sees it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct TableTrimView {
    /// Bytes one slot of this table occupies, held or not.
    pub(super) slot_bytes: u64,
    pub(super) slot_count: usize,
    /// Every held slot and the demand for its expert.
    pub(super) held_slot_demand: Vec<HeldSlotDemand>,
}

/// A held slot and the demand for its expert, most telling first.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct HeldSlotDemand {
    pub(super) slot: usize,
    /// Reply tokens that routed to the expert, over the model's lifetime.
    pub(super) decode_demand_count: u64,
    /// This request's prompt routes to the expert, weighted by chunk.
    pub(super) prefill_demand_count: u64,
    pub(super) read_count: u64,
}

/// One oversize warm table scheduled for decode-handoff or surplus trimming.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct OversizeLayerTrimCandidate {
    pub(super) layer_index: usize,
    pub(super) kept_slots: Vec<usize>,
    pub(super) rebuilt_table_bytes: u64,
}

/// What the trim does to one layer's table.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum LayerTrim {
    Unchanged,
    /// Rebuilt to hold only these slots' experts, in slot order.
    KeepSlots(Vec<usize>),
    Drop,
}

/// One slot the plan may give back: an unused slot, or a held one with the
/// demand for its expert. The field order is the release order: unused
/// slots first because they hold nothing, then the least demanded. An unused
/// slot's `slot` is only its ordinal among the table's unused slots: a
/// rebuild drops every unused slot, so which one is never asked.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct ReleasableSlot {
    is_held: bool,
    decode_demand_count: u64,
    prefill_demand_count: u64,
    read_count: u64,
    layer_index: usize,
    slot: usize,
}

/// Plans which slots to give back so at least `bytes_to_release` are freed,
/// least read first across every layer. A layer whose every held slot is
/// given back is dropped; a layer that loses only some slots, or only unused
/// ones, is rebuilt holding the rest. Asking for more than every table holds
/// drops every table.
pub(super) fn plan_hot_expert_trim(
    table_views: &[Option<TableTrimView>],
    bytes_to_release: u64,
) -> Vec<LayerTrim> {
    let mut layer_trims = vec![LayerTrim::Unchanged; table_views.len()];
    if bytes_to_release == 0 {
        return layer_trims;
    }
    let mut releasable_slots = releasable_slots(table_views);
    releasable_slots.sort_unstable();
    let mut released_slots_by_layer: Vec<Vec<usize>> = vec![Vec::new(); table_views.len()];
    let mut is_layer_changed = vec![false; table_views.len()];
    let mut released_bytes = 0_u64;
    for releasable_slot in releasable_slots {
        if released_bytes >= bytes_to_release {
            break;
        }
        let Some(Some(table_view)) = table_views.get(releasable_slot.layer_index) else {
            continue;
        };
        released_bytes = released_bytes.saturating_add(table_view.slot_bytes);
        is_layer_changed[releasable_slot.layer_index] = true;
        if releasable_slot.is_held {
            released_slots_by_layer[releasable_slot.layer_index].push(releasable_slot.slot);
        }
    }
    for (layer_index, table_view) in table_views.iter().enumerate() {
        let Some(table_view) = table_view else {
            continue;
        };
        if is_layer_changed[layer_index] {
            layer_trims[layer_index] =
                layer_trim_keeping(table_view, &released_slots_by_layer[layer_index]);
        }
    }
    layer_trims
}

fn releasable_slots(table_views: &[Option<TableTrimView>]) -> Vec<ReleasableSlot> {
    let mut releasable_slots = Vec::new();
    for (layer_index, table_view) in table_views.iter().enumerate() {
        let Some(table_view) = table_view else {
            continue;
        };
        let unused_slot_count = table_view
            .slot_count
            .saturating_sub(table_view.held_slot_demand.len());
        for unused_slot_ordinal in 0..unused_slot_count {
            releasable_slots.push(ReleasableSlot {
                is_held: false,
                decode_demand_count: 0,
                prefill_demand_count: 0,
                read_count: 0,
                layer_index,
                slot: unused_slot_ordinal,
            });
        }
        for held_slot_demand in &table_view.held_slot_demand {
            releasable_slots.push(ReleasableSlot {
                is_held: true,
                decode_demand_count: held_slot_demand.decode_demand_count,
                prefill_demand_count: held_slot_demand.prefill_demand_count,
                read_count: held_slot_demand.read_count,
                layer_index,
                slot: held_slot_demand.slot,
            });
        }
    }
    releasable_slots
}

fn layer_trim_keeping(table_view: &TableTrimView, released_slots: &[usize]) -> LayerTrim {
    let mut kept_slots = Vec::new();
    for held_slot_demand in &table_view.held_slot_demand {
        if !released_slots.contains(&held_slot_demand.slot) {
            kept_slots.push(held_slot_demand.slot);
        }
    }
    if kept_slots.is_empty() {
        return LayerTrim::Drop;
    }
    kept_slots.sort_unstable();
    LayerTrim::KeepSlots(kept_slots)
}

/// Returns up to `target_slot_count` held slots ranked by decode demand,
/// prefill demand, then total reads, sorted in ascending slot order for
/// contiguous gather rebuilds.
pub(super) fn select_top_demanded_slots(
    held_slot_demand: &[HeldSlotDemand],
    target_slot_count: usize,
) -> Vec<usize> {
    let mut ranked_slots = held_slot_demand.to_vec();
    ranked_slots.sort_by(|left, right| {
        (
            right.decode_demand_count,
            right.prefill_demand_count,
            right.read_count,
        )
            .cmp(&(
                left.decode_demand_count,
                left.prefill_demand_count,
                left.read_count,
            ))
            .then_with(|| left.slot.cmp(&right.slot))
    });
    let mut kept_slots: Vec<usize> = ranked_slots
        .into_iter()
        .take(target_slot_count)
        .map(|held| held.slot)
        .collect();
    kept_slots.sort_unstable();
    kept_slots
}

impl<Page: ExpertSlotPage> AstroExpertCache<Page> {
    /// Sets how many bytes of experts the `astro_expert_cache` may keep and
    /// gives back what no longer fits, keeping every layer's most-demanded
    /// experts. A table that cannot be rebuilt, because the rebuild would not
    /// fit beside it or MLX refused it, is dropped instead, and a rebuild that
    /// measured larger than planned is made up by dropping whole tables, so
    /// the `astro_expert_cache` always ends within its capacity.
    pub fn set_capacity_keeping_hot_experts(
        &mut self,
        runtime: &MlxRuntime,
        capacity_bytes: u64,
    ) -> RetainedExpertReclamation {
        self.capacity_bytes = capacity_bytes;
        let resident_payload_bytes_before = self.resident_payload_bytes;
        let bytes_to_release = resident_payload_bytes_before.saturating_sub(capacity_bytes);
        if bytes_to_release == 0 {
            return RetainedExpertReclamation::default();
        }
        let layer_trims = plan_hot_expert_trim(&self.table_trim_views(), bytes_to_release);
        let mut changed_layer_count = 0_usize;
        // Drops come first: the memory they free is what a rebuild needs
        // beside the table it replaces.
        for (layer_index, layer_trim) in layer_trims.iter().enumerate() {
            if *layer_trim == LayerTrim::Drop && self.remove_layer(layer_index) {
                changed_layer_count += 1;
            }
        }
        for (layer_index, layer_trim) in layer_trims.into_iter().enumerate() {
            let LayerTrim::KeepSlots(kept_slots) = layer_trim else {
                continue;
            };
            if !self.rebuild_layer_table_keeping(runtime, layer_index, &kept_slots) {
                self.remove_layer(layer_index);
            }
            changed_layer_count += 1;
        }
        let whole_table_fallback = self.trim_to_capacity();
        RetainedExpertReclamation {
            released_partial_layer_count: changed_layer_count
                .saturating_add(whole_table_fallback.released_partial_layer_count),
            released_partial_payload_bytes: resident_payload_bytes_before
                .saturating_sub(self.resident_payload_bytes),
            released_complete_layer_count: 0,
            released_complete_payload_bytes: 0,
        }
    }

    /// Rebalances partial warm tables whose slot count exceeds
    /// `target_slots_by_layer[layer]` by more than `slack_slots`, keeping each
    /// trimmed layer's highest-demand experts.
    ///
    /// Without rebalancing at decode handoff, layers that survived prefill
    /// keep oversize tables from earlier requests while evicted or high-skew
    /// layers hit the capacity ceiling and stay starved below their target.
    /// Rebuilds run in small memory-bounded waves so decode handoff pays a few
    /// batched GPU evaluations instead of one blocking evaluation per trimmed
    /// layer.
    pub fn trim_layers_exceeding_slot_targets(
        &mut self,
        runtime: &MlxRuntime,
        target_slots_by_layer: &[usize],
        slack_slots: usize,
    ) -> usize {
        const MAXIMUM_WAVE_LAYER_COUNT: usize = 4;
        let trim_candidates =
            self.collect_oversize_layer_trim_candidates(target_slots_by_layer, slack_slots);
        self.execute_trim_candidate_waves(runtime, &trim_candidates, MAXIMUM_WAVE_LAYER_COUNT)
    }

    pub(super) fn execute_trim_candidate_waves(
        &mut self,
        runtime: &MlxRuntime,
        trim_candidates: &[OversizeLayerTrimCandidate],
        maximum_wave_layer_count: usize,
    ) -> usize {
        if trim_candidates.is_empty() {
            return 0;
        }
        let mut trimmed_layer_count = 0_usize;
        let mut cursor = 0_usize;
        while cursor < trim_candidates.len() {
            let wave_end = self.select_trim_wave_end(
                runtime,
                trim_candidates,
                cursor,
                maximum_wave_layer_count,
            );
            if wave_end == cursor {
                if self.rebuild_layer_table_keeping(
                    runtime,
                    trim_candidates[cursor].layer_index,
                    &trim_candidates[cursor].kept_slots,
                ) {
                    trimmed_layer_count += 1;
                }
                cursor += 1;
                continue;
            }
            trimmed_layer_count +=
                self.rebuild_layer_table_wave(runtime, &trim_candidates[cursor..wave_end]);
            cursor = wave_end;
        }
        trimmed_layer_count
    }

    /// True when keeping current oversize tables within their proportional
    /// slack still leaves enough room under 98% of `capacity_bytes` for every
    /// unseated (`None`) or undersized layer to reach its target slot count.
    fn undersized_layers_fit_with_rebalance_slack(&self, target_slots_by_layer: &[usize]) -> bool {
        if self.capacity_bytes == 0 {
            return true;
        }
        let mean_slot_bytes = self.mean_occupied_table_slot_bytes();
        let mut projected_bytes = 0_u64;
        for (layer_index, &target_slot_count) in target_slots_by_layer.iter().enumerate() {
            match self
                .tables_by_layer
                .get(layer_index)
                .and_then(Option::as_ref)
            {
                Some(table) => {
                    let slot_bytes =
                        table.full_padded_payload_bytes / table.slot_count().max(1) as u64;
                    let target_bytes = slot_bytes.saturating_mul(target_slot_count as u64);
                    projected_bytes = projected_bytes
                        .saturating_add(table.full_padded_payload_bytes.max(target_bytes));
                }
                None => {
                    projected_bytes = projected_bytes
                        .saturating_add(mean_slot_bytes.saturating_mul(target_slot_count as u64));
                }
            }
        }
        projected_bytes <= self.capacity_bytes.saturating_mul(98) / 100
    }

    fn mean_occupied_table_slot_bytes(&self) -> u64 {
        let mut total_bytes = 0_u64;
        let mut total_slots = 0_u64;
        for table in self.tables_by_layer.iter().flatten() {
            total_bytes = total_bytes.saturating_add(table.full_padded_payload_bytes);
            total_slots = total_slots.saturating_add(table.slot_count() as u64);
        }
        total_bytes.checked_div(total_slots).unwrap_or(0)
    }

    fn collect_oversize_layer_trim_candidates(
        &self,
        target_slots_by_layer: &[usize],
        slack_slots: usize,
    ) -> Vec<OversizeLayerTrimCandidate> {
        let allow_slack = self.undersized_layers_fit_with_rebalance_slack(target_slots_by_layer);
        let mut candidates = Vec::new();
        for (layer_index, &target_slot_count) in target_slots_by_layer.iter().enumerate() {
            if target_slot_count == 0 {
                continue;
            }
            let Some(Some(table)) = self.tables_by_layer.get(layer_index) else {
                continue;
            };
            let effective_slack_slots = if allow_slack {
                effective_rebalance_slack_slots(target_slot_count, slack_slots)
            } else {
                0
            };
            if table.slot_count() <= target_slot_count.saturating_add(effective_slack_slots) {
                continue;
            }
            let trim_view = table_trim_view(
                table,
                layer_demand_counts(&self.decode_demand_counts_by_layer, layer_index),
                layer_demand_counts(&self.prefill_demand_counts_by_layer, layer_index),
            );
            let kept_slots =
                select_top_demanded_slots(&trim_view.held_slot_demand, target_slot_count);
            if kept_slots.is_empty() {
                continue;
            }
            let rebuilt_table_bytes = trim_view.slot_bytes.saturating_mul(kept_slots.len() as u64);
            candidates.push(OversizeLayerTrimCandidate {
                layer_index,
                kept_slots,
                rebuilt_table_bytes,
            });
        }
        candidates
    }

    fn select_trim_wave_end(
        &self,
        runtime: &MlxRuntime,
        candidates: &[OversizeLayerTrimCandidate],
        wave_start: usize,
        maximum_wave_layers: usize,
    ) -> usize {
        let Ok(memory_snapshot) = runtime.memory_snapshot() else {
            return wave_start;
        };
        let active_memory_bytes = memory_snapshot.active_memory_bytes() as u64;
        let active_limit_bytes = runtime.memory_limits().active_memory_limit_bytes() as u64;
        let mut wave_bytes = 0_u64;
        let mut wave_end = wave_start;
        while wave_end < candidates.len() && (wave_end - wave_start) < maximum_wave_layers {
            let next_wave_bytes =
                wave_bytes.saturating_add(candidates[wave_end].rebuilt_table_bytes);
            if !rebuild_fits_within(active_memory_bytes, next_wave_bytes, active_limit_bytes) {
                break;
            }
            wave_bytes = next_wave_bytes;
            wave_end += 1;
        }
        wave_end
    }

    fn rebuild_layer_table_wave(
        &mut self,
        runtime: &MlxRuntime,
        wave: &[OversizeLayerTrimCandidate],
    ) -> usize {
        let mut gathered_pages = Vec::with_capacity(wave.len());
        let mut gathered_indices = Vec::with_capacity(wave.len());
        for (wave_index, candidate) in wave.iter().enumerate() {
            let Some(Some(table)) = self.tables_by_layer.get(candidate.layer_index) else {
                continue;
            };
            match table.weights.gather_slots(runtime, &candidate.kept_slots) {
                Ok(kept_weights) => {
                    gathered_pages.push(kept_weights);
                    gathered_indices.push(wave_index);
                }
                Err(gather_error) => {
                    tracing::warn!(
                        layer_index = candidate.layer_index,
                        %gather_error,
                        "the astro_expert_cache could not gather a smaller table during wave rebalance"
                    );
                }
            }
        }
        if gathered_pages.is_empty() {
            return 0;
        }
        if let Err(eval_error) = materialize_and_detach_table_weight_batch(runtime, &gathered_pages)
        {
            tracing::warn!(
                %eval_error,
                "batched warm-table rebalance evaluation failed; falling back to per-layer rebuild"
            );
            drop(gathered_pages);
            let mut trimmed_layer_count = 0_usize;
            for candidate in wave {
                if self.rebuild_layer_table_keeping(
                    runtime,
                    candidate.layer_index,
                    &candidate.kept_slots,
                ) {
                    trimmed_layer_count += 1;
                }
            }
            return trimmed_layer_count;
        }
        let mut trimmed_count = 0_usize;
        for (kept_weights, wave_index) in gathered_pages.into_iter().zip(gathered_indices) {
            let candidate = &wave[wave_index];
            if self.commit_rebuilt_table_slots(
                candidate.layer_index,
                kept_weights,
                &candidate.kept_slots,
            ) {
                trimmed_count += 1;
            }
        }
        trimmed_count
    }

    pub(super) fn table_trim_views(&self) -> Vec<Option<TableTrimView>> {
        let mut table_views = Vec::with_capacity(self.tables_by_layer.len());
        for (layer_index, table) in self.tables_by_layer.iter().enumerate() {
            let Some(table) = table else {
                table_views.push(None);
                continue;
            };
            table_views.push(Some(table_trim_view(
                table,
                layer_demand_counts(&self.decode_demand_counts_by_layer, layer_index),
                layer_demand_counts(&self.prefill_demand_counts_by_layer, layer_index),
            )));
        }
        table_views
    }

    /// Replaces a layer's table with one holding only `kept_slots`; false,
    /// with the table untouched, when the rebuild does not fit beside it or
    /// MLX refuses it.
    fn rebuild_layer_table_keeping(
        &mut self,
        runtime: &MlxRuntime,
        layer_index: usize,
        kept_slots: &[usize],
    ) -> bool {
        let Some(Some(table)) = self.tables_by_layer.get_mut(layer_index) else {
            return false;
        };
        let rebuilt_table_bytes = (table.full_padded_payload_bytes
            / table.slot_count().max(1) as u64)
            .saturating_mul(kept_slots.len() as u64);
        if !rebuild_fits_beside_the_old_table(runtime, rebuilt_table_bytes) {
            return false;
        }
        let kept_weights = match weights_holding_only(runtime, &table.weights, kept_slots) {
            Ok(kept_weights) => kept_weights,
            Err(rebuild_failure) => {
                tracing::warn!(
                    layer_index,
                    %rebuild_failure,
                    "the astro_expert_cache could not rebuild a smaller table and drops it instead"
                );
                return false;
            }
        };
        self.commit_rebuilt_table_slots(layer_index, kept_weights, kept_slots)
    }

    fn commit_rebuilt_table_slots(
        &mut self,
        layer_index: usize,
        kept_weights: Page,
        kept_slots: &[usize],
    ) -> bool {
        let Some(Some(table)) = self.tables_by_layer.get_mut(layer_index) else {
            return false;
        };
        let replaced_table_bytes = table.full_padded_payload_bytes;
        install_kept_slots(table, kept_weights, kept_slots);
        let kept_table_bytes = table.full_padded_payload_bytes;
        self.resident_payload_bytes = self
            .resident_payload_bytes
            .saturating_sub(replaced_table_bytes)
            .saturating_add(kept_table_bytes);
        true
    }
}

fn layer_demand_counts(demand_counts_by_layer: &[Vec<u64>], layer_index: usize) -> &[u64] {
    demand_counts_by_layer
        .get(layer_index)
        .map_or(&[], Vec::as_slice)
}

fn table_trim_view<Page: ExpertSlotPage>(
    table: &ExpertSlotTable<Page>,
    decode_demand_count_by_expert: &[u64],
    prefill_demand_count_by_expert: &[u64],
) -> TableTrimView {
    let mut held_slot_demand = Vec::with_capacity(table.occupied_slot_count);
    for (slot, expert_id) in table.expert_id_by_slot.iter().enumerate() {
        let Some(expert_id) = *expert_id else {
            continue;
        };
        held_slot_demand.push(HeldSlotDemand {
            slot,
            decode_demand_count: decode_demand_count_by_expert
                .get(expert_id)
                .copied()
                .unwrap_or(0),
            prefill_demand_count: prefill_demand_count_by_expert
                .get(expert_id)
                .copied()
                .unwrap_or(0),
            read_count: table.read_count_by_slot.get(slot).copied().unwrap_or(0),
        });
    }
    TableTrimView {
        slot_bytes: table.full_padded_payload_bytes / table.slot_count().max(1) as u64,
        slot_count: table.slot_count(),
        held_slot_demand,
    }
}

/// The trim runs under the limit in force when the capacity falls: a live
/// lower takes it before the smaller limit is installed. Both tables exist
/// until the old one is released, so the rebuild has to fit beside it.
fn rebuild_fits_beside_the_old_table(runtime: &MlxRuntime, rebuilt_table_bytes: u64) -> bool {
    let Ok(memory_snapshot) = runtime.memory_snapshot() else {
        return false;
    };
    rebuild_fits_within(
        memory_snapshot.active_memory_bytes() as u64,
        rebuilt_table_bytes,
        runtime.memory_limits().active_memory_limit_bytes() as u64,
    )
}

/// Scales decode-handoff rebalance slack proportionally with table size
/// (16.7%, floored at `minimum_slack_slots`) so large warm tables (e.g. 185
/// slots on 512-expert models) skip marginal synchronous GPU rebuilds while
/// tight low-memory tables still trim excess.
pub(super) const fn effective_rebalance_slack_slots(
    target_slot_count: usize,
    minimum_slack_slots: usize,
) -> usize {
    let proportional_slack_slots = target_slot_count / 6;
    if proportional_slack_slots > minimum_slack_slots {
        proportional_slack_slots
    } else {
        minimum_slack_slots
    }
}

/// Pure: whether a rebuilt table of `rebuilt_table_bytes`, allocated while
/// `active_memory_bytes` are in use, stays within the installed limit.
pub(super) fn rebuild_fits_within(
    active_memory_bytes: u64,
    rebuilt_table_bytes: u64,
    active_memory_limit_bytes: u64,
) -> bool {
    // A sum past the range would saturate to the largest limit and pass.
    active_memory_bytes
        .checked_add(rebuilt_table_bytes)
        .is_some_and(|needed_memory_bytes| needed_memory_bytes <= active_memory_limit_bytes)
}

/// The kept experts gathered into a table of their own, evaluated and
/// detached so it no longer pins the table it was gathered from.
fn weights_holding_only<Page: ExpertSlotPage>(
    runtime: &MlxRuntime,
    table_weights: &Page,
    kept_slots: &[usize],
) -> Result<Page, String> {
    let kept_weights = table_weights
        .gather_slots(runtime, kept_slots)
        .map_err(|gather_error| gather_error.to_string())?;
    materialize_and_detach_table_weights(runtime, &kept_weights)
        .map_err(|runtime_error| runtime_error.to_string())?;
    Ok(kept_weights)
}

/// Moves the kept slots' experts and their read history into slots
/// `0..kept_slots.len()` of the rebuilt table.
fn install_kept_slots<Page: ExpertSlotPage>(
    table: &mut ExpertSlotTable<Page>,
    kept_weights: Page,
    kept_slots: &[usize],
) {
    let mut expert_id_by_slot = Vec::with_capacity(kept_slots.len());
    let mut read_count_by_slot = Vec::with_capacity(kept_slots.len());
    let mut decode_policy_by_slot = Vec::with_capacity(kept_slots.len());
    table.slot_by_expert_id.clear();
    for (rebuilt_slot, &kept_slot) in kept_slots.iter().enumerate() {
        let expert_id = table.expert_id_by_slot[kept_slot];
        if let Some(expert_id) = expert_id {
            table.slot_by_expert_id.insert(expert_id, rebuilt_slot);
        }
        expert_id_by_slot.push(expert_id);
        read_count_by_slot.push(
            table
                .read_count_by_slot
                .get(kept_slot)
                .copied()
                .unwrap_or(0),
        );
        decode_policy_by_slot.push(
            table
                .decode_policy_by_slot
                .get(kept_slot)
                .copied()
                .unwrap_or_default(),
        );
    }
    table.full_padded_payload_bytes = kept_weights.resident_payload_byte_count();
    table.weights = kept_weights;
    table.expert_id_by_slot = expert_id_by_slot;
    table.read_count_by_slot = read_count_by_slot;
    table.decode_policy_by_slot = decode_policy_by_slot;
    table.occupied_slot_count = kept_slots.len();
    table.payload_bytes = table
        .per_expert_payload_bytes
        .saturating_mul(kept_slots.len() as u64);
}

#[cfg(test)]
#[path = "hot_expert_trim_tests.rs"]
mod hot_expert_trim_tests;
