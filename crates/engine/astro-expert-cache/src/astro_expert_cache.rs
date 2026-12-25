//! Per-layer expert slot tables for SSD-streamed MoE.
//!
//! A funded multi-token prefill route union can seed a table, and a later read
//! can fill its remaining rows into a complete layer. Decode grows warm tables
//! from routed experts. Refusals from the `astro_expert_cache` budget leave streamed pages
//! operation-local rather than displacing sibling layers.

use std::collections::{HashMap, HashSet};

use ipc_protocol::WorkerDecodeAstroExpertCachePolicy;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use engine_core::expert_paging::{ExpertSlotPage, RetainedExpertReclamation};

use slot_writes::RetainedReferenceOk;

pub use direct_fetch::TableFetchReport;
pub use table_read_through::{PartlyHeldTable, TableNotLookedUp, TableReadThrough, TableRefusal};

mod complete_layer_page;
mod decayed_frequency;
mod decode_astro_expert_cache_policy;
mod decode_surplus_trim;
mod demand_history;
mod demand_phase;
mod demand_recording;
mod direct_fetch;
mod flush;
mod hot_expert_trim;
mod insert;
mod insert_planning;
mod previous_token_prefetch;
mod reclamation;
mod slot_writes;
mod table_read_through;
mod table_slot_map;
mod topology_snapshot;

pub use slot_writes::materialize_and_detach_table_weights;
pub use table_slot_map::{OptimisticTable, TableSlotMap};

#[cfg(test)]
mod test_expert_page;

#[cfg(test)]
mod demand_history_tests;

#[cfg(test)]
mod demand_phase_tests;

#[cfg(test)]
mod memory_behavior_tests;

#[cfg(test)]
mod prefill_seed_tests;

#[cfg(test)]
mod astro_expert_cache_tests;

#[cfg(test)]
mod table_query_tests;

/// Warm-table coverage of one decode token's routed experts.
#[derive(Debug, Eq, PartialEq)]
pub struct RoutedExpertCoverage {
    pub retained_expert_ids: Vec<usize>,
    pub missing_expert_ids: Vec<usize>,
}

/// One layer's slot table: a preallocated weight tensor and its slot map.
#[derive(Debug)]
struct ExpertSlotTable<Page> {
    weights: Page,
    expert_id_by_slot: Vec<Option<usize>>,
    slot_by_expert_id: HashMap<usize, usize>,
    read_count_by_slot: Vec<u64>,
    decode_policy_by_slot: Vec<decode_astro_expert_cache_policy::DecodeExpertSlotState>,
    occupied_slot_count: usize,
    /// Per-expert payload bytes. Used when decode inserts or evicts a slot.
    per_expert_payload_bytes: u64,
    /// Occupied-expert payload. The residency plan validates this against
    /// occupied_count × geometry.expert_payload_bytes.
    payload_bytes: u64,
    /// GPU memory consumed by the weight tensors.
    full_padded_payload_bytes: u64,
    /// How many reply rows the decode step in progress serves: one for a
    /// reply token, several for a drafted forward. The limits on what one
    /// step may seat and replace are per reply token, so a step of several
    /// rows gets that many times each.
    decode_step_row_count: usize,
}

impl<Page> ExpertSlotTable<Page> {
    fn slot_count(&self) -> usize {
        self.expert_id_by_slot.len()
    }
}

/// Streamed miss page waiting until the current forward has evaluated.
#[derive(Debug)]
struct PendingSlotInsert<Page> {
    layer_index: usize,
    expert_ids: Vec<usize>,
    weights: Page,
    /// Slot capacity for the table created by this insert, decided by the
    /// memory package's warm-capacity policy at queue time.
    warm_slot_count: usize,
    is_decode_demand: bool,
    /// Issue #537: leftover-only insert. Never evicts an occupied slot.
    no_evict: bool,
}

/// RAM-resident expert slot tables keyed by decoder index.
#[derive(Debug)]
pub struct AstroExpertCache<Page> {
    tables_by_layer: Vec<Option<ExpertSlotTable<Page>>>,
    decayed_frequency_by_layer: Vec<decayed_frequency::LayerDecayedFrequency>,
    pending_inserts: Vec<PendingSlotInsert<Page>>,
    /// Per-request prompt-prefill demand counts: what the current request's
    /// route union needs admitted now. Cleared when each request opens its
    /// prefill window (`demand_phase`), weighted so the final chunk's token
    /// density ranks the prompt tail.
    prefill_demand_counts_by_layer: Vec<Vec<u64>>,
    /// Lifetime decode demand counts: what generated tokens keep re-using,
    /// across requests within this session and seeded from the persisted
    /// decode record at startup. Halved at every generation persistence so
    /// idle experts fade while hot ones re-climb (`demand_history`).
    decode_demand_counts_by_layer: Vec<Vec<u64>>,
    /// The persisted prefill record as last written, kept so the next
    /// persistence can age it and merge the current request's window
    /// (`demand_history`).
    persisted_prefill_demand_counts_by_layer: Vec<Vec<u64>>,
    /// The persisted decode record as loaded, frozen for insert-time
    /// historical hotness checks (`demand_history`). In-session warmth is
    /// earned through live reuse scores, not through this copy.
    persisted_decode_demand_counts_by_layer: Vec<Vec<u64>>,
    /// Which serving phase demand evidence is currently recorded into
    /// (`demand_phase`); decides the stream `record_expert_demand` feeds.
    demand_phase: demand_phase::ExpertDemandPhase,
    /// Prefill-scoped demand multiplier (final-chunk boost). Decode evidence
    /// ignores it; see `demand_recording`.
    demand_assignment_weight: u64,
    resident_payload_bytes: u64,
    /// How many bytes of experts this astro expert cache may keep. Set only through
    /// `set_capacity`, by the one owner of the memory ledger (issue #2221);
    /// nothing else limits or empties the astro expert cache.
    capacity_bytes: u64,
    decode_astro_expert_cache_policy: WorkerDecodeAstroExpertCachePolicy,
    decode_forward_active: bool,
    decode_step_epoch: u64,
    slot_replacement_count: u64,
    decode_slot_eviction_count: u64,
    eviction_count: u64,
    disk_page_load_count: u64,
    disk_batch_load_count: u64,
    /// Routed experts written into warm tables (evidence of hot experts held in the `astro_expert_cache`).
    warm_expert_insert_count: u64,
    /// Previous-token experts parked in leftover slots and not yet demanded.
    prefetched_unconsumed_experts: HashSet<(usize, usize)>,
    prefetch_issue_count: u64,
    prefetch_capacity_drop_count: u64,
    prefetch_payload_bytes: u64,
}

impl<Page: ExpertSlotPage> AstroExpertCache<Page> {
    /// An empty `astro_expert_cache` under the baseline decode policy.
    #[must_use]
    pub fn new(layer_count: usize) -> Self {
        Self::new_with_decode_astro_expert_cache_policy(
            layer_count,
            WorkerDecodeAstroExpertCachePolicy::Baseline,
        )
    }

    pub fn new_with_decode_astro_expert_cache_policy(
        layer_count: usize,
        decode_astro_expert_cache_policy: WorkerDecodeAstroExpertCachePolicy,
    ) -> Self {
        Self {
            tables_by_layer: (0..layer_count).map(|_| None).collect(),
            decayed_frequency_by_layer: (0..layer_count)
                .map(|_| decayed_frequency::LayerDecayedFrequency::default())
                .collect(),
            pending_inserts: Vec::new(),
            prefill_demand_counts_by_layer: (0..layer_count).map(|_| Vec::new()).collect(),
            decode_demand_counts_by_layer: (0..layer_count).map(|_| Vec::new()).collect(),
            persisted_prefill_demand_counts_by_layer: Vec::new(),
            persisted_decode_demand_counts_by_layer: Vec::new(),
            demand_phase: demand_phase::ExpertDemandPhase::Prefill,
            demand_assignment_weight: 1,
            resident_payload_bytes: 0,
            capacity_bytes: 0,
            decode_astro_expert_cache_policy,
            decode_forward_active: false,
            decode_step_epoch: 0,
            slot_replacement_count: 0,
            decode_slot_eviction_count: 0,
            eviction_count: 0,
            disk_page_load_count: 0,
            disk_batch_load_count: 0,
            warm_expert_insert_count: 0,
            prefetched_unconsumed_experts: HashSet::new(),
            prefetch_issue_count: 0,
            prefetch_capacity_drop_count: 0,
            prefetch_payload_bytes: 0,
        }
    }

    pub fn begin_decode_forward(&mut self) {
        self.begin_decode_forward_of_rows(1);
    }

    /// Begins a decode step that serves `reply_row_count` reply rows in one
    /// forward: a reply token, or the rows of a drafted forward.
    pub fn begin_decode_forward_of_rows(&mut self, reply_row_count: usize) {
        self.decode_forward_active = true;
        // The first decode forward of a generation switches the demand
        // stream: prefill evidence served its admission purpose, and decode
        // evidence — the lifetime stream — takes over. The final-chunk boost
        // multiplier is prefill-scoped, so the switch also restores plain
        // weight (see `demand_phase` and `demand_recording`).
        self.demand_phase = demand_phase::ExpertDemandPhase::Decode;
        self.demand_assignment_weight = 1;
        if self.decode_astro_expert_cache_policy == WorkerDecodeAstroExpertCachePolicy::Candidate {
            self.decode_step_epoch = self.decode_step_epoch.saturating_add(1);
            for table in self.tables_by_layer.iter_mut().flatten() {
                table.decode_step_row_count = reply_row_count.max(1);
                for decode_policy_state in &mut table.decode_policy_by_slot {
                    decode_policy_state.expire_probationary_admission(self.decode_step_epoch);
                }
            }
        }
    }

    pub fn end_decode_forward(&mut self) {
        self.decode_forward_active = false;
    }

    pub fn take_decode_slot_eviction_count(&mut self) -> u64 {
        std::mem::take(&mut self.decode_slot_eviction_count)
    }

    /// Counts streamed expert payloads and storage batches read this session.
    /// Forgets the reads counted so far, for the reads made while the model
    /// loaded: they served no request.
    pub fn forget_disk_loads_made_while_loading(&mut self) {
        self.disk_page_load_count = 0;
        self.disk_batch_load_count = 0;
    }

    pub fn record_disk_load(&mut self, expert_count: usize, batch_count: usize) {
        self.disk_page_load_count = self
            .disk_page_load_count
            .saturating_add(u64::try_from(expert_count).unwrap_or(u64::MAX));
        self.disk_batch_load_count = self
            .disk_batch_load_count
            .saturating_add(u64::try_from(batch_count).unwrap_or(u64::MAX));
    }

    /// Route experts absent from this layer's table, or `None` when the layer
    /// has no table. Sorted and deduplicated for one positional-range read.
    #[must_use]
    pub fn missing_route_expert_ids(
        &self,
        layer_index: usize,
        routed_expert_ids: &[usize],
    ) -> Option<Vec<usize>> {
        let table = self.tables_by_layer.get(layer_index)?.as_ref()?;
        let mut missing_route_expert_ids = routed_expert_ids.to_vec();
        missing_route_expert_ids.sort_unstable();
        missing_route_expert_ids.dedup();
        missing_route_expert_ids
            .retain(|expert_id| !table.slot_by_expert_id.contains_key(expert_id));
        Some(missing_route_expert_ids)
    }

    /// Every expert of the layer absent from its table, or `None` when the
    /// layer has no table: the one read set that completes a partial table.
    pub fn non_resident_expert_ids(
        &self,
        layer_index: usize,
        expert_capacity: usize,
    ) -> Option<Vec<usize>> {
        let table = self.tables_by_layer.get(layer_index)?.as_ref()?;
        Some(
            (0..expert_capacity)
                .filter(|expert_id| !table.slot_by_expert_id.contains_key(expert_id))
                .collect(),
        )
    }

    /// Occupied slots of this layer's table, zero when the layer has no table.
    pub fn occupied_slot_count(&self, layer_index: usize) -> usize {
        self.tables_by_layer
            .get(layer_index)
            .and_then(|table| table.as_ref())
            .map_or(0, |table| table.occupied_slot_count)
    }

    /// Seats a complete expert layer if it fits leftover budget. Returns false
    /// when the page must stay operation-local so other complete layers survive.
    pub fn try_adopt_complete_layer(
        &mut self,
        runtime: &MlxRuntime,
        layer_index: usize,
        expert_ids: &[usize],
        streamed_weights: &Page,
    ) -> Result<bool, MlxRuntimeError> {
        if self.has_complete_layer(layer_index, expert_ids.len()) {
            return Ok(true);
        }
        let incoming_payload_bytes = streamed_weights.resident_payload_byte_count();
        let existing_payload_bytes = self
            .tables_by_layer
            .get(layer_index)
            .and_then(|table| table.as_ref())
            .map_or(0, |table| table.full_padded_payload_bytes);
        let projected_payload_bytes = self
            .resident_payload_bytes
            .saturating_sub(existing_payload_bytes)
            .saturating_add(incoming_payload_bytes);
        if projected_payload_bytes > self.capacity_bytes {
            return Ok(false);
        }
        self.remove_layer(layer_index);
        self.insert_streamed_experts(runtime, layer_index, expert_ids, streamed_weights, &[], 0)
            .map(|written_count| written_count > 0)
    }

    #[must_use]
    pub fn has_complete_layer(&self, layer_index: usize, expert_capacity: usize) -> bool {
        let Some(Some(table)) = self.tables_by_layer.get(layer_index) else {
            return false;
        };
        expert_capacity > 0 && table.occupied_slot_count == expert_capacity
    }

    /// Lets go of every page queued for a table by a forward that did not
    /// finish, and says how many there were. Each queued insert holds its
    /// streamed page until the flush after evaluation; a forward that fails
    /// never reaches that flush, so run again it would hold both attempts'
    /// pages.
    pub fn discard_pending_inserts(&mut self) -> usize {
        std::mem::take(&mut self.pending_inserts).len()
    }

    /// Queues the streamed routed experts of one decode forward for hot-expert
    /// retention. The queue drains after the forward's arrays are evaluated, so
    /// warming never stalls the token that produced the experts. Whole routed
    /// sets are queued even when the table already holds some of them; the
    /// insert skips contained experts and the rows stay aligned with the
    /// streamed page.
    pub fn queue_pending_routed_expert_insert(
        &mut self,
        layer_index: usize,
        expert_ids: &[usize],
        streamed_weights: &Page,
        warm_slot_count: usize,
    ) -> Result<(), MlxRuntimeError> {
        if expert_ids.is_empty() {
            return Ok(());
        }
        self.pending_inserts.push(PendingSlotInsert {
            layer_index,
            expert_ids: expert_ids.to_vec(),
            weights: streamed_weights.retained_reference_ok(),
            warm_slot_count,
            is_decode_demand: self.decode_forward_active,
            no_evict: false,
        });
        Ok(())
    }

    /// Queues already-streamed experts for a leftover-only insert after eval.
    pub fn queue_pending_prefetch_insert(
        &mut self,
        layer_index: usize,
        expert_ids: &[usize],
        streamed_weights: &Page,
        warm_slot_count: usize,
    ) -> Result<(), MlxRuntimeError> {
        if expert_ids.is_empty() {
            return Ok(());
        }
        self.pending_inserts.push(PendingSlotInsert {
            layer_index,
            expert_ids: expert_ids.to_vec(),
            weights: streamed_weights.retained_reference_ok(),
            warm_slot_count,
            is_decode_demand: false,
            no_evict: true,
        });
        Ok(())
    }

    /// Counts one served read for each routed expert present in the layer's
    /// table, feeding the least-frequently-used eviction order so a stable hot
    /// set outlives one-off routing noise.
    /// Records routed reads for the least-frequently-used eviction order.
    pub fn record_routed_reads(&mut self, layer_index: usize, expert_ids: &[usize]) {
        if let Some(layer_frequency) = self.decayed_frequency_by_layer.get_mut(layer_index) {
            layer_frequency.record_route_step(expert_ids);
        }
        let record_candidate_decode_reuse = self.decode_forward_active
            && self.decode_astro_expert_cache_policy
                == WorkerDecodeAstroExpertCachePolicy::Candidate;
        let decode_step_epoch = self.decode_step_epoch;
        let Some(Some(table)) = self.tables_by_layer.get_mut(layer_index) else {
            return;
        };
        for expert_id in expert_ids {
            if let Some(slot) = table.slot_by_expert_id.get(expert_id)
                && let Some(read_count) = table.read_count_by_slot.get_mut(*slot)
            {
                *read_count = read_count.saturating_add(1);
                if record_candidate_decode_reuse
                    && let Some(decode_policy_state) = table.decode_policy_by_slot.get_mut(*slot)
                {
                    decode_policy_state.record_decode_reuse(decode_step_epoch);
                }
            }
        }
    }

    /// Probes warm-table coverage for one decode token's routed experts.
    ///
    /// Issue #373: the all-or-nothing rule serves a token from retained RAM only
    /// when every routed expert is warm. Measuring how often tokens arrive
    /// partially covered is the prerequisite for deciding whether mixed serving
    /// is worth its added forward path. This probe reads no arrays and builds no
    /// page, so classification stays free for tokens that cannot be served.
    #[must_use]
    pub fn routed_expert_coverage(
        &self,
        layer_index: usize,
        routed_expert_ids: &[usize],
    ) -> RoutedExpertCoverage {
        let Some(Some(table)) = self.tables_by_layer.get(layer_index) else {
            return RoutedExpertCoverage {
                retained_expert_ids: Vec::new(),
                missing_expert_ids: routed_expert_ids.to_vec(),
            };
        };
        let mut retained_expert_ids = Vec::new();
        let mut missing_expert_ids = Vec::new();
        for routed_expert_id in routed_expert_ids {
            if table.slot_by_expert_id.contains_key(routed_expert_id) {
                retained_expert_ids.push(*routed_expert_id);
            } else {
                missing_expert_ids.push(*routed_expert_id);
            }
        }
        RoutedExpertCoverage {
            retained_expert_ids,
            missing_expert_ids,
        }
    }

    pub fn remove_layer(&mut self, layer_index: usize) -> bool {
        let Some(Some(removed)) = self
            .tables_by_layer
            .get_mut(layer_index)
            .map(|slot| slot.take())
        else {
            return false;
        };
        self.resident_payload_bytes = self
            .resident_payload_bytes
            .saturating_sub(removed.full_padded_payload_bytes);
        self.eviction_count = self.eviction_count.saturating_add(1);
        true
    }

    /// Sets how many bytes of experts the astro expert cache may keep and gives back, in
    /// its own order, whatever no longer fits.
    pub fn set_capacity(&mut self, capacity_bytes: u64) -> RetainedExpertReclamation {
        self.capacity_bytes = capacity_bytes;
        self.trim_to_capacity()
    }
}
