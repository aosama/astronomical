//! Prepares pager-backed expert retention for decode after prompt prefill.
//!
//! Entering the reply phase is one event for the memory governor: a reply
//! step needs far fewer MLX working buffers than a prompt step, so the expert
//! astro expert cache's capacity rises (issue #2221). This file then fills that capacity:
//! whole layers the plan chose, no more than the reply's whole-layer keep
//! count allows (`decode_whole_layer_keep`, issue #2338), and hot-expert
//! slots on the layers left, sized from the room the whole layers leave.
//! Filling is best-effort because missing routes remain correct through
//! operation-local streaming.

use ipc_protocol::RequestId;

use crate::{InferenceEngineError, PerformanceAttribution, PerformanceOperation};

use crate::qwen3_5_text::inference_execution::Qwen3_5EngineState;
use crate::qwen3_5_text::model::Qwen3_5Model;

impl Qwen3_5EngineState {
    /// Tells the memory governor the reply begins, then fills the capacity
    /// it answers with.
    ///
    /// Call this exactly once, after the last prefill chunk has synchronized and
    /// cleaned allocator storage, and before the first decode forward. The
    /// request flag `generation_residency_preparation_attempted` is the one-shot guard.
    pub(in crate::qwen3_5_text::inference_execution) fn prepare_decode_expert_residency_after_prefill(
        &mut self,
        request_id: RequestId,
        active_request: &mut crate::qwen3_5_text::inference_execution::engine_request::Qwen3_5EngineRequest,
    ) -> Result<(), InferenceEngineError> {
        let Some(model) = self.core.model.as_mut() else {
            return Err(
                crate::qwen3_5_text::inference_execution::fatal_engine_error(
                    "Qwen3.5 engine lost its loaded model",
                ),
            );
        };
        crate::qwen3_5_text::inference_execution::sparse_kv_offload_handoff::maybe_offload_qwen4_sparse_kv_after_prefill(
            request_id,
            model,
            active_request,
        );
        model.govern_reply_start();
        model.reply_measurement.stage_tally.begin_reply();
        let context_token_count =
            u64::try_from(active_request.input_token_ids.len()).unwrap_or(u64::MAX);
        plan_expert_layer_states_for_reply_or_forget(
            request_id,
            model,
            &mut active_request.performance_attribution,
        );
        let planned_complete_layer_indexes_to_seat = model.expert_layers_to_seat_before_reply();
        // The warm floor must survive seating, so seating is capped to the
        // budget the floor leaves free BEFORE any layer streams: otherwise
        // the handoff streams complete layers it immediately evicts below.
        let complete_layer_indexes_to_seat =
            crate::qwen3_5_text::inference_execution::decode_whole_layer_keep::cap_seating_to_whole_layer_keep_count(
                model,
                &cap_complete_layer_seating_to_decode_warm_floor(
                    model,
                    &planned_complete_layer_indexes_to_seat,
                ),
            );
        seat_planned_complete_layers_and_report(
            request_id,
            model,
            &mut active_request.performance_attribution,
            planned_complete_layer_indexes_to_seat.len(),
            &complete_layer_indexes_to_seat,
        );
        // astro expert cache bookkeeping after seating and materialization. Decode admission
        // takes its own MLX snapshot next.
        let expert_statistics = model.astro_expert_cache_statistics();
        let total_layer_count = model
            .expert_pager
            .as_ref()
            .map_or(0, |expert_pager| expert_pager.layer_count());
        tracing::info!(
            request_id = request_id.value(),
            context_token_count,
            total_layer_count,
            resident_expert_count = expert_statistics.entry_count,
            resident_expert_payload_bytes = expert_statistics.resident_payload_byte_count,
            "generation preparation seated leftover complete layers before decode"
        );
        // Complete-layer seating may have used the capacity before the hot
        // tables were sized; enforce the distributed floor first so the slot
        // count below sees room that can warm every unseated layer (issue
        // #373's mixed serving depends on nonzero tables to matter at all).
        crate::qwen3_5_text::inference_execution::decode_whole_layer_keep::release_complete_layers_beyond_keep_count(
            request_id, model,
        );
        enforce_decode_warm_slot_floor(
            request_id,
            model,
            usize::try_from(model.config.experts_per_token()).unwrap_or(1),
        );
        install_and_rebalance_decode_warm_slot_budgets(request_id, model);
        Ok(())
    }
}

/// Computes per-layer warm-slot budgets at decode handoff, installs them on
/// `model`, and trims any oversize warm tables beyond the rebalance slack.
fn install_and_rebalance_decode_warm_slot_budgets(request_id: RequestId, model: &Qwen3_5Model) {
    let per_layer_warm_slots = decode_warm_slot_counts_by_layer(model);
    let hot_expert_warm_slot_count = summary_warm_slot_count(&per_layer_warm_slots);
    model.set_hot_expert_warm_slot_counts_by_layer(
        per_layer_warm_slots.clone(),
        hot_expert_warm_slot_count,
        model.kept_expert_capacity_bytes(),
    );
    let rebalanced_layer_count =
        model
            .astro_expert_cache
            .as_ref()
            .map_or(0, |astro_expert_cache| {
                astro_expert_cache
                    .borrow_mut()
                    .trim_layers_exceeding_slot_targets(
                        &model.runtime,
                        &per_layer_warm_slots,
                        DECODE_HANDOFF_REBALANCE_SLACK_SLOTS,
                    )
            });
    if rebalanced_layer_count > 0 {
        let _ = model.runtime.reset_peak_memory();
    }
    tracing::info!(
        request_id = request_id.value(),
        hot_expert_warm_slot_count,
        rebalanced_layer_count,
        min_layer_warm_slots = per_layer_warm_slots.iter().copied().min().unwrap_or(0),
        max_layer_warm_slots = per_layer_warm_slots.iter().copied().max().unwrap_or(0),
        "decode hot-expert warm capacity decided at handoff"
    );
}

/// Plans which expert layers the reply keeps, and forgets any plan when
/// planning fails.
fn plan_expert_layer_states_for_reply_or_forget(
    request_id: RequestId,
    model: &Qwen3_5Model,
    performance_attribution: &mut PerformanceAttribution,
) {
    let residency_preparation_result = performance_attribution.measure_operation(
        PerformanceOperation::GenerationPreparation,
        |performance_attribution| model.plan_expert_layer_states_for_reply(performance_attribution),
    );
    if let Err(residency_preparation_error) = residency_preparation_result {
        // The plan is an accelerator, not a correctness gate. Without
        // one no extra layer is read in at the reply's start, which is
        // slower but preserves exact model execution and the user's request.
        model.forget_expert_layer_states();
        tracing::warn!(
            request_id = request_id.value(),
            error = %residency_preparation_error,
            "continued decode with operation-local expert streaming after optional residency planning failed"
        );
    }
}

/// Seats the complete layers chosen for the reply start and logs the outcome.
/// A seating failure is logged and decode continues, because a layer left
/// unseated is still served correctly by operation-local streaming.
fn seat_planned_complete_layers_and_report(
    request_id: RequestId,
    model: &Qwen3_5Model,
    performance_attribution: &mut PerformanceAttribution,
    planned_complete_layer_count: usize,
    complete_layer_indexes_to_seat: &[usize],
) {
    match model
        .seat_complete_layers_before_decode(complete_layer_indexes_to_seat, performance_attribution)
    {
        Ok(seated_payload_bytes) => {
            tracing::info!(
                request_id = request_id.value(),
                planned_complete_layer_count,
                warm_floor_capped_complete_layer_count = complete_layer_indexes_to_seat.len(),
                seated_payload_bytes,
                "seated planned complete layers before decode"
            );
        }
        Err(seating_error) => {
            tracing::warn!(
                request_id = request_id.value(),
                error = %seating_error,
                "continued decode after planned complete-layer seating failed"
            );
        }
    }
}

/// Slack above a layer's per-layer target before decode handoff trims an
/// oversize surviving table to free room for skewed or evicted layers.
/// Measured on 10 GB cold 35B-A3B: slack 12 left surviving tables oversize
/// enough to cause 94 `table_refused` events (`42.91 tok/s`), whereas slack 4
/// trimmed them at handoff (`table_refused = 8`, `43.99 tok/s`).
const DECODE_HANDOFF_REBALANCE_SLACK_SLOTS: usize = 4;

/// Computes demand-weighted warm-slot caps for every sparse layer within the
/// room left in `astro_expert_cache` for partial tables.
pub(in crate::qwen3_5_text) fn decode_warm_slot_counts_by_layer(
    model: &Qwen3_5Model,
) -> Vec<usize> {
    let Some(expert_pager) = model.expert_pager.as_ref() else {
        return Vec::new();
    };
    let layer_plans = expert_pager.layer_plans();
    if layer_plans.is_empty() {
        return Vec::new();
    }
    // Reserve 2% headroom below the byte capacity so table padding and
    // alignment never push resident bytes into `table_refused` during in-graph
    // lookup growth.
    let warm_budget_bytes = decode_warm_budget_bytes(model).saturating_mul(98) / 100;
    let (prefill_demand_by_layer, decode_demand_by_layer, complete_flags) =
        per_layer_demand_and_completion(model, layer_plans);
    let mut layer_inputs = Vec::with_capacity(layer_plans.len());
    for (layer_index, layer_plan) in layer_plans.iter().enumerate() {
        let per_expert_payload_bytes =
            crate::qwen3_5_text::expert_streaming::retained_expert_layer_page_payload_bytes(
                layer_plan, 1,
            )
            .unwrap_or(0);
        layer_inputs.push(crate::qwen3_5_text::inference_execution::per_layer_warm_slot_budget::LayerWarmBudgetInput {
            expert_capacity: layer_plan.expert_capacity,
            per_expert_payload_bytes,
            is_complete_layer: complete_flags[layer_index],
            prefill_demand_counts: prefill_demand_by_layer
                .get(layer_index)
                .map_or(&[], Vec::as_slice),
            decode_demand_counts: decode_demand_by_layer
                .get(layer_index)
                .map_or(&[], Vec::as_slice),
        });
    }
    let experts_per_token = usize::try_from(model.config.experts_per_token()).unwrap_or(1);
    crate::qwen3_5_text::inference_execution::per_layer_warm_slot_budget::allocate_per_layer_warm_slots(
        warm_budget_bytes,
        &layer_inputs,
        crate::minimum_decode_warm_slot_count(experts_per_token),
    )
}

/// Mean nonzero per-layer warm-slot cap, for telemetry and fallback callers.
pub(in crate::qwen3_5_text) fn summary_warm_slot_count(per_layer_warm_slots: &[usize]) -> usize {
    let mut nonzero_count = 0_usize;
    let mut total_slots = 0_usize;
    for &slot_count in per_layer_warm_slots {
        if slot_count > 0 {
            nonzero_count += 1;
            total_slots = total_slots.saturating_add(slot_count);
        }
    }
    total_slots.checked_div(nonzero_count).unwrap_or(0)
}

fn per_layer_demand_and_completion(
    model: &Qwen3_5Model,
    layer_plans: &[engine_core::expert_paging::QuantizedExpertLayerPlan],
) -> (Vec<Vec<u64>>, Vec<Vec<u64>>, Vec<bool>) {
    let Some(astro_expert_cache) = model.astro_expert_cache.as_ref() else {
        return (Vec::new(), Vec::new(), vec![false; layer_plans.len()]);
    };
    let borrowed_cache = astro_expert_cache.borrow();
    let (prefill_demand_by_layer, decode_demand_by_layer) = borrowed_cache.demand_counts_snapshot();
    let mut complete_flags = Vec::with_capacity(layer_plans.len());
    for (layer_index, layer_plan) in layer_plans.iter().enumerate() {
        complete_flags
            .push(borrowed_cache.has_complete_layer(layer_index, layer_plan.expert_capacity));
    }
    (
        prefill_demand_by_layer,
        decode_demand_by_layer,
        complete_flags,
    )
}

/// The first sparse layer plan's paging geometry, shared by the decode
/// warm-floor enforcement so it prices bytes consistently.
struct DecodeWarmLayerGeometry {
    expert_capacity: usize,
    per_expert_payload_bytes: u64,
    sparse_layer_count: usize,
}

/// Reads the first sparse layer plan's expert capacity, one expert's payload
/// bytes averaged over every sparse layer, and the pager's sparse layer
/// count.
///
/// `None` means no warm decision applies — no pager, no layer plans, or no
/// layer that can price its experts — and every caller
/// treats that as "size to zero" rather than inventing a fallback geometry.
fn decode_warm_layer_geometry(model: &Qwen3_5Model) -> Option<DecodeWarmLayerGeometry> {
    let expert_pager = model.expert_pager.as_ref()?;
    let first_layer_plan = expert_pager.layer_plans().first()?;
    // Priced at the mean over every layer: a mixed-precision model's first
    // layer can hold experts twice the size of the rest, and pricing by it
    // left gigabytes of the capacity unused (issue #2338).
    let per_expert_payload_bytes =
        crate::qwen3_5_text::inference_execution::decode_whole_layer_keep::mean_expert_payload_bytes(expert_pager);
    if per_expert_payload_bytes == 0 {
        return None;
    }
    Some(DecodeWarmLayerGeometry {
        expert_capacity: first_layer_plan.expert_capacity,
        per_expert_payload_bytes,
        sparse_layer_count: expert_pager.layer_count(),
    })
}

/// The room the warm tables share: the capacity the memory governor set for
/// the reply phase, less the layers held whole.
///
/// The warm tables' own experts are not subtracted. This is re-read after
/// every reply step to size the tables, and subtracting what the tables
/// already held made each re-size shrink them toward the floor as they
/// filled: replies at half the model's size kept every table at 16 experts
/// and left about 0.6 GB of the capacity unused (issue #2338). Every sizing
/// decision in this file reads the room through this one function, so they
/// agree.
fn decode_warm_budget_bytes(model: &Qwen3_5Model) -> u64 {
    model
        .kept_expert_capacity_bytes()
        .saturating_sub(held_whole_layer_payload_bytes(model))
}

/// Payload bytes of the layers the `astro_expert_cache` holds whole.
fn held_whole_layer_payload_bytes(model: &Qwen3_5Model) -> u64 {
    let mut held_whole_bytes = 0_u64;
    for layer_residency in model.current_expert_layer_residencies() {
        if layer_residency.class == crate::RetainedExpertPageClass::StableCompleteLayer {
            held_whole_bytes = held_whole_bytes.saturating_add(layer_residency.payload_bytes);
        }
    }
    held_whole_bytes
}

/// Evicts the coldest complete layers until the warm budget can seat the
/// minimum decode warm floor across every unseated sparse layer.
///
/// Issue #373's mixed serving only pays off when the warm tables hold
/// something: concentrated complete-layer seating at the handoff can
/// otherwise consume the whole retained budget and leave every unseated
/// layer re-streaming its routed pages per token. The floor is one token's
/// routing (`minimum_decode_warm_slot_count`) per sparse layer — exactly
/// the previous token's routes plus prefetch landing room. Complete layers
/// are the eviction source because a spread of partial tables covers
/// strictly more of the next token's routes per byte than full coverage of
/// a few layers; the coldest-first selector keeps the layers the request
/// actually routes to seated the longest.
fn enforce_decode_warm_slot_floor(
    request_id: RequestId,
    model: &Qwen3_5Model,
    experts_per_token: usize,
) {
    let Some(layer_geometry) = decode_warm_layer_geometry(model) else {
        return;
    };
    if layer_geometry.expert_capacity == 0
        || layer_geometry.per_expert_payload_bytes == 0
        || layer_geometry.sparse_layer_count == 0
    {
        return;
    }
    // Reserve 2% headroom below the byte capacity so table padding and
    // alignment never push resident bytes into `table_refused` during in-graph
    // lookup growth.
    let warm_budget_bytes = decode_warm_budget_bytes(model).saturating_mul(98) / 100;
    let retained_topology_snapshot = match model.astro_expert_cache.as_ref() {
        Some(astro_expert_cache) => astro_expert_cache
            .borrow()
            .topology_snapshot(layer_geometry.expert_capacity),
        None => Vec::new(),
    };
    let eviction_indexes = crate::decode_warm_floor_eviction_indexes(
        &retained_topology_snapshot,
        warm_budget_bytes,
        layer_geometry.per_expert_payload_bytes,
        crate::minimum_decode_warm_slot_count(experts_per_token),
        layer_geometry.sparse_layer_count,
    );
    let evicted_complete_layer_count = eviction_indexes.len();
    for coldest_complete_layer_index in eviction_indexes {
        if !model.remove_retained_expert_layer(coldest_complete_layer_index) {
            break;
        }
    }
    if evicted_complete_layer_count > 0 {
        tracing::info!(
            request_id = request_id.value(),
            evicted_complete_layer_count,
            "evicted cold complete layers to fund the decode warm-slot floor"
        );
    }
}

/// Caps the complete-layer seating list to the budget the warm floor leaves.
///
/// Runs before any seating streams a byte, so the handoff never pays the
/// solid-state-drive read and decode cost of a complete layer the floor
/// would evict moments later. Layers beyond the cap stay unseated; the
/// residency plan's later refreshes can still seat them if decode evidence
/// ever frees the budget.
fn cap_complete_layer_seating_to_decode_warm_floor(
    model: &Qwen3_5Model,
    planned_complete_layer_indexes_to_seat: &[usize],
) -> Vec<usize> {
    let Some(expert_pager) = model.expert_pager.as_ref() else {
        return planned_complete_layer_indexes_to_seat.to_vec();
    };
    let experts_per_token = usize::try_from(model.config.experts_per_token()).unwrap_or(1);
    let geometries = match crate::qwen3_5_text::model::phase_aware_expert_residency::retained_expert_layer_geometries(
        expert_pager.layer_plans(), experts_per_token
    ) {
        Ok(geometries) => geometries,
        Err(geometry_error) => {
            tracing::warn!(error = %geometry_error, "skipped decode seating after invalid expert geometry");
            return Vec::new();
        }
    };
    let current_residencies =
        model
            .astro_expert_cache
            .as_ref()
            .map_or_else(Vec::new, |astro_expert_cache| {
                astro_expert_cache.borrow().topology_snapshot(
                    geometries
                        .first()
                        .map_or(0, |geometry| geometry.expert_capacity),
                )
            });
    // Reserve 2% headroom below the byte capacity so table padding and
    // alignment never push resident bytes into `table_refused` during in-graph
    // lookup growth.
    let warm_budget_bytes = decode_warm_budget_bytes(model).saturating_mul(98) / 100;
    crate::memory::decode_seating::complete_layers_within_decode_warm_budget(
        &geometries,
        &current_residencies,
        planned_complete_layer_indexes_to_seat,
        warm_budget_bytes,
    )
}
