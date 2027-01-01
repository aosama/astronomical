//! Builds one prefill page from warm-table rows plus experts already streamed.
//!
//! When the ceiling refuses to finish a partial layer, the misses for this
//! chunk are already in memory. Re-reading the whole routed union from the
//! file would load experts the table is holding. Concatenating the two sides
//! keeps the single-page prefill forward, which decodes exactly the page it
//! multiplies, so the page contains only the routed union.

use crate::qwen3_5_text::expert_streaming::expert_pager::Qwen3_5PagedExpertWeights;
use crate::qwen3_5_text::{
    PerformanceAttribution, PerformanceCounter, should_complete_partial_layer_in_phase,
};
use engine_core::expert_paging::{ExpertWeightPage, QuantizedExpertPageManifest};
use model_primitives::serving_phase::SessionStreamingPhase;
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_text::model::Qwen3_5Model;
use crate::qwen3_5_text::model::prefill_partial_layer_read::{
    PrefillStorageReadScope, assembled_prefill_expert_order, page_slots_for_expert_ids,
    prefill_storage_read_scope, split_prefill_route,
};

impl Qwen3_5Model {
    /// Whether this chunk may still try to finish the layer in one read. A
    /// drafted reply forward reaches here too; the engine's real phase, not
    /// the route's token count, tells the policy which it is (issue #1715).
    pub(in crate::qwen3_5_text::model) fn prefill_partial_read_scope(
        &self,
        layer_index: usize,
        route_token_count: i32,
        expert_capacity: usize,
        production_default_paging: bool,
    ) -> PrefillStorageReadScope {
        let (resident_expert_count, completion_fits_capacity) =
            match self.astro_expert_cache.as_ref() {
                Some(astro_expert_cache) => {
                    let borrowed_astro_expert_cache = astro_expert_cache.borrow();
                    (
                        borrowed_astro_expert_cache.occupied_slot_count(layer_index),
                        borrowed_astro_expert_cache
                            .can_fit_layer_completion(layer_index, expert_capacity),
                    )
                }
                None => (0, false),
            };
        let completion_is_funded = completion_fits_capacity
            && should_complete_partial_layer_in_phase(
                memory_phase_of_serving_phase(self.current_serving_phase(route_token_count)),
                production_default_paging,
                self.expert_layer_state(layer_index),
                resident_expert_count,
                expert_capacity,
            );
        let layer_completion_was_refused = self
            .prefill_layer_completion_refused
            .borrow()
            .was_refused(layer_index);
        prefill_storage_read_scope(completion_is_funded, layer_completion_was_refused)
    }

    /// Assembles the routed union without another storage read.
    ///
    /// The retained half is counted as a read the table avoided. The missing
    /// half was already counted when it was streamed.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen3_5_text::model) fn assemble_refused_prefill_page(
        &self,
        layer_index: usize,
        expert_capacity: usize,
        routed_expert_ids: &[usize],
        missing_route_expert_ids: &[usize],
        streamed_weights: &Qwen3_5PagedExpertWeights,
        streamed_manifest: &QuantizedExpertPageManifest,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(Qwen3_5PagedExpertWeights, QuantizedExpertPageManifest), TextExecutionError> {
        let route_split = split_prefill_route(routed_expert_ids, missing_route_expert_ids);
        if route_split.missing_expert_ids.is_empty() {
            return Err(TextExecutionError::InvalidInput {
                description: "a covered prefill route had no warm-table page",
            });
        }
        let selected_missing_page = self.optional_selected_missing_prefill_page(
            streamed_weights,
            streamed_manifest,
            &route_split.missing_expert_ids,
        )?;
        if route_split.retained_expert_ids.is_empty() {
            let missing_page = unwrap_or_select_missing_prefill_page(
                &self.runtime,
                selected_missing_page,
                streamed_weights,
                streamed_manifest,
                &route_split.missing_expert_ids,
            )?;
            return manifest_for_assembled_page(
                expert_capacity,
                &route_split.retained_expert_ids,
                &route_split.missing_expert_ids,
                missing_page,
            );
        }
        let Some((retained_page, _)) = self.routed_subset_of_astro_expert_cache_page(
            layer_index,
            &route_split.retained_expert_ids,
            expert_capacity,
        )?
        else {
            return Err(TextExecutionError::InvalidInput {
                description: "a retained prefill expert was missing from the warm table",
            });
        };
        let retained_bytes = retained_page.resident_payload_byte_count();
        self.record_avoided_resident_page(retained_bytes, performance_attribution);
        self.note_operation_local_streamed_page_bytes(retained_bytes);
        let missing_page_ref = selected_missing_page.as_ref().unwrap_or(streamed_weights);
        let assembled_page =
            retained_page.concatenate_expert_pages(&self.runtime, missing_page_ref)?;
        self.note_operation_local_streamed_page_bytes(assembled_page.resident_payload_byte_count());
        manifest_for_assembled_page(
            expert_capacity,
            &route_split.retained_expert_ids,
            &route_split.missing_expert_ids,
            assembled_page,
        )
    }

    /// Selects only the missing subset when `streamed_manifest` holds extra
    /// experts beyond `missing_expert_ids`, accounting for the transient copy.
    fn optional_selected_missing_prefill_page(
        &self,
        streamed_weights: &Qwen3_5PagedExpertWeights,
        streamed_manifest: &QuantizedExpertPageManifest,
        missing_expert_ids: &[usize],
    ) -> Result<Option<Qwen3_5PagedExpertWeights>, TextExecutionError> {
        if missing_expert_ids == streamed_manifest.expert_ids {
            return Ok(None);
        }
        let selected_page = select_streamed_prefill_experts(
            &self.runtime,
            streamed_weights,
            streamed_manifest,
            missing_expert_ids,
        )?;
        self.note_operation_local_streamed_page_bytes(selected_page.resident_payload_byte_count());
        Ok(Some(selected_page))
    }

    /// Records storage bytes a RAM serve avoided, in the opt-in attribution
    /// counter and the always-on session counter at once, so the two ledgers
    /// can never disagree about the same forward (issue #1715). Callers pass
    /// either a routed-union page's measured payload or the value derived by
    /// `no_astro_expert_cache_route_source_bytes` — never a whole layer payload for a
    /// smaller route.
    pub(in crate::qwen3_5_text::model) fn record_avoided_resident_page(
        &self,
        payload_byte_count: u64,
        performance_attribution: &mut PerformanceAttribution,
    ) {
        performance_attribution.record_counter(
            PerformanceCounter::AvoidedCompleteLayerExpertSourcePayloadBytes,
            payload_byte_count,
        );
        if let Some(expert_pager) = self.expert_pager.as_ref() {
            expert_pager.record_session_avoided_source_bytes(payload_byte_count);
        }
    }
}

fn unwrap_or_select_missing_prefill_page(
    runtime: &runtime_integration::MlxRuntime,
    selected_missing_page: Option<Qwen3_5PagedExpertWeights>,
    streamed_weights: &Qwen3_5PagedExpertWeights,
    streamed_manifest: &QuantizedExpertPageManifest,
    missing_expert_ids: &[usize],
) -> Result<Qwen3_5PagedExpertWeights, TextExecutionError> {
    match selected_missing_page {
        Some(selected_page) => Ok(selected_page),
        None => select_streamed_prefill_experts(
            runtime,
            streamed_weights,
            streamed_manifest,
            missing_expert_ids,
        ),
    }
}

fn select_streamed_prefill_experts(
    runtime: &runtime_integration::MlxRuntime,
    streamed_weights: &Qwen3_5PagedExpertWeights,
    streamed_manifest: &QuantizedExpertPageManifest,
    expert_ids: &[usize],
) -> Result<Qwen3_5PagedExpertWeights, TextExecutionError> {
    let Some(page_slots) =
        page_slots_for_expert_ids(&streamed_manifest.page_slot_by_global_expert_id, expert_ids)
    else {
        return Err(TextExecutionError::InvalidInput {
            description: "a streamed prefill expert is absent from its page",
        });
    };
    streamed_weights
        .select_experts(runtime, &page_slots)
        .map_err(TextExecutionError::from)
}

fn manifest_for_assembled_page(
    expert_capacity: usize,
    retained_expert_ids: &[usize],
    missing_expert_ids: &[usize],
    assembled_page: Qwen3_5PagedExpertWeights,
) -> Result<(Qwen3_5PagedExpertWeights, QuantizedExpertPageManifest), TextExecutionError> {
    let Some(expert_order) =
        assembled_prefill_expert_order(retained_expert_ids, missing_expert_ids, expert_capacity)
    else {
        return Err(TextExecutionError::InvalidInput {
            description: "a prefill expert id is outside its layer",
        });
    };
    let payload_byte_count = assembled_page.resident_payload_byte_count();
    Ok((
        assembled_page,
        QuantizedExpertPageManifest {
            expert_ids: expert_order.expert_ids,
            page_slot_by_global_expert_id: expert_order.page_slot_by_global_expert_id,
            source_manifests: Vec::new(),
            payload_byte_count,
        },
    ))
}

/// The memory policy's name for the engine's serving phase.
const fn memory_phase_of_serving_phase(
    serving_phase: SessionStreamingPhase,
) -> crate::qwen3_5_text::MemoryPhase {
    match serving_phase {
        SessionStreamingPhase::Prefill => crate::qwen3_5_text::MemoryPhase::Prefill,
        SessionStreamingPhase::Decode => crate::qwen3_5_text::MemoryPhase::Decode,
    }
}
