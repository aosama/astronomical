//! Selects retained or streamed expert pages for mixture-of-experts forwards.

use super::prefill_partial_layer_read::{
    prefill_read_expert_ids, prefill_storage_read_scope, should_remember_prefill_completion_refusal,
};
use crate::qwen3_5_text::expert_streaming::expert_pager::{
    Qwen3_5ExpertPager, Qwen3_5ExpertStreamingRequestShape, Qwen3_5PagedExpertWeights,
};
use crate::qwen3_5_text::expert_streaming::{PageManifestHandouts, RoutedExpertCoverage};
use crate::qwen3_5_text::model::Qwen3_5Model;
use crate::{
    PerformanceAttribution, PerformanceCounter, should_commit_mandatory_complete_layer,
    should_complete_partial_layer_in_phase,
};
use engine_core::expert_paging::{ExpertWeightPage, QuantizedExpertPageManifest};
use model_primitives::serving_phase::SessionStreamingPhase;
use text_generation::execution_error::TextExecutionError;

/// How one forward should execute one mixture-of-experts layer.
pub enum ExpertPageDisposition {
    /// A complete layer held in the `astro_expert_cache` covers every possible route.
    FullHit,
    /// This layer is not seated. Prefill streams the complete layer.
    Miss,
}

impl Qwen3_5Model {
    /// Complete-layer astro expert cache hit when every expert of the decoder index is seated.
    pub(super) fn expert_page_disposition(
        &self,
        layer_index: usize,
        expert_capacity: usize,
    ) -> ExpertPageDisposition {
        let Some(astro_expert_cache) = self.astro_expert_cache.as_ref() else {
            return ExpertPageDisposition::Miss;
        };
        if astro_expert_cache
            .borrow()
            .has_complete_layer(layer_index, expert_capacity)
        {
            ExpertPageDisposition::FullHit
        } else {
            ExpertPageDisposition::Miss
        }
    }

    /// Classifies one decode token's warm-table route coverage and records it.
    ///
    /// Issue #373: the all-or-nothing rule serves a token from retained RAM only
    /// when every routed expert is warm, so a partially covered token still pays
    /// a full storage read. Classifying before dispatch makes that cost
    /// measurable and is the prerequisite for deciding whether mixed serving is
    /// worth its added forward path. Both decode dispatch sites call this so
    /// there is one classification answer.
    pub(super) fn record_decode_route_coverage(
        &self,
        layer_index: usize,
        routed_expert_ids: &[usize],
        performance_attribution: &mut PerformanceAttribution,
    ) -> RoutedExpertCoverage {
        let route_coverage = match self.astro_expert_cache.as_ref() {
            Some(astro_expert_cache) => route_coverage_with_prefetch_accounting(
                astro_expert_cache,
                layer_index,
                routed_expert_ids,
                performance_attribution,
            ),
            None => RoutedExpertCoverage {
                retained_expert_ids: Vec::new(),
                missing_expert_ids: routed_expert_ids.to_vec(),
            },
        };
        self.record_route_coverage_counts(
            layer_index,
            u64::try_from(route_coverage.retained_expert_ids.len()).unwrap_or(u64::MAX),
            u64::try_from(route_coverage.missing_expert_ids.len()).unwrap_or(u64::MAX),
            performance_attribution,
        );
        route_coverage
    }

    /// Records how much of one reply route its table held, however the
    /// route was looked up: on the host, or by a lookup inside the graph.
    pub(super) fn record_route_coverage_counts(
        &self,
        layer_index: usize,
        retained_assignment_count: u64,
        storage_assignment_count: u64,
        performance_attribution: &mut PerformanceAttribution,
    ) {
        // One classification answer feeds both the opt-in attribution
        // counters and the always-on observatory session counters, so the
        // two can never disagree about the same token.
        let session_coverage_class = if storage_assignment_count == 0 {
            performance_attribution
                .record_counter(PerformanceCounter::HotExpertRouteFullyCoveredCount, 1);
            crate::memory::RouteCoverageClass::FullyCovered
        } else if retained_assignment_count == 0 {
            performance_attribution
                .record_counter(PerformanceCounter::HotExpertRouteFullyMissedCount, 1);
            crate::memory::RouteCoverageClass::Missed
        } else {
            performance_attribution
                .record_counter(PerformanceCounter::HotExpertRoutePartiallyCoveredCount, 1);
            crate::memory::RouteCoverageClass::PartiallyCovered
        };
        performance_attribution.record_counter(
            PerformanceCounter::HotExpertRouteRetainedAssignmentCount,
            retained_assignment_count,
        );
        performance_attribution.record_counter(
            PerformanceCounter::HotExpertRouteMissingAssignmentCount,
            storage_assignment_count,
        );
        self.record_session_coverage_for_paged_experts(
            retained_assignment_count,
            storage_assignment_count,
            session_coverage_class,
        );
        self.note_engine_layer_misses(layer_index, storage_assignment_count);
    }

    /// Keeps the layer's reads from storage with the reply being recorded,
    /// so the replay lab can hold its misses against the engine's.
    fn note_engine_layer_misses(&self, layer_index: usize, storage_assignment_count: u64) {
        if let Ok(mut route_observation) = self.route_observation.try_borrow_mut() {
            route_observation.note_layer_misses(layer_index, storage_assignment_count);
        }
    }

    /// Session counters stay always-on, including when attribution diagnostics
    /// are off, so decode coverage is recorded once per classified token.
    fn record_session_coverage_for_paged_experts(
        &self,
        retained_assignment_count: u64,
        storage_assignment_count: u64,
        session_coverage_class: crate::memory::RouteCoverageClass,
    ) {
        if let Some(expert_pager) = self.expert_pager.as_ref() {
            expert_pager.record_session_route_coverage(
                retained_assignment_count,
                storage_assignment_count,
                session_coverage_class,
            );
        }
    }

    /// Returns the complete packed page held in the `astro_expert_cache`.
    pub(super) fn astro_expert_cache_packed_page(
        &self,
        layer_index: usize,
        complete_expert_ids: &[usize],
        expert_capacity: usize,
    ) -> Option<(Qwen3_5PagedExpertWeights, QuantizedExpertPageManifest)> {
        let astro_expert_cache = self.astro_expert_cache.as_ref()?;
        let borrowed_astro_expert_cache = astro_expert_cache.borrow();
        borrowed_astro_expert_cache.full_coverage_page(
            layer_index,
            complete_expert_ids,
            expert_capacity,
        )
    }

    /// Returns the routed experts of a seated complete layer as their own
    /// page, for a forward that decodes the page it multiplies.
    ///
    /// A multi-token chunk (or a decode token on a worker without the fused
    /// kernel) decodes the packed page it multiplies, so handing it the
    /// complete table would decode every expert of the layer (about 4.8 GB
    /// on the 122B bundle) whatever the route size, so the transient peak
    /// would no longer scale with the chunk's routed union. The subset page holds exactly the routed union and its
    /// manifest maps those global ids to slots 0.., so the caller gathers
    /// with `routed_expert_ids` exactly as it does for a streamed union.
    pub(super) fn routed_subset_of_astro_expert_cache_page(
        &self,
        layer_index: usize,
        routed_expert_ids: &[usize],
        expert_capacity: usize,
    ) -> Result<Option<(Qwen3_5PagedExpertWeights, QuantizedExpertPageManifest)>, TextExecutionError>
    {
        let Some((complete_page, complete_manifest)) =
            self.astro_expert_cache_packed_page(layer_index, routed_expert_ids, expert_capacity)
        else {
            return Ok(None);
        };
        let page_slots = routed_expert_ids
            .iter()
            .map(|&expert_id| {
                complete_manifest
                    .page_slot_by_global_expert_id
                    .get(expert_id)
                    .copied()
                    .filter(|slot| *slot != u32::MAX)
                    .map(|slot| slot as usize)
                    .ok_or(TextExecutionError::InvalidInput {
                        description: "a seated complete layer lost a routed expert's slot",
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let subset_page = complete_page
            .select_experts(&self.runtime, &page_slots)
            .map_err(|error| {
                tracing::warn!(
                    layer_index,
                    %error,
                    "the routed subset of a seated layer could not be built"
                );
                TextExecutionError::InvalidInput {
                    description: "the routed subset of a seated layer could not be built",
                }
            })?;
        let mut page_slot_by_global_expert_id = vec![u32::MAX; expert_capacity];
        for (subset_slot, &expert_id) in routed_expert_ids.iter().enumerate() {
            if let Some(slot) = page_slot_by_global_expert_id.get_mut(expert_id) {
                *slot = u32::try_from(subset_slot).unwrap_or(u32::MAX);
            }
        }
        let subset_manifest = QuantizedExpertPageManifest {
            expert_ids: routed_expert_ids.to_vec(),
            page_slot_by_global_expert_id,
            source_manifests: Vec::new(),
            payload_byte_count: subset_page.resident_payload_byte_count(),
        };
        Ok(Some((subset_page, subset_manifest)))
    }

    #[allow(clippy::too_many_arguments)]
    /// Streams every expert in the layer. Seats that page only when the phase
    /// plan named this decoder index for mandatory complete-layer promotion.
    ///
    /// Leftover-RAM adopt during the first multi-token chunk seats more
    /// complete layers than activation headroom plus the stream slot can share
    /// with the MLX ceiling. The next complete-layer read then fails, so
    /// promotion stays limited to the phase plan's mandatory layers.
    pub(super) fn stream_complete_expert_layer(
        &self,
        expert_pager: &Qwen3_5ExpertPager,
        layer_index: usize,
        route_token_count: i32,
        expert_capacity: usize,
        routed_expert_count: usize,
        production_default_paging: bool,
        serving_phase: SessionStreamingPhase,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(Qwen3_5PagedExpertWeights, QuantizedExpertPageManifest), TextExecutionError> {
        let complete_expert_ids: Vec<usize> = (0..expert_capacity).collect();
        let (streamed_weights, streamed_manifest) = self.stream_expert_page_from_storage_in_phase(
            expert_pager,
            layer_index,
            &complete_expert_ids,
            Qwen3_5ExpertStreamingRequestShape {
                route_token_count,
                routed_expert_count,
            },
            serving_phase,
            performance_attribution,
        )?;
        self.note_operation_local_streamed_page_bytes(streamed_manifest.payload_byte_count);
        if let Some(astro_expert_cache) = self.astro_expert_cache.as_ref() {
            astro_expert_cache.borrow_mut().record_disk_load(
                complete_expert_ids.len(),
                streamed_manifest.source_manifests.len(),
            );
            let residency_target = self.expert_layer_state(layer_index);
            if should_commit_mandatory_complete_layer(
                route_token_count,
                production_default_paging,
                residency_target,
            ) {
                // Adopt the lazy page; the layer interval eval materializes it.
                // A separate weight eval here double-synced every seated layer
                // on the first prefill chunk without changing gather inputs.
                let seated = astro_expert_cache.borrow_mut().try_adopt_complete_layer(
                    &self.runtime,
                    layer_index,
                    &complete_expert_ids,
                    &streamed_weights,
                )?;
                if seated {
                    performance_attribution.record_counter(
                        PerformanceCounter::ExpertResidencyReadThroughSeatedCompletePayloadBytes,
                        streamed_manifest.payload_byte_count,
                    );
                }
                tracing::debug!(
                    layer_index,
                    seated,
                    ?residency_target,
                    streamed_payload_bytes = streamed_manifest.payload_byte_count,
                    "complete-layer stream offered to retained ownership",
                );
            } else {
                tracing::debug!(
                    layer_index,
                    ?residency_target,
                    streamed_payload_bytes = streamed_manifest.payload_byte_count,
                    "kept complete-layer stream operation-local",
                );
            }
        }
        Ok((streamed_weights, streamed_manifest))
    }

    /// Streams the unique routed experts for one forward without displacing a
    /// seated complete layer. A decode token's page is then offered for
    /// hot-expert retention so a later token can hit the warm table instead
    /// of re-reading storage (issue #372); the offer honors the active
    /// residency plan, so a layer the plan streams operation-local or is
    /// releasing stays unwarmed.
    ///
    /// A cold multi-token union seeds a retained table only when the plan funds
    /// a complete layer; existing partial tables use their missing-expert
    /// growth path. Prefill pages stay off the decode warm-insert queue, which
    /// previously pinned every chunk's union, including failed attempts, until
    /// generation started.
    pub(super) fn stream_operation_local_routed_experts(
        &self,
        expert_pager: &Qwen3_5ExpertPager,
        layer_index: usize,
        route_token_count: i32,
        routed_expert_ids: &[usize],
        production_default_paging: bool,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(Qwen3_5PagedExpertWeights, QuantizedExpertPageManifest), TextExecutionError> {
        let expert_capacity = expert_pager.layer_plan(layer_index)?.expert_capacity;
        // Multi-token chunks consult the warm table before touching storage so
        // only missing experts stream and later chunks hit the table. When the
        // plan funds the complete layer, the first read extends to all
        // non-resident experts; a refused completion falls back to routed misses.
        if route_token_count > 1
            && let Some(warm_table_page) = self.serve_multi_token_route_from_warm_table(
                expert_pager,
                layer_index,
                route_token_count,
                expert_capacity,
                production_default_paging,
                routed_expert_ids,
                performance_attribution,
            )?
        {
            return Ok(warm_table_page);
        }
        let (streamed_weights, streamed_manifest) = self.stream_expert_page_from_storage(
            expert_pager,
            layer_index,
            routed_expert_ids,
            Qwen3_5ExpertStreamingRequestShape {
                route_token_count,
                routed_expert_count: routed_expert_ids.len(),
            },
            performance_attribution,
        )?;
        self.note_operation_local_streamed_page_bytes(streamed_manifest.payload_byte_count);
        if let Some(astro_expert_cache) = self.astro_expert_cache.as_ref() {
            astro_expert_cache.borrow_mut().record_disk_load(
                routed_expert_ids.len(),
                streamed_manifest.source_manifests.len(),
            );
            let warm_slot_count = self.hot_expert_warm_slot_count_for_layer(layer_index);
            let (resident_expert_count, layer_has_complete_table) = {
                let borrowed_astro_expert_cache = astro_expert_cache.borrow();
                (
                    borrowed_astro_expert_cache.occupied_slot_count(layer_index),
                    borrowed_astro_expert_cache.has_complete_layer(layer_index, expert_capacity),
                )
            };
            self.offer_multi_token_union_to_retained_ownership(
                astro_expert_cache,
                layer_index,
                expert_capacity,
                route_token_count,
                production_default_paging,
                routed_expert_ids,
                resident_expert_count,
                layer_has_complete_table,
                &streamed_weights,
                &streamed_manifest,
                performance_attribution,
            )?;
            self.queue_decode_warm_inserts(
                astro_expert_cache,
                layer_index,
                expert_capacity,
                route_token_count,
                production_default_paging,
                routed_expert_ids,
                &streamed_weights,
                warm_slot_count,
                layer_has_complete_table,
                performance_attribution,
            )?;
        }
        Ok((streamed_weights, streamed_manifest))
    }

    /// Serves a multi-token routed union from the warm table, streaming only
    /// what the table lacks. Returns `None` when the layer has no table, so
    /// the caller can seed one from storage. A ceiling that refuses to finish
    /// the layer still returns a page assembled from the retained rows and the
    /// misses just streamed.
    #[allow(clippy::too_many_arguments)]
    fn serve_multi_token_route_from_warm_table(
        &self,
        expert_pager: &Qwen3_5ExpertPager,
        layer_index: usize,
        route_token_count: i32,
        expert_capacity: usize,
        production_default_paging: bool,
        routed_expert_ids: &[usize],
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Option<(Qwen3_5PagedExpertWeights, QuantizedExpertPageManifest)>, TextExecutionError>
    {
        let Some(astro_expert_cache) = self.astro_expert_cache.as_ref() else {
            return Ok(None);
        };
        let Some(missing_route_expert_ids) = astro_expert_cache
            .borrow()
            .missing_route_expert_ids(layer_index, routed_expert_ids)
        else {
            return Ok(None);
        };
        if missing_route_expert_ids.is_empty() {
            return self.covered_prefill_page(
                layer_index,
                routed_expert_ids,
                expert_capacity,
                performance_attribution,
            );
        }
        let read_scope = self.prefill_partial_read_scope(
            layer_index,
            route_token_count,
            expert_capacity,
            production_default_paging,
        );
        let non_resident_expert_ids = astro_expert_cache
            .borrow()
            .non_resident_expert_ids(layer_index, expert_capacity);
        let read_expert_ids = prefill_read_expert_ids(
            read_scope,
            &missing_route_expert_ids,
            non_resident_expert_ids.as_deref(),
        );
        let (streamed_weights, streamed_manifest) = self.stream_partial_prefill_page(
            expert_pager,
            layer_index,
            route_token_count,
            expert_capacity,
            routed_expert_ids,
            &read_expert_ids,
            performance_attribution,
        )?;
        let layer_is_complete_after_insert = astro_expert_cache
            .borrow()
            .has_complete_layer(layer_index, expert_capacity);
        if should_remember_prefill_completion_refusal(read_scope, layer_is_complete_after_insert) {
            self.prefill_layer_completion_refused
                .borrow_mut()
                .remember(layer_index);
        }
        if let Some(covered_page) = self.covered_prefill_page(
            layer_index,
            routed_expert_ids,
            expert_capacity,
            performance_attribution,
        )? {
            return Ok(Some(covered_page));
        }
        // The insert did not cover the route. The misses are already in
        // `streamed_weights`; assembling them with the retained rows avoids
        // the full-union file read that repeated experts already in RAM.
        tracing::debug!(
            layer_index,
            missing_route_expert_count = missing_route_expert_ids.len(),
            "warm-table growth left a prefill route partial"
        );
        let Some(missing_after_refusal) = astro_expert_cache
            .borrow()
            .missing_route_expert_ids(layer_index, routed_expert_ids)
        else {
            return Err(TextExecutionError::InvalidInput {
                description: "a partial prefill layer lost its warm table during the read",
            });
        };
        let assembled_page = self.assemble_refused_prefill_page(
            layer_index,
            expert_capacity,
            routed_expert_ids,
            &missing_after_refusal,
            &streamed_weights,
            &streamed_manifest,
            performance_attribution,
        )?;
        Ok(Some(assembled_page))
    }

    /// Whether this chunk may still try to finish the layer in one read. A
    /// drafted reply forward reaches here too; the engine's real phase, not
    /// the route's token count, tells the policy which it is (issue #1715).
    fn prefill_partial_read_scope(
        &self,
        layer_index: usize,
        route_token_count: i32,
        expert_capacity: usize,
        production_default_paging: bool,
    ) -> super::prefill_partial_layer_read::PrefillStorageReadScope {
        let mut resident_expert_count = 0;
        if let Some(astro_expert_cache) = self.astro_expert_cache.as_ref() {
            resident_expert_count = astro_expert_cache.borrow().occupied_slot_count(layer_index);
        }
        let completion_is_funded = should_complete_partial_layer_in_phase(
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

    /// Streams the chosen ids, offers them to the warm table, and reports a
    /// completion that actually seated.
    #[allow(clippy::too_many_arguments)]
    fn stream_partial_prefill_page(
        &self,
        expert_pager: &Qwen3_5ExpertPager,
        layer_index: usize,
        route_token_count: i32,
        expert_capacity: usize,
        routed_expert_ids: &[usize],
        read_expert_ids: &[usize],
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(Qwen3_5PagedExpertWeights, QuantizedExpertPageManifest), TextExecutionError> {
        let (streamed_weights, streamed_manifest) = self.stream_expert_page_from_storage(
            expert_pager,
            layer_index,
            read_expert_ids,
            Qwen3_5ExpertStreamingRequestShape {
                route_token_count,
                routed_expert_count: read_expert_ids.len(),
            },
            performance_attribution,
        )?;
        self.note_operation_local_streamed_page_bytes(streamed_manifest.payload_byte_count);
        let Some(astro_expert_cache) = self.astro_expert_cache.as_ref() else {
            return Ok((streamed_weights, streamed_manifest));
        };
        astro_expert_cache.borrow_mut().record_disk_load(
            read_expert_ids.len(),
            streamed_manifest.source_manifests.len(),
        );
        // Growth is bounded by the astro expert cache ceiling and the structural slot
        // count; the expert capacity is the largest honest slot bound, and
        // passing it deliberately rides the warm-insert counter for
        // completion reads — the growth cap and the insert-evidence counter
        // share this parameter, and refusing growth entirely to keep the
        // metric pure would defeat the completion this path exists for.
        // The routed experts are protected so completing the table can never
        // evict a resident expert this forward is about to serve.
        let inserted_expert_count = astro_expert_cache.borrow_mut().insert_streamed_experts(
            &self.runtime,
            layer_index,
            read_expert_ids,
            &streamed_weights,
            routed_expert_ids,
            expert_capacity,
        )?;
        if inserted_expert_count > 0
            && astro_expert_cache
                .borrow()
                .has_complete_layer(layer_index, expert_capacity)
        {
            performance_attribution.record_counter(
                PerformanceCounter::ExpertResidencyReadThroughSeatedCompletePayloadBytes,
                streamed_manifest.payload_byte_count,
            );
        }
        Ok((streamed_weights, streamed_manifest))
    }

    /// The routed subset when the warm table already holds every routed expert.
    ///
    /// The subset page — not the whole table — is what a multi-token chunk
    /// multiplies. Handing it the full table would decode every resident
    /// expert whatever the route size.
    fn covered_prefill_page(
        &self,
        layer_index: usize,
        routed_expert_ids: &[usize],
        expert_capacity: usize,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Option<(Qwen3_5PagedExpertWeights, QuantizedExpertPageManifest)>, TextExecutionError>
    {
        let Some(astro_expert_cache) = self.astro_expert_cache.as_ref() else {
            return Ok(None);
        };
        astro_expert_cache
            .borrow_mut()
            .record_routed_reads(layer_index, routed_expert_ids);
        let Some(subset_page) = self.routed_subset_of_astro_expert_cache_page(
            layer_index,
            routed_expert_ids,
            expert_capacity,
        )?
        else {
            return Ok(None);
        };
        // Partial-table hits already reported this attribution counter. The
        // subset page holds exactly the routed union, so its payload is the
        // baseline of a read with no `astro_expert_cache`; recording it through the shared recorder keeps
        // the attribution counter and the session counter equal, where the
        // session side previously missed these covered routes entirely
        // (issue #1715).
        self.note_operation_local_streamed_page_bytes(subset_page.1.payload_byte_count);
        self.record_avoided_resident_page(
            subset_page.1.payload_byte_count,
            performance_attribution,
        );
        Ok(Some(subset_page))
    }

    /// Returns the warm-table page when it covers every routed expert of this
    /// decode token (astro expert cache hit), counting the served reads for the
    /// least-frequently-used eviction order. Complete layers are excluded:
    /// they were already served by the upstream full-hit disposition.
    pub(super) fn hot_expert_partial_page(
        &self,
        layer_index: usize,
        expert_capacity: usize,
        routed_expert_ids: &[usize],
        performance_attribution: &mut PerformanceAttribution,
    ) -> Option<(Qwen3_5PagedExpertWeights, QuantizedExpertPageManifest)> {
        let astro_expert_cache = self.astro_expert_cache.as_ref()?;
        {
            let borrowed_astro_expert_cache = astro_expert_cache.borrow();
            if borrowed_astro_expert_cache.has_complete_layer(layer_index, expert_capacity) {
                return None;
            }
            let full_coverage_page = borrowed_astro_expert_cache.full_coverage_page(
                layer_index,
                routed_expert_ids,
                expert_capacity,
            )?;
            drop(borrowed_astro_expert_cache);
            astro_expert_cache
                .borrow_mut()
                .record_routed_reads(layer_index, routed_expert_ids);
            performance_attribution
                .record_counter(PerformanceCounter::HotExpertPartialRouteHitCount, 1);
            Some(full_coverage_page)
        }
    }
}

/// Classifies one layer's route coverage against the retained warm tables
/// and records the previous token's prefetch hit/miss accounting.
///
/// Split from the dispatch decision so the coverage classification reads as
/// one named step; both counters are recorded only when non-zero so clean
/// attribution logs stay quiet.
fn route_coverage_with_prefetch_accounting(
    astro_expert_cache: &std::cell::RefCell<
        crate::qwen3_5_text::expert_streaming::AstroExpertCache,
    >,
    layer_index: usize,
    routed_expert_ids: &[usize],
    performance_attribution: &mut PerformanceAttribution,
) -> RoutedExpertCoverage {
    let route_coverage = astro_expert_cache
        .borrow()
        .routed_expert_coverage(layer_index, routed_expert_ids);
    let (prefetch_hit_count, prefetch_miss_count) = astro_expert_cache
        .borrow_mut()
        .consume_prefetch_coverage(layer_index, &route_coverage);
    if prefetch_hit_count > 0 {
        performance_attribution.record_counter(
            PerformanceCounter::PreviousTokenPrefetchHitCount,
            prefetch_hit_count,
        );
    }
    if prefetch_miss_count > 0 {
        performance_attribution.record_counter(
            PerformanceCounter::PreviousTokenPrefetchMissCount,
            prefetch_miss_count,
        );
    }
    route_coverage
}

/// The memory policy's name for the engine's serving phase.
const fn memory_phase_of_serving_phase(serving_phase: SessionStreamingPhase) -> crate::MemoryPhase {
    match serving_phase {
        SessionStreamingPhase::Prefill => crate::MemoryPhase::Prefill,
        SessionStreamingPhase::Decode => crate::MemoryPhase::Decode,
    }
}
