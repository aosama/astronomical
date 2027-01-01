//! Decode-time capture of true expert routes into the observation history.
//!
//! The capture hook runs inside the sparse mixture-of-experts forward: for a
//! one-token decode it retains the router's selected-indices array lazily and
//! pays no synchronization at all. Those arrays are added as extra roots of the
//! same decode evaluation that materializes logits, so finalization only copies
//! host identifiers. A second graphics-processor wait per token is the cost
//! issue #542 removes.
//!
//! Capture is gated on attribution being enabled: a disabled report performs
//! no retain, no allocation, and no clock read. The chain of previous-token
//! routes lives on the request-owned attribution, so every request starts its
//! prediction history without cross-request state.

use mlx_bridge::MlxArray;

use crate::qwen3_5_core::route_observation::ObservedExpertRoute;
use crate::qwen3_5_text::expert_streaming::route_observation::{
    RouteObservationRecord, RouteObservationRing, sorted_unique_layer_routed_expert_ids,
};
use crate::qwen3_5_text::model::Qwen3_5Model;
use crate::qwen3_5_text::model::routed_reply_recording::ReplyStartSnapshot;
use crate::qwen3_5_text::{PerformanceAttribution, PerformanceCounter, PerformanceOperation};
use text_generation::execution_error::TextExecutionError;

/// Model-owned decode route capture: the lazy pending arrays for the token
/// being forwarded plus the bounded observation history every request feeds.
/// Layer zero starts a new token, so stale pending arrays from a forward whose
/// record was never finalized are discarded there rather than mixed into the
/// next token's label.
#[derive(Debug)]
pub struct RouteObservationCollector {
    pending_layer_route_arrays: Vec<Option<MlxArray>>,
    observation_ring: RouteObservationRing,
    /// Where the reply being recorded began (`routed_reply_recording`).
    reply_start_snapshot: Option<ReplyStartSnapshot>,
    /// Each capacity applied while the reply is recorded, so the replay lab
    /// can serve the reply under the capacity it really had.
    capacity_moments: Vec<memory_policy::astro_expert_cache_model::CapacityMoment>,
    /// The experts each layer read from storage for the token being served,
    /// while a reply is recorded.
    pending_layer_miss_counts: Vec<u32>,
    /// For each served reply token, each layer's reads from storage: the
    /// engine's own misses, so the replay lab can say where it disagrees.
    engine_miss_counts_by_token: std::collections::VecDeque<Vec<u32>>,
}

/// Tokens whose misses one recording keeps, the newest when a reply is
/// longer: the observation ring keeps no more routes than this.
const MAXIMUM_RECORDED_MISS_TOKENS: usize = RouteObservationRing::DEFAULT_OBSERVATION_CAPACITY;

/// A bound on what one recorded reply keeps, about 3 MB; a reply that makes
/// more moments keeps its first ones and records no more.
const MAXIMUM_CAPACITY_MOMENTS: usize = 1 << 16;

impl Default for RouteObservationCollector {
    fn default() -> Self {
        Self::new()
    }
}

impl RouteObservationCollector {
    pub fn new() -> Self {
        Self {
            pending_layer_route_arrays: Vec::new(),
            observation_ring: RouteObservationRing::new(
                RouteObservationRing::DEFAULT_OBSERVATION_CAPACITY,
            ),
            reply_start_snapshot: None,
            capacity_moments: Vec::new(),
            pending_layer_miss_counts: Vec::new(),
            engine_miss_counts_by_token: std::collections::VecDeque::new(),
        }
    }

    pub fn set_reply_start_snapshot(&mut self, reply_start_snapshot: ReplyStartSnapshot) {
        self.capacity_moments.clear();
        self.pending_layer_miss_counts.clear();
        self.engine_miss_counts_by_token.clear();
        self.reply_start_snapshot = Some(reply_start_snapshot);
    }

    /// Keeps `capacity_moment` at the reply token about to be served, when
    /// a reply is being recorded.
    pub fn note_capacity_moment(
        &mut self,
        mut capacity_moment: memory_policy::astro_expert_cache_model::CapacityMoment,
    ) {
        let Some(reply_start_snapshot) = self.reply_start_snapshot.as_ref() else {
            return;
        };
        if self.capacity_moments.len() >= MAXIMUM_CAPACITY_MOMENTS {
            return;
        }
        let recorded_token_count = self
            .observation_ring
            .stored_observation_count()
            .saturating_sub(reply_start_snapshot.stored_observation_count_at_reply_start());
        capacity_moment.reply_token_index = u32::try_from(recorded_token_count).unwrap_or(u32::MAX);
        self.capacity_moments.push(capacity_moment);
    }

    pub fn take_capacity_moments(
        &mut self,
    ) -> Vec<memory_policy::astro_expert_cache_model::CapacityMoment> {
        std::mem::take(&mut self.capacity_moments)
    }

    /// Adds `miss_count` reads from storage to `layer_index` for the token
    /// being served, when a reply is being recorded.
    pub fn note_layer_misses(&mut self, layer_index: usize, miss_count: u64) {
        if self.reply_start_snapshot.is_none() {
            return;
        }
        if self.pending_layer_miss_counts.len() <= layer_index {
            self.pending_layer_miss_counts.resize(layer_index + 1, 0);
        }
        let layer_miss_count = &mut self.pending_layer_miss_counts[layer_index];
        *layer_miss_count =
            layer_miss_count.saturating_add(u32::try_from(miss_count).unwrap_or(u32::MAX));
    }

    /// Closes the token being served: its layers' misses join the
    /// recording, the oldest token leaving when the recording is full.
    pub fn finish_token_misses(&mut self) {
        if self.reply_start_snapshot.is_none() {
            self.pending_layer_miss_counts.clear();
            return;
        }
        if self.engine_miss_counts_by_token.len() >= MAXIMUM_RECORDED_MISS_TOKENS {
            self.engine_miss_counts_by_token.pop_front();
        }
        self.engine_miss_counts_by_token
            .push_back(std::mem::take(&mut self.pending_layer_miss_counts));
    }

    /// The newest `token_count` tokens' misses, oldest first.
    pub fn take_engine_miss_counts(&mut self, token_count: usize) -> Vec<Vec<u32>> {
        let skipped_count = self
            .engine_miss_counts_by_token
            .len()
            .saturating_sub(token_count);
        let engine_miss_counts_by_token = std::mem::take(&mut self.engine_miss_counts_by_token);
        engine_miss_counts_by_token
            .into_iter()
            .skip(skipped_count)
            .collect()
    }

    pub fn take_reply_start_snapshot(&mut self) -> Option<ReplyStartSnapshot> {
        self.reply_start_snapshot.take()
    }

    pub fn stored_observation_count(&self) -> u64 {
        self.observation_ring.stored_observation_count()
    }

    /// The routes of the newest `token_count` observations, oldest first,
    /// each widened to `layer_count` layers; a layer the observation missed
    /// reads as no experts. Fewer come back when the ring holds fewer.
    pub fn newest_token_routes(
        &self,
        token_count: usize,
        layer_count: usize,
    ) -> Vec<Vec<Vec<u16>>> {
        let skipped_count = self
            .observation_ring
            .observation_count()
            .saturating_sub(token_count);
        let mut token_routes = Vec::with_capacity(token_count);
        for observation in self.observation_ring.observations().skip(skipped_count) {
            let mut layer_routes = vec![Vec::new(); layer_count];
            for (layer_index, layer_route) in observation.token_route.iter().enumerate() {
                if let (Some(layer_route), Some(recorded_route)) =
                    (layer_route, layer_routes.get_mut(layer_index))
                {
                    recorded_route.clone_from(layer_route);
                }
            }
            token_routes.push(layer_routes);
        }
        token_routes
    }

    pub fn retain_layer_route(&mut self, layer_index: usize, selected_indices: &MlxArray) {
        if layer_index == 0 {
            self.pending_layer_route_arrays.clear();
        }
        if self.pending_layer_route_arrays.len() <= layer_index {
            self.pending_layer_route_arrays
                .resize_with(layer_index + 1, || None);
        }
        // Retaining bumps the array reference without evaluating anything.
        // A failed retain leaves the layer unobserved instead of failing the
        // forward; capture must never affect the generation request.
        match selected_indices.retain() {
            Ok(retained_indices) => {
                self.pending_layer_route_arrays[layer_index] = Some(retained_indices)
            }
            Err(retain_error) => {
                tracing::warn!(
                    layer_index,
                    error = %retain_error,
                    "route observation could not retain the selected indices; layer stays unobserved"
                );
            }
        }
    }

    /// Borrows pending route arrays so they can join the decode evaluation
    /// roots without taking them from the collector.
    pub fn pending_route_array_refs(&self) -> impl Iterator<Item = &MlxArray> {
        self.pending_layer_route_arrays
            .iter()
            .filter_map(Option::as_ref)
    }

    /// Takes every pending route array, leaving the collector empty for the
    /// next token.
    fn take_pending_layer_route_arrays(&mut self) -> Vec<Option<MlxArray>> {
        std::mem::take(&mut self.pending_layer_route_arrays)
    }

    pub fn discard_pending_layer_route_arrays(&mut self) {
        self.pending_layer_route_arrays.clear();
    }

    fn observation_ring(&mut self) -> &mut RouteObservationRing {
        &mut self.observation_ring
    }
}

impl Qwen3_5Model {
    /// Finalizes one route-observation record for a completed decode forward.
    ///
    /// Call this exactly once per decode token, after the token's logits were
    /// evaluated. Route arrays were extra roots of that same wait, so this
    /// copies host identifiers and must not call `evaluate_arrays` again.
    ///
    /// Fail-open by contract: every failure logs a bounded warning and drops
    /// the pending capture rather than affecting the generation request.
    pub fn finalize_route_observation_record(
        &self,
        input_token_id: u32,
        performance_attribution: &mut PerformanceAttribution,
    ) {
        let pending_layer_route_arrays = self
            .route_observation
            .borrow_mut()
            .take_pending_layer_route_arrays();
        if pending_layer_route_arrays.is_empty() {
            return;
        }
        let finalized_route = performance_attribution.measure_operation(
            PerformanceOperation::RouteObservationFinalization,
            |_performance_attribution| {
                self.evaluate_pending_route_arrays(&pending_layer_route_arrays)
            },
        );
        let Ok(finalized_route) = finalized_route else {
            tracing::warn!(
                input_token_id,
                "route observation finalization failed; dropping this token's capture"
            );
            return;
        };
        let Some(finalized_route) = finalized_route else {
            return;
        };
        let captured_layer_count = finalized_route
            .iter()
            .filter(|layer| layer.is_some())
            .count();
        let previous_token_route =
            performance_attribution.advance_route_observation_chain(finalized_route.clone());
        let observation = RouteObservationRecord {
            input_token_id,
            previous_token_route,
            token_route: finalized_route,
        };
        let evicted_oldest = {
            let mut collector = self.route_observation.borrow_mut();
            collector.finish_token_misses();
            collector
                .observation_ring()
                .record_observation(observation.clone())
        };
        performance_attribution
            .record_counter(PerformanceCounter::RouteObservationStoredRecordCount, 1);
        if evicted_oldest {
            performance_attribution
                .record_counter(PerformanceCounter::RouteObservationEvictedRecordCount, 1);
        }
        performance_attribution.record_counter(
            PerformanceCounter::RouteObservationCapturedLayerCount,
            u64::try_from(captured_layer_count).unwrap_or(u64::MAX),
        );
    }

    /// Copies already-evaluated route arrays. A failed host copy leaves that
    /// layer unobserved instead of scheduling another graphics-processor wait.
    fn evaluate_pending_route_arrays(
        &self,
        pending_layer_route_arrays: &[Option<MlxArray>],
    ) -> Result<Option<ObservedExpertRoute>, TextExecutionError> {
        if pending_layer_route_arrays
            .iter()
            .all(|pending_route_array| pending_route_array.is_none())
        {
            return Ok(None);
        }
        let mut observed_route: ObservedExpertRoute =
            Vec::with_capacity(pending_layer_route_arrays.len());
        for pending_route_array in pending_layer_route_arrays {
            let layer_route = pending_route_array.as_ref().and_then(|route_array| {
                // `to_vec_u32` evaluates before copying. On the healthy decode
                // path the arrays already joined the shared logits wait, so the
                // evaluation is a free no-op and the #542 single-wait design
                // holds. A retained array from a forward that never reached an
                // evaluation would otherwise leave MLX holding a null buffer,
                // and copying it crashed the whole process (#612) instead of
                // failing open like every other capture error.
                route_array.to_vec_u32().ok().and_then(|raw_expert_ids| {
                    sorted_unique_layer_routed_expert_ids(&raw_expert_ids)
                })
            });
            observed_route.push(layer_route);
        }
        Ok(Some(observed_route))
    }
}

#[cfg(test)]
#[path = "route_observation_tests.rs"]
mod tests;
