use ipc_protocol::ExpertMemoryMode;

use crate::qwen3_5_text::inference_engine::contract::ExpertResidencyTelemetry;
use crate::qwen3_5_text::memory::telemetry::MlxActiveMemoryBreakdown;
use crate::qwen3_5_text::model::streaming_model::Qwen3_5TextModel;

impl Qwen3_5TextModel {
    /// Builds the residency claim from the reconciled breakdown of the same MLX
    /// measurement. The retained astro expert cache counts adopted lazy pages —
    /// layers seated for ownership before their arrays are materialized by the
    /// layer-interval eval — so its bookkeeping payload exceeds the physically
    /// resident bytes during the seat-to-first-eval window. The only truthful
    /// resident-payload figure is therefore the measured attribution from the
    /// snapshot this breakdown reconciles (issue #337).
    #[must_use]
    pub fn expert_residency_telemetry_for_breakdown(
        &self,
        mlx_memory_breakdown: &MlxActiveMemoryBreakdown,
    ) -> ExpertResidencyTelemetry {
        self.reconciled_expert_residency_telemetry(mlx_memory_breakdown)
    }

    fn reconciled_expert_residency_telemetry(
        &self,
        mlx_memory_breakdown: &MlxActiveMemoryBreakdown,
    ) -> ExpertResidencyTelemetry {
        let expert_statistics = self.astro_expert_cache_statistics();
        let (total_layer_count, complete_expert_payload_byte_count, expert_capacity) =
            match self.expert_pager.as_ref() {
                Some(expert_pager) => {
                    let total_layer_count = expert_pager.layer_count();
                    let (complete_expert_payload_byte_count, expert_capacity) =
                        crate::qwen3_5_text::model::expert_streaming_stats::expert_library_facts(
                            expert_pager,
                        );
                    (
                        total_layer_count,
                        complete_expert_payload_byte_count,
                        expert_capacity,
                    )
                }
                None => (0, 0, 0),
            };
        let layer_seating = match self.astro_expert_cache.as_ref() {
            Some(astro_expert_cache) => {
                let retained_expert_counts = astro_expert_cache.borrow().retained_expert_counts();
                ipc_protocol::ExpertLayerSeatingCounts::from_retained_counts(
                    &retained_expert_counts,
                )
            }
            None => ipc_protocol::ExpertLayerSeatingCounts::default(),
        };
        ExpertResidencyTelemetry {
            total_layer_count: u32::try_from(total_layer_count).unwrap_or(u32::MAX),
            resident_expert_count: u32::try_from(expert_statistics.entry_count).unwrap_or(u32::MAX),
            resident_expert_payload_bytes: mlx_memory_breakdown.expert_payload_bytes,
            complete_expert_payload_byte_count,
            expert_capacity,
            layer_seating,
            dense_layers: None,
        }
    }

    /// Returns whether complete sparse experts are installed or demand-paged.
    #[must_use]
    pub fn expert_memory_mode(&self) -> ExpertMemoryMode {
        let retained_paged_expert_payload_bytes =
            self.astro_expert_cache
                .as_ref()
                .map_or(0, |astro_expert_cache| {
                    astro_expert_cache
                        .borrow()
                        .statistics()
                        .resident_payload_byte_count
                });
        crate::qwen3_5_text::classify_expert_memory_mode(
            false,
            self.expert_pager.is_some(),
            retained_paged_expert_payload_bytes,
        )
    }

    /// Observed residency label for the active request: the load-time
    /// ownership claim refined by the SSD expert bytes actually streamed
    /// during the request. A Paged/Hybrid claim that has read zero bytes is
    /// reported as Resident because the request experienced fully resident
    /// experts, while a Resident claim that streamed reads downgrades to
    /// Hybrid (issue #1533).
    #[must_use]
    pub fn observed_expert_memory_mode(&self) -> ExpertMemoryMode {
        crate::qwen3_5_text::observed_expert_memory_mode(
            self.expert_memory_mode(),
            self.request_expert_storage_read_tally
                .expert_storage_read_byte_count(),
        )
    }

    /// True when no expert pager is attached or every planned expert layer is
    /// currently held complete in `astro_expert_cache`.
    pub(in crate::qwen3_5_text::model) fn all_expert_layers_are_resident(&self) -> bool {
        let Some(expert_pager) = self.expert_pager.as_ref() else {
            return true;
        };
        expert_pager
            .layer_plans()
            .iter()
            .enumerate()
            .all(|(layer_index, plan)| {
                matches!(
                    self.expert_page_disposition(layer_index, plan.expert_capacity),
                    crate::qwen3_5_text::model::expert_reuse::ExpertPageDisposition::FullHit
                )
            })
    }

    /// True when every streamable weight of this model (both dense streamed
    /// layers and sparse expert layers) is currently held resident in memory,
    /// so no layer reads from SSD during prompt prefill.
    #[must_use]
    pub fn all_streamable_weights_are_resident(&self) -> bool {
        self.all_expert_layers_are_resident()
    }

    /// Synchronizes `NgramTable`'s `macos_file_cache` bypass policy with the
    /// active subfamily execution policy and live `astro_expert_cache`
    /// residency: `Qwen4Exp` (`Flash-Next`) always enables `F_NOCACHE` so
    /// scattered reads across its ~30 GB N-gram table never evict unified
    /// memory pages, whereas `Qwen4Moe` (`35B-A3B`) reuses `macos_file_cache`
    /// pages when all 40 expert layers fit in RAM and switches to `F_NOCACHE`
    /// only when expert layers stream from SSD.
    pub(in crate::qwen3_5_text::model) fn sync_ngram_macos_file_cache_policy(&self) -> bool {
        let every_expert_layer_resident = self.all_expert_layers_are_resident();
        if let Some(ngram_table) =
            crate::qwen4_exp::accelerators::FlashNextModelAcceleratorsExt::ngram_table(&self.base)
        {
            let policy = crate::policy::resolve_qwen4_hybrid_execution_policy(
                &self.config,
                crate::policy::detected_host_prompt_chunk_gpu(),
            );
            let should_bypass =
                policy.ngram_always_bypass_macos_file_cache || !every_expert_layer_resident;
            ngram_table.set_bypass_macos_file_cache(should_bypass);
        }
        every_expert_layer_resident
    }
}
