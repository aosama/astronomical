//! The engine's own steps in a live MLX memory-ceiling change; the
//! shared Qwen3.5 change runs every other step.

use runtime_integration::MlxMemoryLimits;

use crate::{InferenceEngineError, safe_minimum_active_memory_ceiling_bytes};
use text_generation::engine_errors::mlx_memory_ceiling_change_before_load_error;
use text_generation::generation_loop::mlx_memory_limit_change::TextMlxMemoryLimitHooks;

use crate::qwen3_5_text::inference_execution::Qwen3_5EngineState;

/// Calculates the smallest safe idle MLX ceiling for a loaded model.
///
/// Retained expert pages are reclaimable. The remaining live model bytes plus
/// one maximum routed expert page are non-evictable for the next request.
#[must_use]
pub const fn safe_minimum_mlx_memory_ceiling_bytes(
    current_idle_active_mlx_memory_bytes: u64,
    evictable_retained_expert_payload_bytes: u64,
    maximum_expert_page_reserve_bytes: u64,
) -> u64 {
    safe_minimum_active_memory_ceiling_bytes(
        current_idle_active_mlx_memory_bytes,
        evictable_retained_expert_payload_bytes,
        maximum_expert_page_reserve_bytes,
    )
}

impl TextMlxMemoryLimitHooks for Qwen3_5EngineState {
    /// Any change of the ceiling is taken in place: this engine serves a
    /// model whether or not all of it fits, keeping more in memory after a
    /// raise and giving weights back before a lowering (issue #2585). The
    /// streaming model gives back retained experts and kept dense layers
    /// before lowering, and moves its expert pager and memory governor with
    /// the installed limit, rolling every part back when a step fails.
    fn change_model_mlx_memory_ceiling(
        &mut self,
        requested_mlx_memory_ceiling_bytes: u64,
        request_is_running: bool,
    ) -> Result<(u64, MlxMemoryLimits), InferenceEngineError> {
        // Idle pooled turn sessions are never borrowed by active requests, so
        // clearing them before lowering the MLX ceiling is always safe — even
        // mid-generation — and immediately reclaims multi-GB KV buffers (#3604).
        if self.core.retained_live_turn_sessions.clear()
            && let Some(model) = self.core.model.as_ref()
        {
            let _ = model
                .runtime()
                .synchronize_gpu_stream_and_clear_mlx_buffer_cache();
            model.set_retained_idle_context_bytes(0);
            model.govern_settle_context_bytes(self.core.total_context_payload_bytes());
        }
        let previous_mlx_memory_ceiling_bytes = self
            .core
            .model
            .as_ref()
            .ok_or_else(mlx_memory_ceiling_change_before_load_error)?
            .mlx_active_memory_ceiling_bytes();
        let ceiling_result = self
            .core
            .model
            .as_mut()
            .ok_or_else(mlx_memory_ceiling_change_before_load_error)?
            .update_mlx_memory_limit(requested_mlx_memory_ceiling_bytes, request_is_running)?;
        if let Some(model) = self.core.model.as_mut() {
            // Run ordered Tier 1/2/3 Apple Neural Engine reclamation or
            // automatic re-admission only after the live ceiling change sticks,
            // then sync `neural_engine_wired_bytes` into `MemoryLedger` (#3002).
            self.neural_engine_prefill
                .govern_live_memory_ceiling_change(
                    model,
                    &self.core.chunking,
                    previous_mlx_memory_ceiling_bytes,
                    requested_mlx_memory_ceiling_bytes,
                    request_is_running,
                );
            model.sync_neural_engine_wired_bytes();
        }
        self.reconcile_parallel_slot_budget_for_loaded_model();
        Ok(ceiling_result)
    }
}
