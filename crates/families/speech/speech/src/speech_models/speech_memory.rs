//! The MLX memory a speech engine reports: an idle observation on request,
//! and one taken after each request has ended and returned its memory.
//!
//! A speech request is forward passes whose arrays are dropped when it ends
//! (a Phonon voice's memoized state is the only thing kept, and it is a few
//! megabytes), so it shares the decision engines' memory shape and report.

use memory_policy::live_memory_limit::LiveMemoryLimitRefusal;
use memory_policy::telemetry::{MlxMemoryLimitAdjustment, MlxMemoryTelemetry};
use model_primitives::forward_pass_memory::forward_pass_memory_telemetry;
use model_primitives::live_memory_ceiling::move_engine_ceiling;
use runtime_integration::MlxRuntime;

pub struct SpeechMemoryAccount {
    effective_mlx_memory_ceiling_bytes: u64,
    /// The size of the weight file, which stands in for the resident
    /// weights as it does for the decision engines.
    resident_weight_bytes: u64,
    post_cleanup_memory_telemetry: Option<MlxMemoryTelemetry>,
}

impl SpeechMemoryAccount {
    pub fn new(effective_mlx_memory_ceiling_bytes: u64, resident_weight_bytes: u64) -> Self {
        Self {
            effective_mlx_memory_ceiling_bytes,
            resident_weight_bytes,
            post_cleanup_memory_telemetry: None,
        }
    }

    /// Keeps the account's headroom split in step with a live ceiling change.
    pub fn set_effective_mlx_memory_ceiling_bytes(
        &mut self,
        effective_mlx_memory_ceiling_bytes: u64,
    ) {
        self.effective_mlx_memory_ceiling_bytes = effective_mlx_memory_ceiling_bytes;
    }

    pub fn observe(&self, runtime: &MlxRuntime) -> Option<MlxMemoryTelemetry> {
        let memory_snapshot = runtime.memory_snapshot().ok()?;
        Some(forward_pass_memory_telemetry(
            &memory_snapshot,
            self.effective_mlx_memory_ceiling_bytes,
            self.resident_weight_bytes,
        ))
    }

    /// Returns a finished request's memory to the system, then records what
    /// the next request starts from.
    pub fn clean_up_after_request(&mut self, runtime: &MlxRuntime) {
        // A failed clean-up leaves the memory in the `mlx_buffer_cache`, not lost; the next
        // request reuses it, so it is not worth failing the request over.
        let _cleanup_result = runtime.synchronize_gpu_stream_and_clear_mlx_buffer_cache();
        self.post_cleanup_memory_telemetry = self.observe(runtime);
    }

    pub fn take_post_cleanup_memory_telemetry(&mut self) -> Option<MlxMemoryTelemetry> {
        self.post_cleanup_memory_telemetry.take()
    }
}

/// Applies a live MLX memory ceiling update across a speech or transcription
/// engine's settings, loaded runtime, and memory account.
pub fn update_speech_engine_memory_limit(
    loaded: Option<(&mut MlxRuntime, &mut SpeechMemoryAccount)>,
    effective_mlx_memory_ceiling_bytes: &mut usize,
    mlx_buffer_cache_limit_bytes: &mut usize,
    requested_mlx_memory_ceiling_bytes: u64,
) -> Result<MlxMemoryLimitAdjustment, LiveMemoryLimitRefusal> {
    match loaded {
        Some((runtime, memory_account)) => {
            let applied_ceiling = move_engine_ceiling(
                Some(runtime),
                effective_mlx_memory_ceiling_bytes,
                mlx_buffer_cache_limit_bytes,
                requested_mlx_memory_ceiling_bytes,
            )?;
            memory_account
                .set_effective_mlx_memory_ceiling_bytes(requested_mlx_memory_ceiling_bytes);
            let telemetry = memory_account.observe(runtime);
            Ok(applied_ceiling.into_adjustment(requested_mlx_memory_ceiling_bytes, telemetry))
        }
        None => {
            let applied_ceiling = move_engine_ceiling(
                None,
                effective_mlx_memory_ceiling_bytes,
                mlx_buffer_cache_limit_bytes,
                requested_mlx_memory_ceiling_bytes,
            )?;
            Ok(applied_ceiling.into_adjustment(requested_mlx_memory_ceiling_bytes, None))
        }
    }
}
