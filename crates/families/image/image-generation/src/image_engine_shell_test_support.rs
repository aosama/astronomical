//! What every image family's scripted lifecycle tests share: the event log a
//! fake component owner writes to, how a finalize is recorded, and the
//! memory a finalized request must report. FLUX.2 Klein and Qwen-Image-2.1
//! each kept their own copy of these before.

use std::sync::{Arc, Mutex};

use ipc_protocol::{
    ImageGenerationCapabilities, ImageGenerationCommand, ImageGenerationSettings, RequestId,
};
use memory_policy::telemetry::{MlxActiveMemoryBreakdown, MlxMemoryTelemetry};
use model_primitives::performance_attribution::PerformanceAttributionOutcome;

use crate::image_engine_shell::ImageComponentLoad;

/// The events a fake has recorded so far, in order.
pub fn cloned_events(lifecycle_events: &Arc<Mutex<Vec<String>>>) -> Vec<String> {
    lifecycle_events
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone()
}

/// Records `event`, then fails it when it is the one the test injects a
/// failure at.
pub fn record_lifecycle_event(
    lifecycle_events: &Arc<Mutex<Vec<String>>>,
    failing_event: Option<&str>,
    event: &str,
) -> Result<(), String> {
    lifecycle_events
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .push(event.to_owned());
    if failing_event == Some(event) {
        Err(format!("injected failure at {event}"))
    } else {
        Ok(())
    }
}

/// The event a finalize records: its outcome, then the failure it reports or
/// the encoded byte count.
pub fn finalize_event(
    outcome: PerformanceAttributionOutcome,
    encoded_bytes: Option<u64>,
    failure_description: Option<&str>,
) -> String {
    let outcome_name = match outcome {
        PerformanceAttributionOutcome::Success => "success",
        PerformanceAttributionOutcome::Rejected => "rejected",
        PerformanceAttributionOutcome::Cancelled => "cancelled",
        PerformanceAttributionOutcome::Failed => "failed",
    };
    let outcome_detail = match failure_description {
        Some(failure_description) => failure_description.to_owned(),
        None => encoded_bytes.unwrap_or(0).to_string(),
    };
    format!("finalize:{outcome_name}:{outcome_detail}")
}

/// The memory a fake reports after cleanup: no mlx_buffer_cache bytes left.
pub fn scripted_post_cleanup_memory() -> MlxMemoryTelemetry {
    MlxMemoryTelemetry::new(
        96_000_000,
        0,
        512_000_000,
        MlxActiveMemoryBreakdown::default(),
    )
}

/// A finalized request must report memory with the mlx_buffer_cache emptied.
pub fn assert_final_cleanup_memory(memory_telemetry: Option<MlxMemoryTelemetry>) {
    let memory_telemetry =
        memory_telemetry.expect("finalized image requests should expose MLX memory");
    assert_eq!(memory_telemetry.mlx_buffer_cache_bytes, 0);
    assert!(memory_telemetry.active_memory_bytes <= memory_telemetry.peak_memory_bytes);
    assert_eq!(
        memory_telemetry.active_memory_breakdown,
        MlxActiveMemoryBreakdown::default()
    );
}

/// Builds a canonical scripted [`ImageGenerationCommand`] for lifecycle tests.
#[must_use]
pub fn scripted_image_command(
    request_id: u64,
    model_id: &str,
    width_pixels: u32,
    height_pixels: u32,
    steps: u16,
    seed: u64,
) -> ImageGenerationCommand {
    ImageGenerationCommand {
        request_id: RequestId::new(request_id),
        model: model_id.to_owned(),
        prompt: "Romeo and Juliet".to_owned(),
        settings: ImageGenerationSettings {
            width_pixels,
            height_pixels,
            steps,
            guidance_thousandths: 1_000,
            seed,
        },
    }
}

/// Shared event-recording, load, and finalization state for scripted family component fakes.
pub struct ScriptedImageComponentCore {
    model_id: &'static str,
    revision: &'static str,
    capabilities: ImageGenerationCapabilities,
    minimum_mlx_memory_ceiling_bytes: u64,
    lifecycle_events: Arc<Mutex<Vec<String>>>,
    failing_event: Option<String>,
    post_cleanup_memory_telemetry: Option<MlxMemoryTelemetry>,
}

impl ScriptedImageComponentCore {
    #[must_use]
    pub fn new(
        model_id: &'static str,
        revision: &'static str,
        capabilities: ImageGenerationCapabilities,
        minimum_mlx_memory_ceiling_bytes: u64,
        lifecycle_events: Arc<Mutex<Vec<String>>>,
        failing_event: Option<&str>,
    ) -> Self {
        Self {
            model_id,
            revision,
            capabilities,
            minimum_mlx_memory_ceiling_bytes,
            lifecycle_events,
            failing_event: failing_event.map(str::to_owned),
            post_cleanup_memory_telemetry: None,
        }
    }

    pub fn record(&self, event: &str) -> Result<(), String> {
        record_lifecycle_event(&self.lifecycle_events, self.failing_event.as_deref(), event)
    }

    pub fn reset_post_cleanup_memory(&mut self) {
        self.post_cleanup_memory_telemetry = None;
    }

    pub fn load(&self) -> Result<ImageComponentLoad, String> {
        self.record("load")?;
        Ok(ImageComponentLoad::new(
            self.model_id,
            self.revision,
            self.capabilities.clone(),
            self.minimum_mlx_memory_ceiling_bytes,
        ))
    }

    pub fn finalize_request(
        &mut self,
        outcome: PerformanceAttributionOutcome,
        encoded_bytes: Option<u64>,
        failure_description: Option<&str>,
    ) -> Result<(), String> {
        self.record(&finalize_event(outcome, encoded_bytes, failure_description))?;
        self.post_cleanup_memory_telemetry = Some(scripted_post_cleanup_memory());
        Ok(())
    }

    pub fn take_post_cleanup_memory_telemetry(&mut self) -> Option<MlxMemoryTelemetry> {
        self.post_cleanup_memory_telemetry.take()
    }
}
