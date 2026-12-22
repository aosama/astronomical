//! Scripted FLUX component owner shared by lifecycle user-journey tests.

use std::sync::{Arc, Mutex};

use crate::{
    FLUX2_KLEIN_OFFICIAL_MODEL_ID, FLUX2_KLEIN_OFFICIAL_REVISION, Flux2KleinComponentLoad,
    Flux2KleinEngineComponents, Flux2KleinFlowStep, Flux2KleinImageDimensions,
    Flux2KleinImageEngine,
};
use image_generation::image_engine_shell::ImageEngineComponents;
use image_generation::image_engine_shell_test_support::{
    ScriptedImageComponentCore, scripted_image_command,
};
pub(super) use image_generation::image_engine_shell_test_support::{
    assert_final_cleanup_memory, cloned_events,
};
use ipc_protocol::{ImageGenerationCapabilities, ImageGenerationCommand, RequestId};
use memory_policy::telemetry::MlxMemoryTelemetry;
use model_primitives::performance_attribution::PerformanceAttributionOutcome;

pub(super) fn fake_engine(
    lifecycle_events: Arc<Mutex<Vec<String>>>,
    failing_event: Option<&str>,
) -> Flux2KleinImageEngine {
    scripted_engine(lifecycle_events, failing_event, 0, 0)
}

pub(super) fn bounded_fake_engine(
    lifecycle_events: Arc<Mutex<Vec<String>>>,
    groups_before_euler: usize,
) -> Flux2KleinImageEngine {
    scripted_engine(lifecycle_events, None, groups_before_euler, 0)
}

pub(super) fn bounded_conditioning_fake_engine(
    lifecycle_events: Arc<Mutex<Vec<String>>>,
    conditioning_groups_before_complete: usize,
) -> Flux2KleinImageEngine {
    scripted_engine(
        lifecycle_events,
        None,
        0,
        conditioning_groups_before_complete,
    )
}

fn scripted_engine(
    lifecycle_events: Arc<Mutex<Vec<String>>>,
    failing_event: Option<&str>,
    groups_before_euler: usize,
    conditioning_groups_before_complete: usize,
) -> Flux2KleinImageEngine {
    Flux2KleinImageEngine::from_components(
        FLUX2_KLEIN_OFFICIAL_MODEL_ID,
        Box::new(FakeComponents {
            core: ScriptedImageComponentCore::new(
                FLUX2_KLEIN_OFFICIAL_MODEL_ID,
                FLUX2_KLEIN_OFFICIAL_REVISION,
                flux_test_capabilities(),
                400_000_000,
                lifecycle_events,
                failing_event,
            ),
            groups_before_euler,
            next_group_index: 0,
            conditioning_groups_before_complete,
            next_conditioning_group_index: 0,
        }),
    )
}

fn flux_test_capabilities() -> ImageGenerationCapabilities {
    ImageGenerationCapabilities {
        minimum_width_pixels: 64,
        maximum_width_pixels: 1_024,
        minimum_height_pixels: 64,
        maximum_height_pixels: 1_024,
        dimension_multiple_pixels: 16,
        maximum_steps: 4,
        maximum_guidance_thousandths: 1_000,
        output_mime_types: vec!["image/png".to_owned()],
    }
}

pub(super) fn valid_command(request_id: u64, seed: u64) -> ImageGenerationCommand {
    scripted_image_command(request_id, FLUX2_KLEIN_OFFICIAL_MODEL_ID, 64, 64, 4, seed)
}

struct FakeComponents {
    core: ScriptedImageComponentCore,
    groups_before_euler: usize,
    next_group_index: usize,
    conditioning_groups_before_complete: usize,
    next_conditioning_group_index: usize,
}

impl ImageEngineComponents for FakeComponents {
    fn load(&mut self) -> Result<Flux2KleinComponentLoad, String> {
        self.core.load()
    }

    fn finalize_request(
        &mut self,
        outcome: PerformanceAttributionOutcome,
        encoded_bytes: Option<u64>,
        failure_description: Option<&str>,
    ) -> Result<(), String> {
        self.core
            .finalize_request(outcome, encoded_bytes, failure_description)
    }

    fn take_post_cleanup_memory_telemetry(&mut self) -> Option<MlxMemoryTelemetry> {
        self.core.take_post_cleanup_memory_telemetry()
    }
}

impl Flux2KleinEngineComponents for FakeComponents {
    fn start_request(
        &mut self,
        _request_id: RequestId,
        dimensions: Flux2KleinImageDimensions,
        seed: u64,
    ) -> Result<crate::scheduler::Flux2KleinFlowSchedule, String> {
        assert_eq!(
            (dimensions.width_pixels(), dimensions.height_pixels()),
            (64, 64)
        );
        self.next_group_index = 0;
        self.next_conditioning_group_index = 0;
        self.core.reset_post_cleanup_memory();
        self.core.record(&format!("start:{seed}"))?;
        crate::scheduler::Flux2KleinFlowScheduler::schedule(
            dimensions.width_pixels(),
            dimensions.height_pixels(),
        )
        .map_err(|error| error.to_string())
    }

    fn condition_prompt(&mut self, prompt: &str) -> Result<bool, String> {
        if self.conditioning_groups_before_complete == 0 {
            self.core.record(&format!("condition:{prompt}"))?;
            return Ok(true);
        }
        if self.next_conditioning_group_index < self.conditioning_groups_before_complete {
            self.core.record(&format!(
                "condition-layer:{}",
                self.next_conditioning_group_index
            ))?;
            self.next_conditioning_group_index += 1;
            return Ok(false);
        }
        self.core.record("condition-complete")?;
        Ok(true)
    }

    fn initialize_keyed_noise(&mut self, seed: u64, _initial_sigma: f64) -> Result<(), String> {
        self.core.record(&format!("noise:{seed}"))
    }

    fn denoise_euler(
        &mut self,
        step_index: usize,
        _flow_step: Flux2KleinFlowStep,
    ) -> Result<bool, String> {
        if self.next_group_index < self.groups_before_euler {
            self.core
                .record(&format!("group:{step_index}:{}", self.next_group_index))?;
            self.next_group_index += 1;
            return Ok(false);
        }
        self.next_group_index = 0;
        self.core.record(&format!("denoise:{step_index}"))?;
        Ok(true)
    }

    fn decode_latents(&mut self) -> Result<bool, String> {
        self.core.record("decode")?;
        Ok(true)
    }

    fn encode_png(&mut self) -> Result<Vec<u8>, String> {
        self.core.record("encode")?;
        Ok(b"complete png".to_vec())
    }
}
