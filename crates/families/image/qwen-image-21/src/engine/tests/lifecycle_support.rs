//! Scripted Qwen-Image-2.1 component owner shared by lifecycle user-journey tests.

use std::sync::{Arc, Mutex};

use crate::{
    QWEN_IMAGE_21_OFFICIAL_MODEL_ID, QwenImage21ComponentLoad, QwenImage21EngineComponents,
    QwenImage21EngineRequest, QwenImage21ImageEngine, QwenImage21RenderAdvance,
    QwenImage21Rendered, qwen_image_21_image_generation_capabilities,
};
use image_generation::image_engine_shell::ImageEngineComponents;
use image_generation::image_engine_shell_test_support::{
    ScriptedImageComponentCore, scripted_image_command,
};
pub(super) use image_generation::image_engine_shell_test_support::{
    assert_final_cleanup_memory, cloned_events,
};
use ipc_protocol::{ImageGenerationCommand, RequestId};
use memory_policy::telemetry::MlxMemoryTelemetry;
use model_primitives::performance_attribution::PerformanceAttributionOutcome;

/// The revision the scripted artifact claims; distinct from any real Hub SHA on purpose so a
/// leaked real identity could never satisfy the fake.
pub(super) const SCRIPTED_REVISION: &str = "0000000000000000000000000000000000000042";

pub(super) fn fake_engine(
    lifecycle_events: Arc<Mutex<Vec<String>>>,
    failing_boundary: Option<&str>,
) -> QwenImage21ImageEngine {
    build_scripted_qwen_engine(lifecycle_events, failing_boundary, Vec::new())
}

/// A fake whose render boundaries are injected, mirroring how a scripted session reports.
pub(super) fn scripted_advances_engine(
    lifecycle_events: Arc<Mutex<Vec<String>>>,
    advances: Vec<Result<QwenImage21RenderAdvance, String>>,
) -> QwenImage21ImageEngine {
    build_scripted_qwen_engine(lifecycle_events, None, advances)
}

fn build_scripted_qwen_engine(
    lifecycle_events: Arc<Mutex<Vec<String>>>,
    failing_boundary: Option<&str>,
    advances: Vec<Result<QwenImage21RenderAdvance, String>>,
) -> QwenImage21ImageEngine {
    QwenImage21ImageEngine::from_components(
        QWEN_IMAGE_21_OFFICIAL_MODEL_ID,
        Box::new(FakeComponents {
            core: ScriptedImageComponentCore::new(
                QWEN_IMAGE_21_OFFICIAL_MODEL_ID,
                SCRIPTED_REVISION,
                qwen_image_21_image_generation_capabilities(),
                400_000_000,
                lifecycle_events,
                failing_boundary,
            ),
            advances,
            next_advance_index: 0,
        }),
    )
}

pub(super) fn valid_command(request_id: u64, seed: u64) -> ImageGenerationCommand {
    scripted_image_command(
        request_id,
        QWEN_IMAGE_21_OFFICIAL_MODEL_ID,
        1_024,
        1_024,
        6,
        seed,
    )
}

/// The boundary sequence one six-step fake render reports.
pub(super) fn six_step_render_advances() -> Vec<Result<QwenImage21RenderAdvance, String>> {
    let mut advances = vec![
        Ok(QwenImage21RenderAdvance::Preparing),
        Ok(QwenImage21RenderAdvance::ConditioningCompleted),
        Ok(QwenImage21RenderAdvance::NoisePrepared),
    ];
    for completed_steps in 1..=6 {
        advances.push(Ok(QwenImage21RenderAdvance::DenoisingStep {
            completed_steps,
            total_steps: 6,
        }));
    }
    advances.push(Ok(QwenImage21RenderAdvance::DecodingCompleted));
    advances.push(Ok(QwenImage21RenderAdvance::Rendered(scripted_rendered())));
    advances
}

pub(super) fn scripted_rendered() -> QwenImage21Rendered {
    QwenImage21Rendered {
        width: 8,
        height: 8,
        // A tiny valid PNG: the engine must encode whatever the session produced.
        rgb_bytes: vec![0_u8; 8 * 8 * 3],
    }
}

struct FakeComponents {
    core: ScriptedImageComponentCore,
    advances: Vec<Result<QwenImage21RenderAdvance, String>>,
    next_advance_index: usize,
}

impl ImageEngineComponents for FakeComponents {
    fn load(&mut self) -> Result<QwenImage21ComponentLoad, String> {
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

impl QwenImage21EngineComponents for FakeComponents {
    fn start_request(
        &mut self,
        request_id: RequestId,
        request: QwenImage21EngineRequest,
    ) -> Result<(), String> {
        self.core.record(&format!(
            "start:{}:{}x{}:{}:{}",
            request_id.value(),
            request.width_pixels,
            request.height_pixels,
            request.steps,
            request.seed
        ))?;
        self.next_advance_index = 0;
        self.core.reset_post_cleanup_memory();
        Ok(())
    }

    fn advance_render(&mut self) -> Result<QwenImage21RenderAdvance, String> {
        let boundary_name = if self.next_advance_index == 0 {
            "prepare".to_owned()
        } else {
            format!("advance:{}", self.next_advance_index)
        };
        self.core.record(&boundary_name)?;
        let advance = self
            .advances
            .get(self.next_advance_index)
            .cloned()
            .unwrap_or_else(|| Ok(QwenImage21RenderAdvance::Rendered(scripted_rendered())));
        self.next_advance_index += 1;
        advance
    }
}
