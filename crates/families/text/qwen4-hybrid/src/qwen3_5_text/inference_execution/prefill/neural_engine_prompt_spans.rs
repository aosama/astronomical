//! What the engine does differently for a prompt while Neural
//! Engine programs are attached to its model (issue #2585).

use crate::qwen3_5_text::inference_execution::Qwen3_5EngineState;
use crate::qwen3_5_text::inference_execution::layer_major_span_plan::LayerMajorSpanPlan;

impl Qwen3_5EngineState {
    /// The plan cut to its first span while programs are attached, which
    /// choose their engines and are timed a span at a time; otherwise the
    /// plan as it is.
    pub(in crate::qwen3_5_text::inference_execution) fn one_span_while_neural_engine_programs_are_attached(
        &self,
        whole_stretch_plan: LayerMajorSpanPlan,
        prefill_start: usize,
    ) -> LayerMajorSpanPlan {
        let has_neural_engine_programs = self.core.model.as_ref().is_some_and(|model| {
            model
                .optional_accelerators
                .neural_engine_mlp_prefill
                .is_some()
        });
        if has_neural_engine_programs {
            whole_stretch_plan.limited_to_first_span(prefill_start)
        } else {
            whole_stretch_plan
        }
    }

    /// Before a span runs: a waiting program measurement must not read
    /// through this GPU work, and attached programs decide whether the span
    /// uses them.
    pub(in crate::qwen3_5_text::inference_execution) fn ready_neural_engine_programs_for_span(
        &mut self,
        span_token_count: usize,
    ) {
        self.neural_engine_prefill.note_gpu_used();
        if let Some(model) = self.core.model.as_ref() {
            model.decide_neural_engine_for_prompt_span(span_token_count);
        }
    }

    /// Moves the programs along, or settles what the last request learned
    /// about them. Only called while no request is active, which is when
    /// programs can be attached or released.
    pub(in crate::qwen3_5_text::inference_execution) fn advance_neural_engine_preparation(
        &mut self,
    ) -> Option<ipc_protocol::NeuralEnginePrefillStatus> {
        let model = self.core.model.as_mut()?;
        let status = self
            .neural_engine_prefill
            .advance(model, &self.core.chunking);
        if status.is_some() {
            model.sync_neural_engine_wired_bytes();
        }
        status
    }

    /// Advances non-blocking idle Apple Neural Engine vision bucket prewarming
    /// one step while the worker is idle between requests (#3799).
    pub(in crate::qwen3_5_text::inference_execution) fn advance_neural_engine_vision_prewarm(
        &mut self,
    ) -> engine_core::inference_engine::NeuralEngineVisionPrewarmStep {
        let Some(model) = self.core.model.as_mut() else {
            return engine_core::inference_engine::NeuralEngineVisionPrewarmStep::DONE;
        };
        let step = model.vision_model.as_ref().map_or(
            engine_core::inference_engine::NeuralEngineVisionPrewarmStep::DONE,
            |vision| vision.advance_idle_bucket_prewarm(),
        );
        let has_update = matches!(
            &step,
            engine_core::inference_engine::NeuralEngineVisionPrewarmStep::Complete {
                status_update: Some(_),
            } | engine_core::inference_engine::NeuralEngineVisionPrewarmStep::InProgress {
                status_update: Some(_),
            }
        );
        if has_update {
            model.sync_neural_engine_wired_bytes();
        }
        step
    }

    /// Polls changed live Apple Neural Engine prefill counters and background
    /// vision status mid-request so `/v1/status` stays current across every
    /// prefill chunk and pipelined image completion (#3794).
    pub(in crate::qwen3_5_text::inference_execution) fn poll_live_neural_engine_telemetry(
        &mut self,
    ) -> (
        Option<ipc_protocol::NeuralEnginePrefillStatus>,
        Option<ipc_protocol::NeuralEngineVisionStatus>,
    ) {
        let Some(model) = self.core.model.as_ref() else {
            return (None, None);
        };
        let prefill_update = self.neural_engine_prefill.poll_live_counters(model);
        let vision_update = model
            .vision_model
            .as_ref()
            .and_then(|vision| vision.poll_changed_live_status());
        (prefill_update, vision_update)
    }
}
