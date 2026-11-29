//! Turns a pack's loop into a flat list of steps.
//!
//! A pack may run a stretch of its layers, the core, several times. Each
//! later pass starts again from the stream the core was entered with and
//! hears the pass before it through messages. All of that is decided here,
//! so the forward is a plain walk over the steps and never asks which pass
//! it is on.
//!
//! Every run of a layer attends over its own keys and values, so every run
//! gets its own memory slot. The plan numbers the slots; a request's memory
//! is built from the plan and therefore always matches it.

use crate::pack::{AttentionSpan, PackDescription};

/// One run of one layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerRun {
    pub layer: usize,
    /// Which of the request's memory slots this run reads and extends.
    pub memory_slot: usize,
    /// On a pass after the first, the layer's place within the core: the
    /// run then receives the messages addressed to that place.
    pub hears_messages_as_core_layer: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanStep {
    RunLayer(LayerRun),
    /// Keep the stream as it enters the core; later passes start from it.
    MarkCoreEntry,
    /// Distil the pass that just ended into messages, then return to the
    /// stream kept at the core's entry.
    StartNextPass,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForwardPlan {
    steps: Vec<PlanStep>,
    /// The attention span of each memory slot, by slot number.
    memory_slots: Vec<AttentionSpan>,
}

impl ForwardPlan {
    #[must_use]
    pub fn for_pack(description: &PackDescription) -> Self {
        let layer_count = description.layers.len();
        let mut plan = Self {
            steps: Vec::new(),
            memory_slots: Vec::new(),
        };
        let Some(core) = &description.core else {
            plan.run_layers(description, 0, layer_count, None);
            return plan;
        };
        plan.run_layers(description, 0, core.layers.start, None);
        plan.steps.push(PlanStep::MarkCoreEntry);
        plan.run_layers(description, core.layers.start, core.layers.end, None);
        for _later_pass in 1..core.pass_count {
            plan.steps.push(PlanStep::StartNextPass);
            plan.run_layers(
                description,
                core.layers.start,
                core.layers.end,
                Some(core.layers.start),
            );
        }
        plan.run_layers(description, core.layers.end, layer_count, None);
        plan
    }

    /// Appends one run of each layer in `first_layer..end_layer`.
    /// `core_start` is given on passes that hear messages.
    fn run_layers(
        &mut self,
        description: &PackDescription,
        first_layer: usize,
        end_layer: usize,
        core_start: Option<usize>,
    ) {
        let layer_descriptions = &description.layers[first_layer..end_layer];
        for (layer_offset, layer_description) in layer_descriptions.iter().enumerate() {
            let layer = first_layer + layer_offset;
            let hears_messages_as_core_layer = core_start.map(|core_start| layer - core_start);
            self.steps.push(PlanStep::RunLayer(LayerRun {
                layer,
                memory_slot: self.memory_slots.len(),
                hears_messages_as_core_layer,
            }));
            self.memory_slots.push(layer_description.attention_span);
        }
    }

    #[must_use]
    pub fn steps(&self) -> &[PlanStep] {
        &self.steps
    }

    /// The attention span of each memory slot, by slot number.
    #[must_use]
    pub fn memory_slots(&self) -> &[AttentionSpan] {
        &self.memory_slots
    }
}

#[cfg(test)]
#[path = "forward_plan_tests.rs"]
mod forward_plan_tests;
