//! What a request carries from token to token.
//!
//! Every run of a layer attends over its own keys and values and has four
//! short convolutions that look back a few rows. The forward plan gives
//! each run a memory slot; this is the set of those slots. It rides on the
//! request's decoder state stack as the family's own state, so it joins
//! every checkpoint and restore the generation loop takes and counts toward
//! the request's memory, without the shared engine knowing its shape.
//!
//! `persistence` writes the memory out as the named tensors the
//! `astro_ssd_prompt_cache` keeps, and reads it back.
//!
//! The messages between core passes are not here: they are rebuilt inside
//! each forward from that forward's own rows.

mod key_positions;
// The shell's `astro_ssd_prompt_cache` publisher and restorer call this
// once `FamilyDecoderState` carries the persistence hook (issue #2775);
// until then only its tests read it.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the shell calls it once FamilyDecoderState persists"
    )
)]
mod persistence;
mod slot_memory;

use std::any::Any;

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntimeError;
use text_generation::RequestDecoderStateStack;
use text_generation::decoder_state::family_decoder_state::FamilyDecoderState;

pub(crate) use slot_memory::{AttentionView, ConvolutionWindow, SlotMemory, SlotShape};

use crate::network::forward_error;
use crate::pack::PackDescription;
use crate::plan::ForwardPlan;

/// One request's memory: a [`SlotMemory`] per slot of the forward plan.
pub struct Inkling2RequestMemory {
    slots: Vec<SlotMemory>,
}

impl Inkling2RequestMemory {
    /// A new request's memory: every slot empty.
    /// `whole_context_growth_tokens` is how many tokens a whole-context key
    /// or value slab gains at a time.
    pub(crate) fn empty(
        plan: &ForwardPlan,
        description: &PackDescription,
        whole_context_growth_tokens: i32,
    ) -> Result<Self, MlxRuntimeError> {
        let shape = SlotShape::of(description, whole_context_growth_tokens);
        let mut slots = Vec::with_capacity(plan.memory_slots().len());
        for attention_span in plan.memory_slots() {
            slots.push(SlotMemory::empty(*attention_span, shape)?);
        }
        Ok(Self { slots })
    }

    /// The memory the engine installed when the request started.
    pub(crate) fn of_request(
        request_decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<&mut Self, MlxRuntimeError> {
        request_decoder_state
            .family_state_mut::<Self>()
            .ok_or_else(|| forward_error("the request was started without this family's memory"))
    }

    pub(crate) fn slot_mut(
        &mut self,
        memory_slot: usize,
    ) -> Result<&mut SlotMemory, MlxRuntimeError> {
        self.slots
            .get_mut(memory_slot)
            .ok_or_else(|| forward_error("the request's memory has no such slot"))
    }
}

impl FamilyDecoderState for Inkling2RequestMemory {
    fn payload_byte_count(&self) -> u64 {
        let mut payload_byte_count = 0_u64;
        for slot in &self.slots {
            payload_byte_count = payload_byte_count.saturating_add(slot.payload_byte_count());
        }
        payload_byte_count
    }

    fn append_evaluation_arrays<'state>(&'state self, arrays: &mut Vec<&'state MlxArray>) {
        for slot in &self.slots {
            slot.append_arrays(arrays);
        }
    }

    fn snapshot(&self) -> Result<Box<dyn FamilyDecoderState>, MlxRuntimeError> {
        let mut slots = Vec::with_capacity(self.slots.len());
        for slot in &self.slots {
            slots.push(slot.snapshot()?);
        }
        Ok(Box::new(Self { slots }))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[cfg(test)]
#[path = "request_memory_tests.rs"]
mod request_memory_tests;
