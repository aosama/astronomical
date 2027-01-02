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
mod ring_slab_ops;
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

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntimeError;
use text_generation::RequestDecoderStateStack;
use text_generation::decoder_state::family_decoder_state::FamilyDecoderState;

pub(crate) use persistence::persistence_layout;
pub(crate) use slot_memory::{
    AttentionView, ConvolutionWindow, SlotMemory, SlotShape, SlotVerifyCommit,
};

use crate::network::forward_error;
use crate::pack::PackDescription;
use crate::plan::ForwardPlan;

/// Per-slot rewind handles captured during one linear-chain speculative verify
/// pass over `verified_token_count` rows.
pub struct Inkling2VerifyCommit {
    slots: Vec<SlotVerifyCommit>,
}

impl Inkling2VerifyCommit {
    pub(crate) fn append_evaluation_arrays<'state>(
        &'state self,
        arrays: &mut Vec<&'state MlxArray>,
    ) {
        for slot in &self.slots {
            slot.append_arrays(arrays);
        }
    }
}

/// One request's memory: a [`SlotMemory`] per slot of the forward plan.
pub struct Inkling2RequestMemory {
    slots: Vec<SlotMemory>,
    /// The token count a restore's first step put back, which its second
    /// step checks the boundary against.
    restored_token_count: Option<i32>,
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
        Ok(Self {
            slots,
            restored_token_count: None,
        })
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

    pub(crate) fn begin_linear_verify(&mut self) {
        for slot in &mut self.slots {
            slot.begin_linear_verify();
        }
    }

    pub(crate) fn take_linear_verify_commit(
        &mut self,
    ) -> Result<Inkling2VerifyCommit, MlxRuntimeError> {
        let mut commits = Vec::with_capacity(self.slots.len());
        for slot in &mut self.slots {
            commits.push(slot.take_linear_verify_commit()?);
        }
        Ok(Inkling2VerifyCommit { slots: commits })
    }

    pub(crate) fn cancel_linear_verify(&mut self) {
        for slot in &mut self.slots {
            slot.cancel_linear_verify();
        }
    }

    /// Commits the kept linear prefix (`1..=verified_rows`) and evaluates any
    /// rewound tensors in a single batch so no discarded verify buffers remain
    /// live in the graph.
    pub(crate) fn commit_linear_verify(
        &mut self,
        runtime: &runtime_integration::MlxRuntime,
        commit: Inkling2VerifyCommit,
        kept_token_count: i32,
    ) -> Result<(), MlxRuntimeError> {
        if commit.slots.len() != self.slots.len() {
            return Err(forward_error(
                "linear verify commit slot count does not match request memory",
            ));
        }
        let mut any_rewound = false;
        for (slot, slot_commit) in self.slots.iter_mut().zip(commit.slots) {
            any_rewound |= slot.commit_linear_verify(runtime, slot_commit, kept_token_count)?;
        }
        if any_rewound {
            let mut arrays = Vec::new();
            for slot in &self.slots {
                slot.append_arrays(&mut arrays);
            }
            runtime.evaluate_arrays(&arrays)?;
        }
        Ok(())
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
        Ok(Box::new(Self {
            slots,
            restored_token_count: self.restored_token_count,
        }))
    }

    text_generation::impl_family_decoder_state_persistence!(
        sequence_tensors: |self, runtime, block_start_tokens, block_end_tokens| {
            self.sequence_tensors(
                runtime,
                token_position(block_start_tokens)?..token_position(block_end_tokens)?,
            )
        },
        boundary_tensors: |self, runtime| self.boundary_tensors(runtime),
        restore_sequence: |self, runtime, sequence_blocks, restored_token_count| {
            self.restore_sequence(
                runtime,
                sequence_blocks,
                token_position(restored_token_count)?,
            )
        },
        absorb_boundary: |self, runtime, boundary_tensors| {
            self.absorb_boundary(runtime, boundary_tensors)
        },
    );
}

/// A token count as MLX indexes it.
fn token_position(token_count: usize) -> Result<i32, MlxRuntimeError> {
    i32::try_from(token_count).map_err(|_| forward_error("a prompt is longer than MLX indexes"))
}

#[cfg(test)]
#[path = "request_memory_tests.rs"]
mod request_memory_tests;
