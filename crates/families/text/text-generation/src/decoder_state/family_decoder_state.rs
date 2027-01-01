//! Request state a text family keeps beyond its layers' attention and
//! recurrent state.
//!
//! The per-layer state the `astro_decoder_state_cache` layout describes is
//! enough for Qwen 3.5. A family that adds its own per-request memory (the
//! Flash-Next indexer's compressed keys and its n-gram history) puts it
//! here, so it travels with the request, joins every checkpoint and restore
//! the loop takes around a retried prompt chunk, and counts toward the
//! request's memory, without the shell knowing what the family stores.
//!
//! A family whose state should survive in the `astro_ssd_prompt_cache`
//! also writes it out as named tensors and reads it back, through the four
//! persistence methods below. Their names are the family's to choose and
//! must not collide with the shell layers' (`layer_<index>_<role>`); the
//! model declares them in its persistence layout. Each method defaults to
//! a family state that saves nothing.

use std::any::Any;
use std::collections::HashMap;

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

/// Opaque per-family snapshot captured at a live multi-turn checkpoint.
pub trait FamilyTurnCheckpoint: Any {
    fn as_any(&self) -> &dyn Any;
}

/// One family's extra per-request state.
pub trait FamilyDecoderState: Any {
    /// Bytes the state holds, counted with the request's decoder state.
    fn payload_byte_count(&self) -> u64;

    /// Arrays a forward updates that no forward output depends on, so they
    /// must be evaluated with it; otherwise each step's lazy update would
    /// chain onto the last one's and the graph would grow without bound.
    fn append_evaluation_arrays<'state>(&'state self, arrays: &mut Vec<&'state MlxArray>);

    /// A copy a later restore returns to. Arrays are shared handles, so the
    /// copy costs no array memory until either side changes.
    fn snapshot(&self) -> Result<Box<dyn FamilyDecoderState>, MlxRuntimeError>;

    /// The tensors of the tokens `block_start_tokens..block_end_tokens`
    /// that grow with the prompt, saved once per block.
    fn astro_ssd_prompt_cache_sequence_tensors(
        &self,
        _runtime: &MlxRuntime,
        _block_start_tokens: usize,
        _block_end_tokens: usize,
    ) -> Result<HashMap<String, MlxArray>, MlxRuntimeError> {
        Ok(HashMap::new())
    }

    /// The tensors saved whole at a prompt boundary.
    fn astro_ssd_prompt_cache_boundary_tensors(
        &self,
        _runtime: &MlxRuntime,
    ) -> Result<HashMap<String, MlxArray>, MlxRuntimeError> {
        Ok(HashMap::new())
    }

    /// Puts back what grows with the prompt from every restored block, in
    /// order, for `restored_token_count` tokens.
    fn restore_astro_ssd_prompt_cache_sequence(
        &mut self,
        _runtime: &MlxRuntime,
        _sequence_blocks: &[HashMap<String, MlxArray>],
        _restored_token_count: usize,
    ) -> Result<(), MlxRuntimeError> {
        Ok(())
    }

    /// Puts back what is saved whole, from the newest restored boundary.
    fn absorb_astro_ssd_prompt_cache_boundary(
        &mut self,
        _runtime: &MlxRuntime,
        _boundary_tensors: &HashMap<String, MlxArray>,
    ) -> Result<(), MlxRuntimeError> {
        Ok(())
    }

    /// Captures a lightweight handle-retained checkpoint for in-place
    /// multi-turn rewind, or `Ok(None)` when the family state cannot be
    /// rewound safely (for example, SSD-offloaded sparse KV).
    fn capture_turn_checkpoint(
        &self,
    ) -> Result<Option<Box<dyn FamilyTurnCheckpoint>>, MlxRuntimeError> {
        Ok(None)
    }

    /// Rewinds this family state in place to a checkpoint captured earlier.
    /// Returns `Ok(false)` when the checkpoint cannot be applied.
    fn restore_turn_checkpoint(
        &mut self,
        _checkpoint: &dyn FamilyTurnCheckpoint,
    ) -> Result<bool, MlxRuntimeError> {
        Ok(false)
    }

    /// Whether `layer_index`'s full-attention KV cache has been offloaded out of
    /// the live decoder-state stack (for example, Flash-Next sparse KV offload).
    fn has_offloaded_sparse_kv_layer(&self, _layer_index: usize) -> bool {
        false
    }

    fn as_any(&self) -> &dyn Any;

    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// Forwards the four `astro_ssd_prompt_cache` persistence hooks and `Any`
/// downcasts of `FamilyDecoderState` to a family state's own helpers.
#[macro_export]
macro_rules! impl_family_decoder_state_persistence {
    (
        sequence_tensors: |$seq_self:ident, $seq_rt:ident, $seq_start:ident, $seq_end:ident| $seq_body:expr,
        boundary_tensors: |$bnd_self:ident, $bnd_rt:ident| $bnd_body:expr,
        restore_sequence: |$rseq_self:ident, $rseq_rt:ident, $rseq_blocks:ident, $rseq_tokens:ident| $rseq_body:expr,
        absorb_boundary: |$abnd_self:ident, $abnd_rt:ident, $abnd_tensors:ident| $abnd_body:expr $(,)?
    ) => {
        fn astro_ssd_prompt_cache_sequence_tensors(
            &$seq_self,
            $seq_rt: &runtime_integration::MlxRuntime,
            $seq_start: usize,
            $seq_end: usize,
        ) -> Result<std::collections::HashMap<String, mlx_bridge::MlxArray>, runtime_integration::MlxRuntimeError>
        {
            $seq_body
        }

        fn astro_ssd_prompt_cache_boundary_tensors(
            &$bnd_self,
            $bnd_rt: &runtime_integration::MlxRuntime,
        ) -> Result<std::collections::HashMap<String, mlx_bridge::MlxArray>, runtime_integration::MlxRuntimeError>
        {
            $bnd_body
        }

        fn restore_astro_ssd_prompt_cache_sequence(
            &mut $rseq_self,
            $rseq_rt: &runtime_integration::MlxRuntime,
            $rseq_blocks: &[std::collections::HashMap<String, mlx_bridge::MlxArray>],
            $rseq_tokens: usize,
        ) -> Result<(), runtime_integration::MlxRuntimeError> {
            $rseq_body
        }

        fn absorb_astro_ssd_prompt_cache_boundary(
            &mut $abnd_self,
            $abnd_rt: &runtime_integration::MlxRuntime,
            $abnd_tensors: &std::collections::HashMap<String, mlx_bridge::MlxArray>,
        ) -> Result<(), runtime_integration::MlxRuntimeError> {
            $abnd_body
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
    };
}
