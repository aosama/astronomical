//! Lazily grown fp16 rotary `(cos, sin)` cache with precomputed inverse
//! frequencies for [`super::stateful_decoder_stack::StatefulDecoderStack`]
//! (`#3000`).
//!
//! Previously every decode and prefill step called `rotary_tables(...)` +
//! `f32_slice_to_f16_bits(...)`, allocating 4 heap vectors and recomputing
//! `powf`/`cos`/`sin` per step. Caching fp16 `(cos, sin)` rows per position
//! eliminates per-token trig math and heap allocations while remaining
//! bit-identical to [`crate::documents::decoder_layer::rotary_position::rotary_tables`].

use crate::weights::half_precision::f32_to_f16_bits;

/// Precomputes inverse rotary frequencies once and caches fp16 `(cos, sin)`
/// vectors per token position, returning zero-copy slices for `W = 1` decode
/// and reusing transposed scratch buffers for `W > 1` prefill.
pub(super) struct RotaryPositionCache {
    pair_count: usize,
    inverse_frequencies: Vec<f64>,
    cached_positions: usize,
    /// Row-major `[position][pair_index]` fp16 cosines.
    cosines_by_position: Vec<u16>,
    /// Row-major `[position][pair_index]` fp16 sines.
    sines_by_position: Vec<u16>,
    /// Reusable `[pair_index][token_index]` scratch for `token_count > 1`.
    scratch_cosines: Vec<u16>,
    /// Reusable `[pair_index][token_index]` scratch for `token_count > 1`.
    scratch_sines: Vec<u16>,
}

impl RotaryPositionCache {
    #[must_use]
    pub(super) fn new(pair_count: usize, rotary_base: f32, max_step_width: usize) -> Self {
        let mut inverse_frequencies = Vec::with_capacity(pair_count);
        for pair_index in 0..pair_count {
            inverse_frequencies
                .push(f64::from(rotary_base).powf(-(pair_index as f64) / pair_count as f64));
        }
        let max_scratch_elements = pair_count.saturating_mul(max_step_width);
        Self {
            pair_count,
            inverse_frequencies,
            cached_positions: 0,
            cosines_by_position: Vec::new(),
            sines_by_position: Vec::new(),
            scratch_cosines: vec![0_u16; max_scratch_elements],
            scratch_sines: vec![0_u16; max_scratch_elements],
        }
    }

    /// Returns channel-major `[pairs][token_count]` fp16 `(cosines, sines)` for
    /// `[first_position, first_position + token_count)`.
    ///
    /// For `token_count == 1`, `[pairs][1]` has identical layout to `[1][pairs]`,
    /// so slices are borrowed directly from the cache with zero copies.
    pub(super) fn tables_fp16(
        &mut self,
        first_position: usize,
        token_count: usize,
    ) -> (&[u16], &[u16]) {
        let total_elements = self.pair_count.saturating_mul(token_count);
        if total_elements == 0 {
            return (&[], &[]);
        }
        let end_position = first_position.saturating_add(token_count);
        self.ensure_positions_cached(end_position);
        if token_count == 1 {
            let offset = first_position * self.pair_count;
            return (
                &self.cosines_by_position[offset..offset + self.pair_count],
                &self.sines_by_position[offset..offset + self.pair_count],
            );
        }
        if self.scratch_cosines.len() < total_elements {
            self.scratch_cosines.resize(total_elements, 0);
            self.scratch_sines.resize(total_elements, 0);
        }
        for pair_index in 0..self.pair_count {
            let row_offset = pair_index * token_count;
            for token_index in 0..token_count {
                let cache_index = (first_position + token_index) * self.pair_count + pair_index;
                self.scratch_cosines[row_offset + token_index] =
                    self.cosines_by_position[cache_index];
                self.scratch_sines[row_offset + token_index] = self.sines_by_position[cache_index];
            }
        }
        (
            &self.scratch_cosines[..total_elements],
            &self.scratch_sines[..total_elements],
        )
    }

    fn ensure_positions_cached(&mut self, required_positions: usize) {
        if required_positions <= self.cached_positions || self.pair_count == 0 {
            return;
        }
        let additional_elements = (required_positions - self.cached_positions) * self.pair_count;
        self.cosines_by_position.reserve(additional_elements);
        self.sines_by_position.reserve(additional_elements);
        for position in self.cached_positions..required_positions {
            let position_f64 = position as f64;
            for &inverse_frequency in &self.inverse_frequencies {
                let angle = position_f64 * inverse_frequency;
                self.cosines_by_position
                    .push(f32_to_f16_bits(angle.cos() as f32));
                self.sines_by_position
                    .push(f32_to_f16_bits(angle.sin() as f32));
            }
        }
        self.cached_positions = required_positions;
    }
}

#[cfg(test)]
#[path = "rotary_position_cache_tests.rs"]
mod tests;
