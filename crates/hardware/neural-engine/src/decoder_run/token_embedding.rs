//! The embedding lookup of a Prism ternary checkpoint, on the CPU: one row
//! of the lexicon, turned from the basis it is stored in to the basis the
//! layers read.
//!
//! ```text
//! meaning = signs ⊙ H_blocks row
//! ```
//!
//! That is the inverse of the rotation the output head applies before it
//! reads the same lexicon: `H_blocks` is symmetric and orthonormal, so the
//! inverse of `H_blocks · (signs ⊙ x)` is `signs ⊙ (H_blocks · y)`. One row is
//! a few thousand additions, done here exactly in f32 and rounded to fp16
//! once.

use crate::weights::half_precision::f32_slice_to_f16_bits;
use crate::weights::walsh_hadamard::walsh_hadamard_in_place;

/// Why a lexicon row could not be turned to the layers' basis.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum TokenEmbeddingError {
    #[error("a lexicon row of {row_length} values was given {sign_count} rotation signs")]
    SignCountMismatch {
        row_length: usize,
        sign_count: usize,
    },
    #[error("{row_length} values do not split into power-of-two rotation blocks of {block_size}")]
    UnevenRotationBlocks {
        row_length: usize,
        block_size: usize,
    },
}

/// The fp16 token meaning the first layer reads, from the lexicon's stored row.
pub fn token_meaning(
    stored_row: &[f32],
    signs: &[f32],
    block_size: usize,
) -> Result<Vec<u16>, TokenEmbeddingError> {
    if signs.len() != stored_row.len() {
        return Err(TokenEmbeddingError::SignCountMismatch {
            row_length: stored_row.len(),
            sign_count: signs.len(),
        });
    }
    if !block_size.is_power_of_two() || !stored_row.len().is_multiple_of(block_size) {
        return Err(TokenEmbeddingError::UnevenRotationBlocks {
            row_length: stored_row.len(),
            block_size,
        });
    }
    let normalizer = 1.0 / (block_size as f32).sqrt();
    let mut meaning = stored_row.to_vec();
    for block_values in meaning.chunks_exact_mut(block_size) {
        walsh_hadamard_in_place(block_values);
    }
    for (meaning_value, sign) in meaning.iter_mut().zip(signs) {
        *meaning_value *= normalizer * sign;
    }
    Ok(f32_slice_to_f16_bits(&meaning))
}

#[cfg(test)]
#[path = "token_embedding_tests.rs"]
mod tests;
