//! Binary storage and pure-CPU 8-bit group-64 affine quantization for DFlash2
//! candidate-selector codebooks (`selector_codebooks.bin`, issue #3506).
//!
//! Stores both `predecessor_codebook` and `successor_codebook` (`[vocab, rank]`)
//! in the exact `u32`-packed group-64 layout consumed by
//! `engine_core::speculative_decoding::dflash_drafter::HostQ8Codebook`, cutting
//! codebook storage from ~254 MB (BF16) to ~135 MB with zero GPU memory.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use thiserror::Error;

use crate::documents::dflash_drafter::drafter_weights::slice_min_max;
use crate::weights::half_precision::{f16_bits_to_f32, f32_to_f16_bits};

const CODEBOOK_FILE_MAGIC: &[u8; 8] = b"ASQ8CB01";
const HEADER_BYTE_LEN: usize = 32;
pub const SELECTOR_CODEBOOK_Q8_GROUP_SIZE: usize = 64;
const SMALLEST_NORMAL_FP16: f32 = 6.103_515_6e-5;
const Q8_MAX_CODE: f32 = 255.0;

/// Quantized 8-bit group-64 affine codebook in compact disk/host parts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantizedQ8CodebookParts {
    pub vocabulary_size: usize,
    pub rank: usize,
    pub packed_words: Vec<u32>,
    pub scales_fp16: Vec<u16>,
    pub biases_fp16: Vec<u16>,
}

/// Pair of candidate-selector codebooks loaded from `selector_codebooks.bin`.
#[derive(Clone, Debug, PartialEq)]
pub struct LoadedSelectorCodebooks {
    pub vocabulary_size: usize,
    pub rank: usize,
    pub predecessor_words: Vec<u32>,
    pub predecessor_scales_f32: Vec<f32>,
    pub predecessor_biases_f32: Vec<f32>,
    pub successor_words: Vec<u32>,
    pub successor_scales_f32: Vec<f32>,
    pub successor_biases_f32: Vec<f32>,
}

#[derive(Debug, Error)]
pub enum SelectorCodebookFileError {
    #[error("invalid codebook shape: vocab={vocabulary_size}, rank={rank}")]
    InvalidShape { vocabulary_size: usize, rank: usize },
    #[error("codebook row-major length {actual} does not match expected {expected}")]
    LengthMismatch { expected: usize, actual: usize },
    #[error("predecessor and successor codebooks have mismatched dimensions")]
    PairShapeMismatch,
    #[error("invalid selector_codebooks.bin header or magic")]
    InvalidHeader,
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

/// Quantizes a row-major `[vocabulary_size, rank]` f32 codebook into 8-bit
/// group-64 affine packing matching MLX `quantize_affine(..., 64, 8)`.
pub fn quantize_f32_codebook_to_q8(
    row_major_f32: &[f32],
    vocabulary_size: usize,
    rank: usize,
) -> Result<QuantizedQ8CodebookParts, SelectorCodebookFileError> {
    validate_codebook_shape(vocabulary_size, rank)?;
    let expected_elements =
        vocabulary_size
            .checked_mul(rank)
            .ok_or(SelectorCodebookFileError::InvalidShape {
                vocabulary_size,
                rank,
            })?;
    if row_major_f32.len() != expected_elements {
        return Err(SelectorCodebookFileError::LengthMismatch {
            expected: expected_elements,
            actual: row_major_f32.len(),
        });
    }
    let words_per_row = rank / 4;
    let groups_per_row = rank / SELECTOR_CODEBOOK_Q8_GROUP_SIZE;
    let mut packed_words = Vec::with_capacity(vocabulary_size * words_per_row);
    let mut scales_fp16 = Vec::with_capacity(vocabulary_size * groups_per_row);
    let mut biases_fp16 = Vec::with_capacity(vocabulary_size * groups_per_row);

    for group_values in row_major_f32
        .as_chunks::<SELECTOR_CODEBOOK_Q8_GROUP_SIZE>()
        .0
    {
        let (min_val, max_val) = slice_min_max(group_values);
        let raw_scale = ((max_val - min_val) / Q8_MAX_CODE).max(SMALLEST_NORMAL_FP16);
        let scale_bits = f32_to_f16_bits(raw_scale);
        let bias_bits = f32_to_f16_bits(min_val);
        let scale = f16_bits_to_f32(scale_bits);
        let bias = f16_bits_to_f32(bias_bits);
        scales_fp16.push(scale_bits);
        biases_fp16.push(bias_bits);
        for quad in group_values.as_chunks::<4>().0 {
            let q0 = quantize_q8_scalar(quad[0], scale, bias);
            let q1 = quantize_q8_scalar(quad[1], scale, bias);
            let q2 = quantize_q8_scalar(quad[2], scale, bias);
            let q3 = quantize_q8_scalar(quad[3], scale, bias);
            packed_words.push(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
        }
    }
    Ok(QuantizedQ8CodebookParts {
        vocabulary_size,
        rank,
        packed_words,
        scales_fp16,
        biases_fp16,
    })
}

/// Writes both quantized codebooks into `path` (`selector_codebooks.bin`).
pub fn write_selector_codebooks_file(
    path: &Path,
    predecessor: &QuantizedQ8CodebookParts,
    successor: &QuantizedQ8CodebookParts,
) -> Result<(), SelectorCodebookFileError> {
    validate_codebook_shape(predecessor.vocabulary_size, predecessor.rank)?;
    if predecessor.vocabulary_size != successor.vocabulary_size
        || predecessor.rank != successor.rank
    {
        return Err(SelectorCodebookFileError::PairShapeMismatch);
    }
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    let mut header = [0_u8; HEADER_BYTE_LEN];
    header[0..8].copy_from_slice(CODEBOOK_FILE_MAGIC);
    header[8..12].copy_from_slice(&(predecessor.vocabulary_size as u32).to_le_bytes());
    header[12..16].copy_from_slice(&(predecessor.rank as u32).to_le_bytes());
    header[16..20].copy_from_slice(&(SELECTOR_CODEBOOK_Q8_GROUP_SIZE as u32).to_le_bytes());
    writer.write_all(&header)?;
    write_single_codebook(&mut writer, predecessor)?;
    write_single_codebook(&mut writer, successor)?;
    writer.flush()?;
    Ok(())
}

/// Reads `selector_codebooks.bin` into host vectors ready for `HostQ8Codebook::from_parts`.
pub fn read_selector_codebooks_file(
    path: &Path,
) -> Result<LoadedSelectorCodebooks, SelectorCodebookFileError> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    let mut header = [0_u8; HEADER_BYTE_LEN];
    reader.read_exact(&mut header)?;
    if &header[0..8] != CODEBOOK_FILE_MAGIC {
        return Err(SelectorCodebookFileError::InvalidHeader);
    }
    let vocabulary_size = u32::from_le_bytes(header[8..12].try_into().unwrap()) as usize;
    let rank = u32::from_le_bytes(header[12..16].try_into().unwrap()) as usize;
    let group_size = u32::from_le_bytes(header[16..20].try_into().unwrap()) as usize;
    if group_size != SELECTOR_CODEBOOK_Q8_GROUP_SIZE {
        return Err(SelectorCodebookFileError::InvalidHeader);
    }
    validate_codebook_shape(vocabulary_size, rank)?;
    let word_count = vocabulary_size * (rank / 4);
    let group_count = vocabulary_size * (rank / SELECTOR_CODEBOOK_Q8_GROUP_SIZE);
    let predecessor = read_single_codebook(&mut reader, word_count, group_count)?;
    let successor = read_single_codebook(&mut reader, word_count, group_count)?;
    Ok(LoadedSelectorCodebooks {
        vocabulary_size,
        rank,
        predecessor_words: predecessor.words,
        predecessor_scales_f32: predecessor.scales,
        predecessor_biases_f32: predecessor.biases,
        successor_words: successor.words,
        successor_scales_f32: successor.scales,
        successor_biases_f32: successor.biases,
    })
}

fn validate_codebook_shape(
    vocabulary_size: usize,
    rank: usize,
) -> Result<(), SelectorCodebookFileError> {
    if vocabulary_size == 0 || rank == 0 || !rank.is_multiple_of(SELECTOR_CODEBOOK_Q8_GROUP_SIZE) {
        return Err(SelectorCodebookFileError::InvalidShape {
            vocabulary_size,
            rank,
        });
    }
    Ok(())
}

fn quantize_q8_scalar(value: f32, scale: f32, bias: f32) -> u32 {
    ((value - bias) / scale).round().clamp(0.0, Q8_MAX_CODE) as u32
}

fn write_single_codebook(
    writer: &mut impl Write,
    parts: &QuantizedQ8CodebookParts,
) -> Result<(), std::io::Error> {
    for &word in &parts.packed_words {
        writer.write_all(&word.to_le_bytes())?;
    }
    for &scale in &parts.scales_fp16 {
        writer.write_all(&scale.to_le_bytes())?;
    }
    for &bias in &parts.biases_fp16 {
        writer.write_all(&bias.to_le_bytes())?;
    }
    Ok(())
}

struct DecodedSingleCodebook {
    words: Vec<u32>,
    scales: Vec<f32>,
    biases: Vec<f32>,
}

fn read_single_codebook(
    reader: &mut impl Read,
    word_count: usize,
    group_count: usize,
) -> Result<DecodedSingleCodebook, std::io::Error> {
    let mut word_bytes = vec![0_u8; word_count * 4];
    reader.read_exact(&mut word_bytes)?;
    let words = word_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&chunk| u32::from_le_bytes(chunk))
        .collect();
    let scales = read_fp16_as_f32(reader, group_count)?;
    let biases = read_fp16_as_f32(reader, group_count)?;
    Ok(DecodedSingleCodebook {
        words,
        scales,
        biases,
    })
}

fn read_fp16_as_f32(reader: &mut impl Read, count: usize) -> Result<Vec<f32>, std::io::Error> {
    let mut raw_bytes = vec![0_u8; count * 2];
    reader.read_exact(&mut raw_bytes)?;
    Ok(raw_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&chunk| f16_bits_to_f32(u16::from_le_bytes(chunk)))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn should_round_trip_q8_selector_codebooks_and_reject_invalid_inputs() {
        let vocab = 16;
        let rank = 128;
        let pred_f32: Vec<f32> = (0..(vocab * rank))
            .map(|i| ((i % 37) as f32 - 18.0) * 0.05)
            .collect();
        let succ_f32: Vec<f32> = (0..(vocab * rank))
            .map(|i| ((i % 29) as f32 - 14.0) * 0.04)
            .collect();

        // Negative cases: bad shape, bad length, pair mismatch, bad magic.
        assert!(quantize_f32_codebook_to_q8(&pred_f32, 0, rank).is_err());
        assert!(quantize_f32_codebook_to_q8(&pred_f32, vocab, 60).is_err());
        assert!(quantize_f32_codebook_to_q8(&pred_f32[..10], vocab, rank).is_err());

        let pred_q8 = quantize_f32_codebook_to_q8(&pred_f32, vocab, rank).expect("pred q8");
        let succ_q8 = quantize_f32_codebook_to_q8(&succ_f32, vocab, rank).expect("succ q8");
        let temp = tempfile::tempdir().expect("tempdir");
        let file_path = temp.path().join("selector_codebooks.bin");
        write_selector_codebooks_file(&file_path, &pred_q8, &succ_q8).expect("write");
        let loaded = read_selector_codebooks_file(&file_path).expect("read");
        assert_eq!(loaded.vocabulary_size, vocab);
        assert_eq!(loaded.rank, rank);
        assert_eq!(loaded.predecessor_words, pred_q8.packed_words);
        assert_eq!(loaded.successor_words, succ_q8.packed_words);

        // Positive accuracy check: dequantized values match original within Q8 tolerance.
        let mut max_err = 0.0_f32;
        for row in 0..vocab {
            for col in 0..rank {
                let word = loaded.predecessor_words[row * (rank / 4) + (col / 4)];
                let code = ((word >> ((col % 4) * 8)) & 0xFF) as f32;
                let group = row * (rank / 64) + (col / 64);
                let reconstructed = code * loaded.predecessor_scales_f32[group]
                    + loaded.predecessor_biases_f32[group];
                max_err = max_err.max((reconstructed - pred_f32[row * rank + col]).abs());
            }
        }
        assert!(max_err < 0.015, "q8 reconstruction max_err={max_err}");

        // Negative: corrupted magic fails cleanly.
        let bad_path = temp.path().join("bad.bin");
        std::fs::write(&bad_path, vec![0_u8; 64]).expect("write bad");
        assert!(read_selector_codebooks_file(&bad_path).is_err());
    }
}
