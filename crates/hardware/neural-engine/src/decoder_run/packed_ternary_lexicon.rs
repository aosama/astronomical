//! Compact on-disk packed ternary token lexicon for pure Neural Engine models.
//!
//! Storing the 248,320 × 2,048 vocabulary table as packed 2-bit ternary codes
//! plus per-128-column fp16 affine scales/biases and per-channel Hadamard signs
//! keeps the embedding table to ~150 MiB instead of ~970 MiB dense fp16, while
//! decoding and rotating any token row on the CPU takes only a few microseconds.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use super::token_embedding::TokenEmbeddingError;
use crate::weights::half_precision::{f16_bits_to_f32, f32_to_f16_bits};
use crate::weights::walsh_hadamard::walsh_hadamard_in_place;

const FILE_MAGIC: &[u8; 12] = b"ASTRO_TERN_E";
const FILE_FORMAT_VERSION: u32 = 1;
const CODE_BITS: usize = 2;
const CODE_MASK: u32 = 0b11;
const CODES_PER_PACKED_WORD: usize = 32 / CODE_BITS;
const HEADER_BYTE_COUNT: usize = 12 + 4 * 5;
/// Covers 2B (2,048), 4B (2,560), and 9B (4,096) hidden dimensions on the stack
/// so hot-path token embedding lookups perform zero heap allocations.
const MAX_STACK_ROW_CHANNELS: usize = 4_096;

/// Why a packed ternary lexicon file could not be read, validated, or indexed.
#[derive(Debug, thiserror::Error)]
pub enum PackedTernaryLexiconError {
    #[error("failed to read or write packed ternary lexicon: {0}")]
    Io(#[from] std::io::Error),
    #[error("packed ternary lexicon file has an unrecognized header or format version")]
    InvalidHeader,
    #[error("packed ternary lexicon dimensions are invalid: {reason}")]
    InvalidDimensions { reason: &'static str },
    #[error(
        "packed ternary lexicon file size {actual_bytes} bytes does not match expected {expected_bytes} bytes"
    )]
    SizeMismatch {
        expected_bytes: usize,
        actual_bytes: usize,
    },
    #[error("token id {token_id} is out of range for vocabulary of size {vocabulary_size}")]
    TokenOutOfRange {
        token_id: u32,
        vocabulary_size: usize,
    },
    #[error(transparent)]
    Embedding(#[from] TokenEmbeddingError),
}

/// Dimensions describing a packed ternary lexicon table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedTernaryLexiconShape {
    pub row_count: usize,
    pub input_channels: usize,
    pub block_input_columns: usize,
    pub rotation_block_size: usize,
}

/// The packed ternary embedding table held in host memory for fast CPU token
/// lookups feeding the first Neural Engine decoder chunk.
#[derive(Clone, Debug, PartialEq)]
pub struct PackedTernaryLexicon {
    row_count: usize,
    input_channels: usize,
    block_input_columns: usize,
    rotation_block_size: usize,
    packed_codes: Vec<u32>,
    fp16_scales: Vec<u16>,
    fp16_biases: Vec<u16>,
    signs: Vec<f32>,
    /// Pre-multiplied `(1 / sqrt(rotation_block_size)) * sign` per channel so
    /// per-token Hadamard rotation avoids recomputing `normalizer * sign`.
    normalized_signs: Vec<f32>,
}

impl PackedTernaryLexicon {
    pub fn new(
        shape: PackedTernaryLexiconShape,
        packed_codes: Vec<u32>,
        fp16_scales: Vec<u16>,
        fp16_biases: Vec<u16>,
        signs: Vec<f32>,
    ) -> Result<Self, PackedTernaryLexiconError> {
        validate_dimensions(
            shape.row_count,
            shape.input_channels,
            shape.block_input_columns,
            shape.rotation_block_size,
        )?;
        let expected_words = shape.row_count * (shape.input_channels / CODES_PER_PACKED_WORD);
        let expected_blocks = shape.row_count * (shape.input_channels / shape.block_input_columns);
        if packed_codes.len() != expected_words
            || fp16_scales.len() != expected_blocks
            || fp16_biases.len() != expected_blocks
            || signs.len() != shape.input_channels
        {
            return Err(PackedTernaryLexiconError::InvalidDimensions {
                reason: "tensor element counts disagree with declared shape",
            });
        }
        let normalizer = 1.0 / (shape.rotation_block_size as f32).sqrt();
        let normalized_signs = signs.iter().map(|&sign| normalizer * sign).collect();
        Ok(Self {
            row_count: shape.row_count,
            input_channels: shape.input_channels,
            block_input_columns: shape.block_input_columns,
            rotation_block_size: shape.rotation_block_size,
            packed_codes,
            fp16_scales,
            fp16_biases,
            signs,
            normalized_signs,
        })
    }

    #[must_use]
    pub fn vocabulary_size(&self) -> usize {
        self.row_count
    }

    #[must_use]
    pub fn hidden_channels(&self) -> usize {
        self.input_channels
    }

    #[must_use]
    pub fn block_input_columns(&self) -> usize {
        self.block_input_columns
    }

    #[must_use]
    pub fn rotation_block_size(&self) -> usize {
        self.rotation_block_size
    }

    #[must_use]
    pub fn packed_codes(&self) -> &[u32] {
        &self.packed_codes
    }

    #[must_use]
    pub fn fp16_scales(&self) -> &[u16] {
        &self.fp16_scales
    }

    #[must_use]
    pub fn fp16_biases(&self) -> &[u16] {
        &self.fp16_biases
    }

    #[must_use]
    pub fn signs(&self) -> &[f32] {
        &self.signs
    }

    /// Writes this packed lexicon to `path` in a deterministic little-endian
    /// binary format.
    pub fn write_to_file(&self, path: &Path) -> Result<(), PackedTernaryLexiconError> {
        let mut writer = BufWriter::new(File::create(path)?);
        self.write_header(&mut writer)?;
        self.write_payload(&mut writer)?;
        writer.flush()?;
        Ok(())
    }

    fn write_header(&self, writer: &mut impl Write) -> Result<(), PackedTernaryLexiconError> {
        writer.write_all(FILE_MAGIC)?;
        write_u32_le(writer, FILE_FORMAT_VERSION)?;
        write_u32_le(writer, self.row_count as u32)?;
        write_u32_le(writer, self.input_channels as u32)?;
        write_u32_le(writer, self.block_input_columns as u32)?;
        write_u32_le(writer, self.rotation_block_size as u32)?;
        Ok(())
    }

    fn write_payload(&self, writer: &mut impl Write) -> Result<(), PackedTernaryLexiconError> {
        for &word in &self.packed_codes {
            writer.write_all(&word.to_le_bytes())?;
        }
        for &scale_bits in &self.fp16_scales {
            writer.write_all(&scale_bits.to_le_bytes())?;
        }
        for &bias_bits in &self.fp16_biases {
            writer.write_all(&bias_bits.to_le_bytes())?;
        }
        for &sign in &self.signs {
            writer.write_all(&sign.to_le_bytes())?;
        }
        Ok(())
    }

    /// Reads and validates a packed lexicon from `path`.
    pub fn read_from_file(path: &Path) -> Result<Self, PackedTernaryLexiconError> {
        let file = File::open(path)?;
        let file_bytes = file.metadata()?.len() as usize;
        if file_bytes < HEADER_BYTE_COUNT {
            return Err(PackedTernaryLexiconError::InvalidHeader);
        }
        let mut reader = BufReader::new(file);
        let shape = read_lexicon_header(&mut reader)?;
        let word_count = shape.row_count * (shape.input_channels / CODES_PER_PACKED_WORD);
        let block_count = shape.row_count * (shape.input_channels / shape.block_input_columns);
        let expected_bytes = HEADER_BYTE_COUNT
            + word_count * size_of::<u32>()
            + block_count * size_of::<u16>() * 2
            + shape.input_channels * size_of::<f32>();
        if file_bytes != expected_bytes {
            return Err(PackedTernaryLexiconError::SizeMismatch {
                expected_bytes,
                actual_bytes: file_bytes,
            });
        }
        let packed_codes = read_u32_vec(&mut reader, word_count)?;
        let fp16_scales = read_u16_vec(&mut reader, block_count)?;
        let fp16_biases = read_u16_vec(&mut reader, block_count)?;
        let signs = read_f32_vec(&mut reader, shape.input_channels)?;
        Self::new(shape, packed_codes, fp16_scales, fp16_biases, signs)
    }

    /// Decodes one token's `[hidden_channels]` fp16 embedding vector in the
    /// decoder layers' rotated basis.
    pub fn token_meaning(&self, token_id: u32) -> Result<Vec<u16>, PackedTernaryLexiconError> {
        let mut fp16_meaning = vec![0_u16; self.input_channels];
        self.write_channel_major_meanings(&[token_id], &mut fp16_meaning)?;
        Ok(fp16_meaning)
    }

    /// Decodes `token_ids` into channel-major `[hidden_channels][token_count]`
    /// fp16 values, reusing one stack buffer (up to 4,096 channels) so decode,
    /// prefill, and speculative verify perform zero per-token heap allocations.
    pub fn write_channel_major_meanings(
        &self,
        token_ids: &[u32],
        destination: &mut [u16],
    ) -> Result<(), PackedTernaryLexiconError> {
        let token_count = token_ids.len();
        assert_eq!(destination.len(), self.input_channels * token_count);
        if token_count == 0 {
            return Ok(());
        }
        let mut stack_row = [0.0_f32; MAX_STACK_ROW_CHANNELS];
        let mut heap_row = Vec::new();
        let row_scratch: &mut [f32] = if self.input_channels <= MAX_STACK_ROW_CHANNELS {
            &mut stack_row[..self.input_channels]
        } else {
            heap_row.resize(self.input_channels, 0.0);
            &mut heap_row
        };
        for (column_index, &token_id) in token_ids.iter().enumerate() {
            let row_index = token_id as usize;
            if row_index >= self.row_count {
                return Err(PackedTernaryLexiconError::TokenOutOfRange {
                    token_id,
                    vocabulary_size: self.row_count,
                });
            }
            self.decode_rotated_row_into_f32(row_index, row_scratch);
            for (channel_index, &rotated_value) in row_scratch.iter().enumerate() {
                destination[channel_index * token_count + column_index] =
                    f32_to_f16_bits(rotated_value);
            }
        }
        Ok(())
    }

    /// Unpacks 2-bit ternary codes block-by-block using a 4-entry affine lookup
    /// table per quantization group (converting `scale` and `bias` once per
    /// block instead of once per channel), then applies in-place Walsh-Hadamard
    /// rotation and pre-normalized signs.
    fn decode_rotated_row_into_f32(&self, row_index: usize, row_buffer: &mut [f32]) {
        let blocks_per_row = self.input_channels / self.block_input_columns;
        let words_per_row = self.input_channels / CODES_PER_PACKED_WORD;
        let word_row_start = row_index * words_per_row;
        let block_row_start = row_index * blocks_per_row;

        if self
            .block_input_columns
            .is_multiple_of(CODES_PER_PACKED_WORD)
        {
            let words_per_block = self.block_input_columns / CODES_PER_PACKED_WORD;
            for local_block in 0..blocks_per_row {
                let block_index = block_row_start + local_block;
                let scale = f16_bits_to_f32(self.fp16_scales[block_index]);
                let bias = f16_bits_to_f32(self.fp16_biases[block_index]);
                let affine_code_table = [
                    scale * 0.0 + bias,
                    scale * 1.0 + bias,
                    scale * 2.0 + bias,
                    scale * 3.0 + bias,
                ];
                let block_word_start = word_row_start + local_block * words_per_block;
                let block_channel_start = local_block * self.block_input_columns;
                for word_offset in 0..words_per_block {
                    let mut packed_word = self.packed_codes[block_word_start + word_offset];
                    let dst_word_slice = &mut row_buffer
                        [block_channel_start + word_offset * CODES_PER_PACKED_WORD..][..16];
                    for slot in dst_word_slice {
                        *slot = affine_code_table[(packed_word & CODE_MASK) as usize];
                        packed_word >>= CODE_BITS;
                    }
                }
            }
        } else {
            for channel_index in 0..self.input_channels {
                let word =
                    self.packed_codes[word_row_start + channel_index / CODES_PER_PACKED_WORD];
                let code =
                    (word >> (CODE_BITS * (channel_index % CODES_PER_PACKED_WORD))) & CODE_MASK;
                let block_index = block_row_start + channel_index / self.block_input_columns;
                let scale = f16_bits_to_f32(self.fp16_scales[block_index]);
                let bias = f16_bits_to_f32(self.fp16_biases[block_index]);
                row_buffer[channel_index] = scale * code as f32 + bias;
            }
        }

        for rotation_block in row_buffer.chunks_exact_mut(self.rotation_block_size) {
            walsh_hadamard_in_place(rotation_block);
        }
        for (channel_value, &normalized_sign) in row_buffer.iter_mut().zip(&self.normalized_signs) {
            *channel_value *= normalized_sign;
        }
    }
}

fn validate_dimensions(
    row_count: usize,
    input_channels: usize,
    block_input_columns: usize,
    rotation_block_size: usize,
) -> Result<(), PackedTernaryLexiconError> {
    if row_count == 0 || input_channels == 0 || block_input_columns == 0 {
        return Err(PackedTernaryLexiconError::InvalidDimensions {
            reason: "row count, channels, and block columns must be non-zero",
        });
    }
    if !input_channels.is_multiple_of(CODES_PER_PACKED_WORD)
        || !input_channels.is_multiple_of(block_input_columns)
    {
        return Err(PackedTernaryLexiconError::InvalidDimensions {
            reason: "input channels must divide evenly by 16 and by block columns",
        });
    }
    if !rotation_block_size.is_power_of_two() || !input_channels.is_multiple_of(rotation_block_size)
    {
        return Err(PackedTernaryLexiconError::InvalidDimensions {
            reason: "rotation block size must be a power of two dividing input channels",
        });
    }
    Ok(())
}

fn read_lexicon_header(
    reader: &mut impl Read,
) -> Result<PackedTernaryLexiconShape, PackedTernaryLexiconError> {
    let mut magic = [0_u8; 12];
    reader.read_exact(&mut magic)?;
    let version = read_u32_le(reader)?;
    if &magic != FILE_MAGIC || version != FILE_FORMAT_VERSION {
        return Err(PackedTernaryLexiconError::InvalidHeader);
    }
    let row_count = read_u32_le(reader)? as usize;
    let input_channels = read_u32_le(reader)? as usize;
    let block_input_columns = read_u32_le(reader)? as usize;
    let rotation_block_size = read_u32_le(reader)? as usize;
    validate_dimensions(
        row_count,
        input_channels,
        block_input_columns,
        rotation_block_size,
    )?;
    Ok(PackedTernaryLexiconShape {
        row_count,
        input_channels,
        block_input_columns,
        rotation_block_size,
    })
}

fn write_u32_le(writer: &mut impl Write, number: u32) -> std::io::Result<()> {
    writer.write_all(&number.to_le_bytes())
}

fn read_u32_le(reader: &mut impl Read) -> std::io::Result<u32> {
    let mut bytes = [0_u8; 4];
    reader.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u32_vec(reader: &mut impl Read, count: usize) -> std::io::Result<Vec<u32>> {
    let mut raw_bytes = vec![0_u8; count * size_of::<u32>()];
    reader.read_exact(&mut raw_bytes)?;
    let mut words = Vec::with_capacity(count);
    for &chunk in raw_bytes.as_chunks::<4>().0 {
        words.push(u32::from_le_bytes(chunk));
    }
    Ok(words)
}

fn read_u16_vec(reader: &mut impl Read, count: usize) -> std::io::Result<Vec<u16>> {
    let mut raw_bytes = vec![0_u8; count * size_of::<u16>()];
    reader.read_exact(&mut raw_bytes)?;
    let mut halves = Vec::with_capacity(count);
    for &chunk in raw_bytes.as_chunks::<2>().0 {
        halves.push(u16::from_le_bytes(chunk));
    }
    Ok(halves)
}

fn read_f32_vec(reader: &mut impl Read, count: usize) -> std::io::Result<Vec<f32>> {
    let mut raw_bytes = vec![0_u8; count * size_of::<f32>()];
    reader.read_exact(&mut raw_bytes)?;
    let mut floats = Vec::with_capacity(count);
    for &chunk in raw_bytes.as_chunks::<4>().0 {
        floats.push(f32::from_le_bytes(chunk));
    }
    Ok(floats)
}

#[cfg(test)]
#[path = "packed_ternary_lexicon_tests.rs"]
mod tests;
