//! Optional hybrid Metal GPU 2-bit ternary tied vocabulary LM head (issue #3481).
//!
//! Reuses the 2-bit packed ternary `PackedTernaryLexicon` weights already loaded
//! from `embed_tokens.bin` (~136 MiB for 248K × 2048) to execute:
//! ```text
//! logits = W · H_blocks(signs ⊙ rms_norm(final_hidden_states, final_norm_gain, eps))
//! ```
//! directly on Apple Silicon Metal GPU (~0.6–0.9 ms/tok) instead of streaming
//! ~508 MiB of 8-bit LUT weights through `output_head.mlmodelc` on ANE
//! (~5.5–6.0 ms/tok). Callers may switch dynamically back to `output_head.mlmodelc`
//! whenever pure-ANE mode is selected or the GPU is reserved by another workload.

// Invokes the native Objective-C Metal compute bridge through validated pointers.
#![allow(unsafe_code)]

use std::ffi::{CStr, CString, c_char, c_void};
use std::fs;
use std::path::Path;

use thiserror::Error;

use super::packed_ternary_lexicon::PackedTernaryLexicon;
use crate::weights::half_precision::f16_bits_to_f32;
use crate::weights::walsh_hadamard::walsh_hadamard_in_place;

const METAL_SHADER_SOURCE: &str = include_str!("../../native/metal_ternary_lm_head.metal");
const ERROR_BUFFER_CAPACITY: usize = 512;
const BLOB_METADATA_SENTINEL: u32 = 0xDEAD_BEEF;
const BLOB_DATA_TYPE_FLOAT16: u32 = 1;
const SIGN_MATCH_TOLERANCE: f32 = 1.0e-3;
const REQUIRED_BLOCK_ALIGNMENT_COLUMNS: usize = 64;

unsafe extern "C" {
    fn astronomical_metal_lm_head_create(
        shader_source: *const c_char,
        row_count: u32,
        hidden_channels: u32,
        block_input_columns: u32,
        packed_codes: *const u32,
        packed_word_count: u64,
        fp16_scales: *const u16,
        fp16_biases: *const u16,
        block_count: u64,
        error_message: *mut c_char,
        error_capacity: u32,
    ) -> *mut c_void;

    fn astronomical_metal_lm_head_run(
        handle: *mut c_void,
        rotated_hidden_pairs_f32: *const f32,
        hidden_channels: u32,
        quad_x_sums_f32: *const f32,
        quad_count: u32,
        error_message: *mut c_char,
        error_capacity: u32,
    ) -> i32;

    fn astronomical_metal_lm_head_logits_fp16(handle: *const c_void) -> *const u16;

    fn astronomical_metal_lm_head_release(handle: *mut c_void);
}

/// Why the hybrid Metal GPU 2-bit ternary LM head could not be created or run.
#[derive(Debug, Error)]
pub enum MetalTernaryLmHeadError {
    #[error("invalid Metal LM head configuration: {reason}")]
    InvalidConfiguration { reason: String },
    #[error("Metal LM head bridge failed: {reason}")]
    MetalBridge { reason: String },
    #[error("failed to read final_norm_gain from output_head.mlmodelc: {reason}")]
    FinalNormExtraction { reason: String },
}

/// GPU-accelerated tied vocabulary head backed by Metal shared unified memory.
pub struct MetalTernaryLmHead {
    handle: *mut c_void,
    vocabulary_size: usize,
    hidden_channels: usize,
    rotation_block_size: usize,
    rms_norm_epsilon: f32,
    final_norm_gain: Vec<f32>,
    hidden_signs: Vec<f32>,
    rotated_hidden_scratch: Vec<f32>,
    paired_hidden_scratch: Vec<f32>,
    quad_sums_scratch: Vec<f32>,
}

// The Metal handle owns an immutable weight buffer set, a private serial command
// queue, and dedicated input/output buffers accessed only under `&mut self`.
unsafe impl Send for MetalTernaryLmHead {}

impl Drop for MetalTernaryLmHead {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { astronomical_metal_lm_head_release(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

impl MetalTernaryLmHead {
    /// Compiles the Metal 2-bit ternary GEMV pipeline and uploads the packed
    /// lexicon weights into unified Metal shared memory.
    pub fn from_packed_lexicon(
        lexicon: &PackedTernaryLexicon,
        final_norm_gain: Vec<f32>,
        rms_norm_epsilon: f32,
    ) -> Result<Self, MetalTernaryLmHeadError> {
        validate_head_inputs(lexicon, &final_norm_gain, rms_norm_epsilon)?;
        let shader_cstring = CString::new(METAL_SHADER_SOURCE).map_err(|_| {
            MetalTernaryLmHeadError::MetalBridge {
                reason: "Metal shader source contains an interior NUL byte".to_owned(),
            }
        })?;
        let mut error_buffer = [0 as c_char; ERROR_BUFFER_CAPACITY];
        let handle = unsafe {
            astronomical_metal_lm_head_create(
                shader_cstring.as_ptr(),
                lexicon.vocabulary_size() as u32,
                lexicon.hidden_channels() as u32,
                lexicon.block_input_columns() as u32,
                lexicon.packed_codes().as_ptr(),
                lexicon.packed_codes().len() as u64,
                lexicon.fp16_scales().as_ptr(),
                lexicon.fp16_biases().as_ptr(),
                lexicon.fp16_scales().len() as u64,
                error_buffer.as_mut_ptr(),
                ERROR_BUFFER_CAPACITY as u32,
            )
        };
        if handle.is_null() {
            return Err(MetalTernaryLmHeadError::MetalBridge {
                reason: bridge_error_string(&error_buffer),
            });
        }
        Ok(Self {
            handle,
            vocabulary_size: lexicon.vocabulary_size(),
            hidden_channels: lexicon.hidden_channels(),
            rotation_block_size: lexicon.rotation_block_size(),
            rms_norm_epsilon,
            final_norm_gain,
            hidden_signs: lexicon.signs().to_vec(),
            rotated_hidden_scratch: vec![0.0_f32; lexicon.hidden_channels()],
            paired_hidden_scratch: vec![0.0_f32; lexicon.hidden_channels()],
            quad_sums_scratch: vec![0.0_f32; lexicon.hidden_channels() / 64],
        })
    }

    #[must_use]
    pub fn vocabulary_size(&self) -> usize {
        self.vocabulary_size
    }

    #[must_use]
    pub fn hidden_channels(&self) -> usize {
        self.hidden_channels
    }

    /// Applies final RMSNorm + Prism Hadamard rotation on CPU (~3 µs for 2,048
    /// channels) and dispatches the Metal 2-bit ternary GEMV over all vocabulary
    /// rows, returning a zero-copy view of the shared fp16 logits buffer.
    pub fn compute_logits_from_hidden_fp16(
        &mut self,
        hidden_fp16: &[u16],
    ) -> Result<&[u16], MetalTernaryLmHeadError> {
        if hidden_fp16.len() != self.hidden_channels {
            return Err(MetalTernaryLmHeadError::InvalidConfiguration {
                reason: format!(
                    "expected {} hidden fp16 elements, got {}",
                    self.hidden_channels,
                    hidden_fp16.len()
                ),
            });
        }
        prepare_rotated_normalized_hidden(
            hidden_fp16,
            &self.final_norm_gain,
            &self.hidden_signs,
            self.rms_norm_epsilon,
            self.rotation_block_size,
            &mut self.rotated_hidden_scratch,
        );
        pack_paired_hidden_and_quad_sums(
            &self.rotated_hidden_scratch,
            &mut self.paired_hidden_scratch,
            &mut self.quad_sums_scratch,
        );
        self.run_rotated_hidden_f32()
    }

    /// Returns the shared fp16 logits buffer populated by the most recent
    /// [`Self::compute_logits_from_hidden_fp16`] call.
    #[must_use]
    pub fn logits_fp16(&self) -> &[u16] {
        let logits_ptr = unsafe { astronomical_metal_lm_head_logits_fp16(self.handle) };
        if logits_ptr.is_null() {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(logits_ptr, self.vocabulary_size) }
    }

    fn run_rotated_hidden_f32(&mut self) -> Result<&[u16], MetalTernaryLmHeadError> {
        let mut error_buffer = [0 as c_char; ERROR_BUFFER_CAPACITY];
        let status = unsafe {
            astronomical_metal_lm_head_run(
                self.handle,
                self.paired_hidden_scratch.as_ptr(),
                self.hidden_channels as u32,
                self.quad_sums_scratch.as_ptr(),
                self.quad_sums_scratch.len() as u32,
                error_buffer.as_mut_ptr(),
                ERROR_BUFFER_CAPACITY as u32,
            )
        };
        if status != 0 {
            return Err(MetalTernaryLmHeadError::MetalBridge {
                reason: bridge_error_string(&error_buffer),
            });
        }
        Ok(self.logits_fp16())
    }
}

/// Applies `H_blocks · (signs ⊙ rms_norm(hidden_fp16, final_norm_gain, eps))`
/// in `f32`, matching [`crate::documents::vocabulary_head::vocabulary_head_graph`].
pub(crate) fn prepare_rotated_normalized_hidden(
    hidden_fp16: &[u16],
    final_norm_gain: &[f32],
    hidden_signs: &[f32],
    rms_norm_epsilon: f32,
    rotation_block_size: usize,
    output_rotated: &mut [f32],
) {
    let mut sum_of_squares = 0.0_f64;
    for (&bits, slot) in hidden_fp16.iter().zip(output_rotated.iter_mut()) {
        let val = f16_bits_to_f32(bits);
        *slot = val;
        sum_of_squares += f64::from(val) * f64::from(val);
    }
    let mean_square = sum_of_squares / hidden_fp16.len() as f64;
    let inv_rms = (1.0 / (mean_square + f64::from(rms_norm_epsilon)).sqrt()) as f32;
    for ((slot, &gain), &sign) in output_rotated
        .iter_mut()
        .zip(final_norm_gain.iter())
        .zip(hidden_signs.iter())
    {
        *slot *= inv_rms * gain * sign;
    }
    let normalizer = 1.0 / (rotation_block_size as f32).sqrt();
    for block in output_rotated.chunks_exact_mut(rotation_block_size) {
        walsh_hadamard_in_place(block);
        for value in block.iter_mut() {
            *value *= normalizer;
        }
    }
}

/// Interleaves each 16-element word as `(x[i], x[i+8])` for shift-free fp16
/// mantissa-injection unpacking on Metal GPU, and precomputes each 64-element
/// quad's sum once per token so the GPU skips repeating `sum_x` per vocab row.
fn pack_paired_hidden_and_quad_sums(
    rotated_hidden: &[f32],
    paired_output: &mut [f32],
    quad_sums: &mut [f32],
) {
    let (src_quads, _) = rotated_hidden.as_chunks::<64>();
    let (dst_quads, _) = paired_output.as_chunks_mut::<64>();
    for ((quad_src, quad_dst), quad_sum) in src_quads
        .iter()
        .zip(dst_quads.iter_mut())
        .zip(quad_sums.iter_mut())
    {
        let mut sum = 0.0_f32;
        let (src_words, _) = quad_src.as_chunks::<16>();
        let (dst_words, _) = quad_dst.as_chunks_mut::<16>();
        for (word_src, word_dst) in src_words.iter().zip(dst_words.iter_mut()) {
            for offset in 0..8 {
                let low_val = word_src[offset];
                let high_val = word_src[offset + 8];
                word_dst[offset * 2] = low_val;
                word_dst[offset * 2 + 1] = high_val;
                sum += low_val + high_val;
            }
        }
        *quad_sum = sum;
    }
}

/// Extracts `final_norm_gain` from an already-compiled `output_head.mlmodelc`
/// directory by reading the `[1, hidden_channels, 1, 1]` fp16 BLOBFILE constant
/// immediately preceding `hidden_signs` in `model.mil` and verifying the next
/// constant matches `expected_hidden_signs`.
pub fn read_final_norm_gain_from_output_head_modelc(
    output_head_modelc: &Path,
    expected_hidden_channels: usize,
    expected_hidden_signs: &[f32],
) -> Result<Vec<f32>, MetalTernaryLmHeadError> {
    if expected_hidden_signs.len() != expected_hidden_channels {
        return Err(MetalTernaryLmHeadError::FinalNormExtraction {
            reason: format!(
                "expected {} hidden signs, got {}",
                expected_hidden_channels,
                expected_hidden_signs.len()
            ),
        });
    }
    let mil_text = fs::read_to_string(output_head_modelc.join("model.mil")).map_err(|err| {
        MetalTernaryLmHeadError::FinalNormExtraction {
            reason: format!("could not read model.mil: {err}"),
        }
    })?;
    let weight_blob_bytes =
        fs::read(output_head_modelc.join("weights/weight.bin")).map_err(|err| {
            MetalTernaryLmHeadError::FinalNormExtraction {
                reason: format!("could not read weights/weight.bin: {err}"),
            }
        })?;
    let offsets = parse_hidden_channel_blob_offsets(&mil_text, expected_hidden_channels);
    for pair in offsets.windows(2) {
        let candidate_signs =
            read_fp16_blob_at_offset(&weight_blob_bytes, pair[1], expected_hidden_channels)?;
        if vectors_match_within(
            &candidate_signs,
            expected_hidden_signs,
            SIGN_MATCH_TOLERANCE,
        ) {
            return read_fp16_blob_at_offset(&weight_blob_bytes, pair[0], expected_hidden_channels);
        }
    }
    Err(MetalTernaryLmHeadError::FinalNormExtraction {
        reason: "could not locate verified final_norm_gain preceding hidden_signs in output_head.mlmodelc".to_owned(),
    })
}

fn validate_head_inputs(
    lexicon: &PackedTernaryLexicon,
    final_norm_gain: &[f32],
    rms_norm_epsilon: f32,
) -> Result<(), MetalTernaryLmHeadError> {
    let hidden = lexicon.hidden_channels();
    let block_cols = lexicon.block_input_columns();
    if final_norm_gain.len() != hidden {
        return Err(MetalTernaryLmHeadError::InvalidConfiguration {
            reason: format!(
                "final_norm_gain length {} does not match hidden_channels {hidden}",
                final_norm_gain.len()
            ),
        });
    }
    if !rms_norm_epsilon.is_finite() || rms_norm_epsilon <= 0.0 {
        return Err(MetalTernaryLmHeadError::InvalidConfiguration {
            reason: format!("rms_norm_epsilon must be finite and positive, got {rms_norm_epsilon}"),
        });
    }
    if !hidden.is_multiple_of(REQUIRED_BLOCK_ALIGNMENT_COLUMNS)
        || !block_cols.is_multiple_of(REQUIRED_BLOCK_ALIGNMENT_COLUMNS)
    {
        return Err(MetalTernaryLmHeadError::InvalidConfiguration {
            reason: format!(
                "hidden_channels ({hidden}) and block_input_columns ({block_cols}) must be multiples of {REQUIRED_BLOCK_ALIGNMENT_COLUMNS}"
            ),
        });
    }
    Ok(())
}

fn parse_hidden_channel_blob_offsets(mil_text: &str, hidden_channels: usize) -> Vec<usize> {
    let needle = format!(
        "tensor<fp16, [1, {hidden_channels}, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64("
    );
    let mut offsets = Vec::new();
    let mut cursor = mil_text;
    while let Some(found_index) = cursor.find(&needle) {
        let after_prefix = &cursor[found_index + needle.len()..];
        if let Some(close_index) = after_prefix.find(')')
            && let Ok(parsed_offset) = after_prefix[..close_index].parse::<usize>()
        {
            offsets.push(parsed_offset);
        }
        cursor = &cursor[found_index + needle.len()..];
    }
    offsets
}

fn read_fp16_blob_at_offset(
    blob_file_bytes: &[u8],
    metadata_offset: usize,
    expected_element_count: usize,
) -> Result<Vec<f32>, MetalTernaryLmHeadError> {
    if metadata_offset.saturating_add(64) > blob_file_bytes.len() {
        return Err(MetalTernaryLmHeadError::FinalNormExtraction {
            reason: format!("blob metadata offset {metadata_offset} out of bounds"),
        });
    }
    let sentinel = read_u32_le(blob_file_bytes, metadata_offset);
    let data_type = read_u32_le(blob_file_bytes, metadata_offset + 4);
    let byte_length = read_u64_le(blob_file_bytes, metadata_offset + 8) as usize;
    let data_offset = read_u64_le(blob_file_bytes, metadata_offset + 16) as usize;
    let expected_bytes = expected_element_count * 2;
    if sentinel != BLOB_METADATA_SENTINEL
        || data_type != BLOB_DATA_TYPE_FLOAT16
        || byte_length != expected_bytes
        || data_offset.saturating_add(expected_bytes) > blob_file_bytes.len()
    {
        return Err(MetalTernaryLmHeadError::FinalNormExtraction {
            reason: format!(
                "invalid fp16 blob header at offset {metadata_offset} (sentinel={sentinel:#x}, type={data_type}, bytes={byte_length})"
            ),
        });
    }
    let payload = &blob_file_bytes[data_offset..data_offset + expected_bytes];
    let mut values = Vec::with_capacity(expected_element_count);
    for &pair in payload.as_chunks::<2>().0 {
        values.push(f16_bits_to_f32(u16::from_le_bytes(pair)));
    }
    Ok(values)
}

fn vectors_match_within(left: &[f32], right: &[f32], tolerance: f32) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right.iter())
            .all(|(&a, &b)| (a - b).abs() <= tolerance)
}

fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("4 bytes"))
}

fn read_u64_le(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().expect("8 bytes"))
}

fn bridge_error_string(error_buffer: &[c_char]) -> String {
    unsafe { CStr::from_ptr(error_buffer.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

#[cfg(test)]
#[path = "metal_ternary_lm_head_tests.rs"]
mod tests;
