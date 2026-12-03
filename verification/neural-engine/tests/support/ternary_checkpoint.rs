//! Reads the weights of a folded ternary (Prism) checkpoint straight from its
//! safetensors file, so the journeys measure real weights instead of a
//! synthetic stand-in: their value distribution decides whether shared lookup
//! tables hold them. The 27B journeys read one MLP; the Bonsai 2B layer
//! journeys of issue #2900 read every tensor of a decoder layer.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

use neural_engine::weights::half_precision::{
    f16_bits_slice_to_f32, f16_bits_to_f32, f32_to_f16_bits,
};
use serde_json::Value;
use test_harness::test_run::TestRunContext;

const WEIGHTS_FILE_NAME: &str = "model.safetensors";
const LAYER_TENSOR_PREFIX: &str = "language_model.model.layers";
const SAFETENSORS_LENGTH_PREFIX_BYTES: u64 = 8;
const CODE_BITS: usize = 2;
const CODE_MASK: u32 = 0b11;
const CODES_PER_PACKED_WORD: usize = 32 / CODE_BITS;
pub(crate) const BLOCK_INPUT_COLUMNS: usize = 128;

/// One packed projection, `[rows][input channels]`, as the checkpoint stores it.
pub(crate) struct TernaryProjection {
    pub(crate) row_count: usize,
    pub(crate) input_channels: usize,
    pub(crate) packed_codes: Vec<u32>,
    pub(crate) fp16_scales: Vec<u16>,
    pub(crate) fp16_biases: Vec<u16>,
    pub(crate) signs: Vec<f32>,
}

impl TernaryProjection {
    pub(crate) fn blocks_per_row(&self) -> usize {
        self.input_channels / BLOCK_INPUT_COLUMNS
    }

    pub(crate) fn packed_words_per_row(&self) -> usize {
        self.input_channels / CODES_PER_PACKED_WORD
    }

    /// `fp16(scale · code + bias)`, row-major.
    pub(crate) fn fp16_weights(&self) -> Vec<u16> {
        self.fp16_weights_of_rows(0, self.row_count)
    }

    /// The same for `row_count` rows from `first_row`, so a table too large
    /// to hold dense (the lexicon) can be decoded a slice at a time.
    pub(crate) fn fp16_weights_of_rows(&self, first_row: usize, row_count: usize) -> Vec<u16> {
        let blocks_per_row = self.blocks_per_row();
        let words_per_row = self.packed_words_per_row();
        let mut fp16_weights = Vec::with_capacity(row_count * self.input_channels);
        for row_index in first_row..first_row + row_count {
            for input_channel in 0..self.input_channels {
                let word = self.packed_codes
                    [row_index * words_per_row + input_channel / CODES_PER_PACKED_WORD];
                let code =
                    (word >> (CODE_BITS * (input_channel % CODES_PER_PACKED_WORD))) & CODE_MASK;
                let block_index = row_index * blocks_per_row + input_channel / BLOCK_INPUT_COLUMNS;
                let scale = f16_bits_to_f32(self.fp16_scales[block_index]);
                let bias = f16_bits_to_f32(self.fp16_biases[block_index]);
                fp16_weights.push(f32_to_f16_bits(scale * code as f32 + bias));
            }
        }
        fp16_weights
    }
}

/// One MLP layer: the gate, up, and down projections.
pub(crate) struct TernaryMlpLayer {
    pub(crate) gate: TernaryProjection,
    pub(crate) up: TernaryProjection,
    pub(crate) down: TernaryProjection,
}

/// The checkpoint's weights file with its parsed header.
pub(crate) struct TernaryCheckpoint {
    weights_file: File,
    tensor_data_start: u64,
    header: Value,
}

impl TernaryCheckpoint {
    /// Opens the checkpoint named by `model_directory` in the configuration
    /// passed to `cargo xtask test-run`, so no machine's `huggingface_hub_cache` layout is assumed.
    pub(crate) fn open() -> Self {
        let weights_path = TestRunContext::current()
            .required_model_directory()
            .join(WEIGHTS_FILE_NAME);
        let mut weights_file =
            File::open(&weights_path).expect("the selected checkpoint must hold its weights file");
        let mut length_prefix = [0_u8; SAFETENSORS_LENGTH_PREFIX_BYTES as usize];
        weights_file
            .read_exact(&mut length_prefix)
            .expect("the safetensors length prefix reads");
        let header_byte_count = u64::from_le_bytes(length_prefix);
        let mut header_bytes = vec![0_u8; header_byte_count as usize];
        weights_file
            .read_exact(&mut header_bytes)
            .expect("the safetensors header reads");
        Self {
            weights_file,
            tensor_data_start: SAFETENSORS_LENGTH_PREFIX_BYTES + header_byte_count,
            header: serde_json::from_slice(&header_bytes).expect("the header is JSON"),
        }
    }

    pub(crate) fn mlp_layer(&mut self, layer_index: usize) -> TernaryMlpLayer {
        TernaryMlpLayer {
            gate: self.projection(layer_index, "mlp.gate_proj"),
            up: self.projection(layer_index, "mlp.up_proj"),
            down: self.projection(layer_index, "mlp.down_proj"),
        }
    }

    /// The packed projection at `module_path` of layer `layer_index`, such as
    /// `linear_attn.in_proj_qkv`.
    pub(crate) fn projection(
        &mut self,
        layer_index: usize,
        module_path: &str,
    ) -> TernaryProjection {
        self.projection_named(&format!(
            "{LAYER_TENSOR_PREFIX}.{layer_index}.{module_path}"
        ))
    }

    /// The packed projection whose tensors start with `prefix`.
    pub(crate) fn projection_named(&mut self, prefix: &str) -> TernaryProjection {
        let (packed_bytes, packed_shape) = self.tensor_bytes(&format!("{prefix}.weight"));
        let (scale_bytes, _) = self.tensor_bytes(&format!("{prefix}.scales"));
        let (bias_bytes, _) = self.tensor_bytes(&format!("{prefix}.biases"));
        let (sign_bytes, sign_shape) = self.tensor_bytes(&format!("{prefix}.signs"));
        TernaryProjection {
            row_count: packed_shape[0],
            input_channels: sign_shape[0],
            packed_codes: little_endian_u32s(&packed_bytes),
            fp16_scales: little_endian_u16s(&scale_bytes),
            fp16_biases: little_endian_u16s(&bias_bytes),
            signs: little_endian_f32s(&sign_bytes),
        }
    }

    /// The unquantized tensor `tensor_path` of layer `layer_index` as f32,
    /// such as `linear_attn.A_log`, whatever float type the file stores.
    pub(crate) fn layer_values(&mut self, layer_index: usize, tensor_path: &str) -> Vec<f32> {
        self.tensor_values(&format!(
            "{LAYER_TENSOR_PREFIX}.{layer_index}.{tensor_path}"
        ))
    }

    /// The unquantized tensor `tensor_name` as f32.
    pub(crate) fn tensor_values(&mut self, tensor_name: &str) -> Vec<f32> {
        let stored_type = self.header[tensor_name]["dtype"]
            .as_str()
            .expect("the tensor names its type")
            .to_owned();
        let (tensor_bytes, _) = self.tensor_bytes(tensor_name);
        match stored_type.as_str() {
            "F32" => little_endian_f32s(&tensor_bytes),
            "F16" => f16_bits_slice_to_f32(&little_endian_u16s(&tensor_bytes)),
            "BF16" => bfloat16_values(&little_endian_u16s(&tensor_bytes)),
            other => panic!("{tensor_name} is stored as {other}, which the reader does not decode"),
        }
    }

    fn tensor_bytes(&mut self, tensor_name: &str) -> (Vec<u8>, Vec<usize>) {
        let description = &self.header[tensor_name];
        let start_offset = description["data_offsets"][0]
            .as_u64()
            .expect("the tensor has a start offset");
        let end_offset = description["data_offsets"][1]
            .as_u64()
            .expect("the tensor has an end offset");
        let mut shape = Vec::new();
        for dimension in description["shape"]
            .as_array()
            .expect("the tensor has a shape")
        {
            shape.push(dimension.as_u64().expect("a dimension is a number") as usize);
        }
        let mut tensor_bytes = vec![0_u8; (end_offset - start_offset) as usize];
        self.weights_file
            .seek(SeekFrom::Start(self.tensor_data_start + start_offset))
            .expect("the tensor offset is seekable");
        self.weights_file
            .read_exact(&mut tensor_bytes)
            .expect("the tensor reads");
        (tensor_bytes, shape)
    }
}

fn little_endian_u32s(tensor_bytes: &[u8]) -> Vec<u32> {
    let (word_arrays, _) = tensor_bytes.as_chunks::<4>();
    let mut decoded_words = Vec::with_capacity(word_arrays.len());
    for word_bytes in word_arrays {
        decoded_words.push(u32::from_le_bytes(*word_bytes));
    }
    decoded_words
}

fn little_endian_u16s(tensor_bytes: &[u8]) -> Vec<u16> {
    let (value_arrays, _) = tensor_bytes.as_chunks::<2>();
    let mut decoded_values = Vec::with_capacity(value_arrays.len());
    for value_bytes in value_arrays {
        decoded_values.push(u16::from_le_bytes(*value_bytes));
    }
    decoded_values
}

/// A bfloat16 is the top half of an f32.
fn bfloat16_values(bfloat16_bits: &[u16]) -> Vec<f32> {
    let mut decoded_values = Vec::with_capacity(bfloat16_bits.len());
    for bits in bfloat16_bits {
        decoded_values.push(f32::from_bits(u32::from(*bits) << 16));
    }
    decoded_values
}

fn little_endian_f32s(tensor_bytes: &[u8]) -> Vec<f32> {
    let mut decoded_values = Vec::with_capacity(tensor_bytes.len() / 4);
    for word in little_endian_u32s(tensor_bytes) {
        decoded_values.push(f32::from_bits(word));
    }
    decoded_values
}

#[cfg(test)]
#[path = "ternary_checkpoint_tests.rs"]
mod tests;
