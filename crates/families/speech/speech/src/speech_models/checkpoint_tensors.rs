//! Reading a speech checkpoint's files and tensors.
//!
//! Every tensor is cast to float32 and evaluated as it is read. The speech
//! models are small (tens of millions of parameters), so float32 costs little
//! memory, and their audio paths are sensitive to the rounding bfloat16
//! activations would add; a checkpoint published in bfloat16 would otherwise
//! silently run parts of the model at lower precision. Evaluating at load also
//! means a forward pass never re-reads or re-casts a weight.

use std::fs::File;
use std::io::Read as _;
use std::path::Path;

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxSafetensors};

use super::speech_model_error::SpeechModelError;

const FLOAT32_BYTES_PER_ELEMENT: u64 = 4;
const MAXIMUM_SAFETENSORS_HEADER_BYTES: usize = 64 * 1024 * 1024;

/// One loaded safetensors file and the runtime that reads it.
pub struct CheckpointTensors<'checkpoint> {
    pub runtime: &'checkpoint MlxRuntime,
    pub tensors: &'checkpoint MlxSafetensors,
}

impl CheckpointTensors<'_> {
    /// The named tensor as float32, or an artifact error naming it.
    pub fn tensor(&self, tensor_name: &str) -> Result<MlxArray, SpeechModelError> {
        let stored_tensor = self.tensors.tensor(tensor_name).map_err(|missing| {
            SpeechModelError::Artifact(format!("tensor {tensor_name}: {missing}"))
        })?;
        let float_tensor = self.runtime.astype(&stored_tensor, MlxDtype::Float32)?;
        self.runtime.evaluate_arrays(&[&float_tensor])?;
        Ok(float_tensor)
    }

    /// The named tensor when the checkpoint has it, such as an optional bias.
    pub fn optional_tensor(&self, tensor_name: &str) -> Result<Option<MlxArray>, SpeechModelError> {
        if self.tensors.tensor(tensor_name).is_err() {
            return Ok(None);
        }
        self.tensor(tensor_name).map(Some)
    }
}

/// Opens one safetensors file of a checkpoint. The returned map keeps no
/// file handle the arrays need: each array holds its reader alive itself.
pub fn load_safetensors_file(
    runtime: &MlxRuntime,
    safetensors_path: &Path,
) -> Result<MlxSafetensors, SpeechModelError> {
    let safetensors_file = File::open(safetensors_path).map_err(|open_error| {
        SpeechModelError::Artifact(format!("{}: {open_error}", safetensors_path.display()))
    })?;
    Ok(runtime.load_safetensors(safetensors_file, None)?)
}

/// A weight file's size, which a memory report counts as resident weights;
/// zero when it cannot be read, since loading would already have failed.
pub fn weights_file_bytes(weights_path: &Path) -> u64 {
    std::fs::metadata(weights_path).map_or(0, |weights_metadata| weights_metadata.len())
}

/// Computes the actual Float32 resident weight footprint from a safetensors
/// header because [`CheckpointTensors`] promotes FP16/BF16 tensors to Float32
/// at load time. Falls back to file size if the header cannot be parsed.
pub fn float32_resident_weight_bytes(weights_path: &Path) -> u64 {
    parse_safetensors_float32_bytes(weights_path)
        .unwrap_or_else(|| weights_file_bytes(weights_path))
}

fn parse_safetensors_float32_bytes(weights_path: &Path) -> Option<u64> {
    let mut weights_file = File::open(weights_path).ok()?;
    let mut header_length_bytes = [0u8; 8];
    weights_file.read_exact(&mut header_length_bytes).ok()?;
    let header_length = usize::try_from(u64::from_le_bytes(header_length_bytes)).ok()?;
    if header_length == 0 || header_length > MAXIMUM_SAFETENSORS_HEADER_BYTES {
        return None;
    }
    let mut header_bytes = vec![0u8; header_length];
    weights_file.read_exact(&mut header_bytes).ok()?;
    let header_document: serde_json::Value = serde_json::from_slice(&header_bytes).ok()?;
    let tensor_entries = header_document.as_object()?;
    let mut total_bytes = 0u64;
    for (tensor_name, descriptor) in tensor_entries {
        if tensor_name == "__metadata__" {
            continue;
        }
        let shape = descriptor.get("shape")?.as_array()?;
        let mut element_count = 1u64;
        for dimension in shape {
            element_count = element_count.saturating_mul(dimension.as_u64()?);
        }
        total_bytes =
            total_bytes.saturating_add(element_count.saturating_mul(FLOAT32_BYTES_PER_ELEMENT));
    }
    Some(total_bytes)
}

/// Reads a text artifact such as `config.json`.
pub fn read_text_artifact(artifact_path: &Path) -> Result<String, SpeechModelError> {
    std::fs::read_to_string(artifact_path).map_err(|read_error| {
        SpeechModelError::Artifact(format!("{}: {read_error}", artifact_path.display()))
    })
}

#[cfg(test)]
#[path = "checkpoint_tensors_tests.rs"]
mod tests;
