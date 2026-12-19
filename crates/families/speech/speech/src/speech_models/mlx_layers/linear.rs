//! A linear layer: `x @ W^T`, plus a bias when the checkpoint has one.

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;

use crate::speech_models::checkpoint_tensors::CheckpointTensors;
use crate::speech_models::speech_model_error::SpeechModelError;

pub struct Linear {
    /// `[in, out]`, transposed once at load so the forward pass is one product.
    transposed_weight: MlxArray,
    bias: Option<MlxArray>,
}

impl Linear {
    pub fn load(
        checkpoint: &CheckpointTensors<'_>,
        prefix: &str,
    ) -> Result<Self, SpeechModelError> {
        let weight = checkpoint.tensor(&format!("{prefix}.weight"))?;
        let transposed_weight = checkpoint.runtime.transpose_axes(&weight, &[1, 0])?;
        // Evaluate immediately so the lazy transpose does not pin the original
        // un-transposed weight tensor in MLX memory until the first forward pass.
        checkpoint.runtime.evaluate_arrays(&[&transposed_weight])?;
        Ok(Self {
            transposed_weight,
            bias: checkpoint.optional_tensor(&format!("{prefix}.bias"))?,
        })
    }

    pub fn forward(
        &self,
        runtime: &MlxRuntime,
        input: &MlxArray,
    ) -> Result<MlxArray, SpeechModelError> {
        let projected = runtime.matmul(input, &self.transposed_weight)?;
        match &self.bias {
            Some(bias) => Ok(runtime.add(&projected, bias)?),
            None => Ok(projected),
        }
    }
}
