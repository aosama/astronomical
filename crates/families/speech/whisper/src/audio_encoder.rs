//! Whisper audio encoder on MLX: two 1D convolutions + sinusoidal positional
//! embeddings + pre-norm Transformer encoder stack.

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;
use speech::speech_models::checkpoint_tensors::CheckpointTensors;
use speech::speech_models::mlx_layers::convolution_weight_layout::{
    convolution_weight_for_mlx, pytorch_convolution_weight,
};
use speech::speech_models::mlx_layers::layer_norm::LayerNorm;
use speech::speech_models::speech_model_error::SpeechModelError;

use crate::configuration::WhisperConfiguration;
use crate::transformer_layers::{
    AttentionShape, WHISPER_LAYER_NORM_EPSILON, WhisperAttentionSublayer, WhisperFeedForward,
    project_heads,
};

struct WhisperConv1d {
    /// `[out, kernel, in]`, already transposed for MLX's channels-last conv1d.
    weight: MlxArray,
    bias: MlxArray,
    stride: i32,
    padding: i32,
}

impl WhisperConv1d {
    fn load(
        checkpoint: &CheckpointTensors<'_>,
        prefix: &str,
        stride: i32,
        padding: i32,
    ) -> Result<Self, SpeechModelError> {
        let pytorch_weight = pytorch_convolution_weight(checkpoint, prefix)?;
        Ok(Self {
            weight: convolution_weight_for_mlx(checkpoint.runtime, &pytorch_weight)?,
            bias: checkpoint.tensor(&format!("{prefix}.bias"))?,
            stride,
            padding,
        })
    }

    fn forward(
        &self,
        runtime: &MlxRuntime,
        input: &MlxArray,
    ) -> Result<MlxArray, SpeechModelError> {
        let batched = runtime.expand_dims(input, 0)?;
        let convolved = runtime.conv1d(&batched, &self.weight, self.stride, self.padding, 1, 1)?;
        let unbatched = runtime.squeeze_axis(&convolved, 0)?;
        Ok(runtime.add(&unbatched, &self.bias)?)
    }
}

struct WhisperEncoderLayer {
    self_attn: WhisperAttentionSublayer,
    ffn: WhisperFeedForward,
}

impl WhisperEncoderLayer {
    fn load(
        checkpoint: &CheckpointTensors<'_>,
        layer_index: usize,
    ) -> Result<Self, SpeechModelError> {
        let prefix = format!("model.encoder.layers.{layer_index}");
        Ok(Self {
            self_attn: WhisperAttentionSublayer::load(
                checkpoint,
                &format!("{prefix}.self_attn_layer_norm"),
                &format!("{prefix}.self_attn"),
            )?,
            ffn: WhisperFeedForward::load(checkpoint, &prefix)?,
        })
    }

    fn forward(
        &self,
        runtime: &MlxRuntime,
        hidden_states: &MlxArray,
        head_count: i32,
        head_width: i32,
    ) -> Result<MlxArray, SpeechModelError> {
        let shape = AttentionShape::of(hidden_states, head_count, head_width)?;
        let after_attn = self.self_attention(runtime, hidden_states, shape)?;
        self.ffn.forward(runtime, &after_attn)
    }

    fn self_attention(
        &self,
        runtime: &MlxRuntime,
        hidden_states: &MlxArray,
        shape: AttentionShape,
    ) -> Result<MlxArray, SpeechModelError> {
        let normed = self.self_attn.layer_norm.forward(runtime, hidden_states)?;
        let queries = project_heads(runtime, &self.self_attn.q_proj, &normed, shape)?;
        let keys = project_heads(runtime, &self.self_attn.k_proj, &normed, shape)?;
        let values = project_heads(runtime, &self.self_attn.v_proj, &normed, shape)?;
        let attended = runtime.scaled_dot_product_attention(
            &queries,
            &keys,
            &values,
            shape.attention_scale(),
        )?;
        self.self_attn
            .merge_and_add_residual(runtime, hidden_states, &attended, shape)
    }
}

pub struct WhisperAudioEncoder {
    conv1: WhisperConv1d,
    conv2: WhisperConv1d,
    embed_positions: MlxArray,
    layers: Vec<WhisperEncoderLayer>,
    layer_norm: LayerNorm,
    head_count: i32,
    head_width: i32,
}

impl WhisperAudioEncoder {
    pub fn load(
        checkpoint: &CheckpointTensors<'_>,
        config: &WhisperConfiguration,
    ) -> Result<Self, SpeechModelError> {
        let conv1 = WhisperConv1d::load(checkpoint, "model.encoder.conv1", 1, 1)?;
        let conv2 = WhisperConv1d::load(checkpoint, "model.encoder.conv2", 2, 1)?;
        let embed_positions = checkpoint.tensor("model.encoder.embed_positions.weight")?;
        let mut layers = Vec::with_capacity(config.encoder_layers);
        for layer_index in 0..config.encoder_layers {
            layers.push(WhisperEncoderLayer::load(checkpoint, layer_index)?);
        }
        let layer_norm = LayerNorm::load(
            checkpoint,
            "model.encoder.layer_norm",
            WHISPER_LAYER_NORM_EPSILON,
        )?;
        Ok(Self {
            conv1,
            conv2,
            embed_positions,
            layers,
            layer_norm,
            head_count: config.encoder_attention_heads as i32,
            head_width: (config.d_model / config.encoder_attention_heads) as i32,
        })
    }

    /// Encodes `[3000, num_mel_bins]` log-Mel features into `[1500, d_model]`
    /// encoder hidden states.
    pub fn encode(
        &self,
        runtime: &MlxRuntime,
        mel_features: &MlxArray,
    ) -> Result<MlxArray, SpeechModelError> {
        let after_conv1 = runtime.gelu(&self.conv1.forward(runtime, mel_features)?)?;
        let after_conv2 = runtime.gelu(&self.conv2.forward(runtime, &after_conv1)?)?;
        let [encoded_frames, width] = after_conv2.shape()[..] else {
            return Err(SpeechModelError::Input(
                "Whisper conv2 output must be 2D [frames, d_model]".to_owned(),
            ));
        };
        let max_positions = self.embed_positions.shape().first().copied().unwrap_or(0);
        if encoded_frames > max_positions {
            return Err(SpeechModelError::Artifact(format!(
                "Whisper encoder produced {encoded_frames} frames, exceeding max_source_positions ({max_positions})"
            )));
        }
        let mut hidden_states = if encoded_frames == max_positions {
            runtime.add(&after_conv2, &self.embed_positions)?
        } else {
            let sliced_positions = runtime.slice(
                &self.embed_positions,
                &[0, 0],
                &[encoded_frames, width],
                &[1, 1],
            )?;
            runtime.add(&after_conv2, &sliced_positions)?
        };
        for layer in &self.layers {
            hidden_states =
                layer.forward(runtime, &hidden_states, self.head_count, self.head_width)?;
        }
        let output = self.layer_norm.forward(runtime, &hidden_states)?;
        runtime.evaluate_arrays(&[&output])?;
        Ok(output)
    }
}
