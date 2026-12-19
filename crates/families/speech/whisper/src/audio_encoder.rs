//! Whisper audio encoder on MLX: two 1D convolutions + sinusoidal positional
//! embeddings + pre-norm Transformer encoder stack.

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;
use speech::speech_models::checkpoint_tensors::CheckpointTensors;
use speech::speech_models::mlx_layers::convolution_weight_layout::{
    convolution_weight_for_mlx, pytorch_convolution_weight,
};
use speech::speech_models::mlx_layers::layer_norm::LayerNorm;
use speech::speech_models::mlx_layers::linear::Linear;
use speech::speech_models::speech_model_error::SpeechModelError;

use crate::configuration::WhisperConfiguration;

const WHISPER_LAYER_NORM_EPSILON: f32 = 1e-5;

/// Validated `[sequence_length, model_width]` geometry for multi-head attention.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AttentionShape {
    pub(crate) sequence_length: i32,
    pub(crate) model_width: i32,
    pub(crate) head_count: i32,
    pub(crate) head_width: i32,
}

impl AttentionShape {
    pub(crate) fn of(
        states: &MlxArray,
        head_count: i32,
        head_width: i32,
    ) -> Result<Self, SpeechModelError> {
        let [sequence_length, model_width] = states.shape()[..] else {
            return Err(SpeechModelError::Input(
                "Whisper attention expects 2D [sequence_length, d_model] states".to_owned(),
            ));
        };
        if head_count <= 0 || head_width <= 0 || head_count * head_width != model_width {
            return Err(SpeechModelError::Artifact(format!(
                "Whisper head geometry ({head_count} x {head_width}) does not match width {model_width}"
            )));
        }
        Ok(Self {
            sequence_length,
            model_width,
            head_count,
            head_width,
        })
    }

    pub(crate) fn attention_scale(self) -> f32 {
        1.0 / (self.head_width as f32).sqrt()
    }
}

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

/// Pre-norm multi-head attention projections shared by Whisper's encoder
/// self-attention, decoder self-attention, and decoder cross-attention.
pub(crate) struct WhisperAttentionSublayer {
    pub(crate) layer_norm: LayerNorm,
    pub(crate) q_proj: Linear,
    pub(crate) k_proj: Linear,
    pub(crate) v_proj: Linear,
    pub(crate) out_proj: Linear,
}

impl WhisperAttentionSublayer {
    pub(crate) fn load(
        checkpoint: &CheckpointTensors<'_>,
        norm_prefix: &str,
        attn_prefix: &str,
    ) -> Result<Self, SpeechModelError> {
        Ok(Self {
            layer_norm: LayerNorm::load(checkpoint, norm_prefix, WHISPER_LAYER_NORM_EPSILON)?,
            q_proj: Linear::load(checkpoint, &format!("{attn_prefix}.q_proj"))?,
            k_proj: Linear::load(checkpoint, &format!("{attn_prefix}.k_proj"))?,
            v_proj: Linear::load(checkpoint, &format!("{attn_prefix}.v_proj"))?,
            out_proj: Linear::load(checkpoint, &format!("{attn_prefix}.out_proj"))?,
        })
    }

    pub(crate) fn merge_and_add_residual(
        &self,
        runtime: &MlxRuntime,
        residual_input: &MlxArray,
        attended: &MlxArray,
        shape: AttentionShape,
    ) -> Result<MlxArray, SpeechModelError> {
        let merged = merge_heads(runtime, attended, shape)?;
        Ok(runtime.add(residual_input, &self.out_proj.forward(runtime, &merged)?)?)
    }
}

/// Pre-norm GELU feed-forward sublayer shared by Whisper's encoder and decoder.
pub(crate) struct WhisperFeedForward {
    layer_norm: LayerNorm,
    fc1: Linear,
    fc2: Linear,
}

impl WhisperFeedForward {
    pub(crate) fn load(
        checkpoint: &CheckpointTensors<'_>,
        layer_prefix: &str,
    ) -> Result<Self, SpeechModelError> {
        Ok(Self {
            layer_norm: LayerNorm::load(
                checkpoint,
                &format!("{layer_prefix}.final_layer_norm"),
                WHISPER_LAYER_NORM_EPSILON,
            )?,
            fc1: Linear::load(checkpoint, &format!("{layer_prefix}.fc1"))?,
            fc2: Linear::load(checkpoint, &format!("{layer_prefix}.fc2"))?,
        })
    }

    pub(crate) fn forward(
        &self,
        runtime: &MlxRuntime,
        residual_input: &MlxArray,
    ) -> Result<MlxArray, SpeechModelError> {
        let normalized = self.layer_norm.forward(runtime, residual_input)?;
        let expanded = runtime.gelu(&self.fc1.forward(runtime, &normalized)?)?;
        let projected = self.fc2.forward(runtime, &expanded)?;
        Ok(runtime.add(residual_input, &projected)?)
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

/// Applies `projection` and reshapes `[seq_len, width]` into `[1, heads, seq_len, head_width]`.
pub(crate) fn project_heads(
    runtime: &MlxRuntime,
    projection: &Linear,
    states: &MlxArray,
    shape: AttentionShape,
) -> Result<MlxArray, SpeechModelError> {
    let projected = projection.forward(runtime, states)?;
    let reshaped = runtime.reshape(
        &projected,
        &[1, shape.sequence_length, shape.head_count, shape.head_width],
    )?;
    Ok(runtime.transpose_axes(&reshaped, &[0, 2, 1, 3])?)
}

/// Transposes `[1, heads, seq_len, head_width]` back to `[seq_len, width]`.
fn merge_heads(
    runtime: &MlxRuntime,
    attended: &MlxArray,
    shape: AttentionShape,
) -> Result<MlxArray, SpeechModelError> {
    let heads_last = runtime.transpose_axes(attended, &[0, 2, 1, 3])?;
    Ok(runtime.reshape(&heads_last, &[shape.sequence_length, shape.model_width])?)
}
