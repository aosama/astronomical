//! Shared pre-norm Transformer sublayers (multi-head attention projections,
//! head reshaping, and GELU feed-forward) used by both Whisper's audio
//! encoder and autoregressive text decoder.

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;
use speech::speech_models::checkpoint_tensors::CheckpointTensors;
use speech::speech_models::mlx_layers::layer_norm::LayerNorm;
use speech::speech_models::mlx_layers::linear::Linear;
use speech::speech_models::speech_model_error::SpeechModelError;

pub(crate) const WHISPER_LAYER_NORM_EPSILON: f32 = 1e-5;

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
