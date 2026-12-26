//! Weight binding for the Qwen3-VL text encoder (text-only path).
//!
//! Every projection is the artifact's 4-bit affine quantization bound through
//! `QuantizedLinear`. The token embedding `[vocab, hidden/8]` gathers and
//! dequantizes only the prompt's token rows via `gather_dequantized_rows`
//! (`take_axis` + `dequantize_affine`) instead of constructing a dense
//! `[tokens, vocab]` one-hot matrix (#3536).

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxSafetensors};

use crate::QwenImage21EngineError;
use crate::mlx_math::{QuantizedLinear, validate_shape};

const EMBEDDING_PREFIX: &str = "language_model.model.embed_tokens";

pub(super) const HIDDEN_WIDTH: usize = crate::QWEN_IMAGE_21_TEXT_EMBEDDING_WIDTH;
pub(super) const LAYER_COUNT: usize = 36;
pub(super) const QUERY_HEAD_COUNT: usize = 32;
pub(super) const KEY_VALUE_HEAD_COUNT: usize = 8;
pub(super) const HEAD_WIDTH: usize = 128;
pub(super) const FEED_FORWARD_WIDTH: usize = 12_288;
pub(super) const VOCAB_SIZE: usize = 151_936;

#[derive(Debug)]
pub(super) struct QuantizedEmbedding {
    table: QuantizedLinear,
}

impl QuantizedEmbedding {
    pub(super) fn load(tensors: &MlxSafetensors) -> Result<Self, QwenImage21EngineError> {
        Ok(Self {
            table: QuantizedLinear::load(tensors, EMBEDDING_PREFIX, HIDDEN_WIDTH, VOCAB_SIZE)?,
        })
    }

    /// Gathers and dequantizes only `token_ids` rows into `(1, tokens, hidden)`.
    pub(super) fn forward(
        &self,
        runtime: &MlxRuntime,
        token_ids: &[u32],
    ) -> Result<MlxArray, QwenImage21EngineError> {
        if token_ids.is_empty() {
            return Err(QwenImage21EngineError::InvalidInput {
                description: "the text encoder needs at least one token".to_owned(),
            });
        }
        let mut row_ids_i32 = Vec::with_capacity(token_ids.len());
        for &token_id in token_ids {
            if (token_id as usize) >= VOCAB_SIZE {
                return Err(QwenImage21EngineError::InvalidInput {
                    description: format!("token id {token_id} exceeds the vocabulary"),
                });
            }
            row_ids_i32.push(token_id as i32);
        }
        let sequence_length = token_ids.len() as i32;
        let row_ids = runtime.array_from_i32(&row_ids_i32, &[sequence_length])?;
        let embedded = self.table.gather_dequantized_rows(runtime, &row_ids)?;
        Ok(runtime.reshape(&embedded, &[1, sequence_length, HIDDEN_WIDTH as i32])?)
    }
}

#[derive(Debug)]
pub(super) struct QwenImage21TextEncoderLayerWeights {
    pub(super) input_layernorm: MlxArray,
    pub(super) query: QuantizedLinear,
    pub(super) key: QuantizedLinear,
    pub(super) value: QuantizedLinear,
    pub(super) output: QuantizedLinear,
    pub(super) query_norm: MlxArray,
    pub(super) key_norm: MlxArray,
    pub(super) post_attention_layernorm: MlxArray,
    pub(super) gate: QuantizedLinear,
    pub(super) up: QuantizedLinear,
    pub(super) down: QuantizedLinear,
}

#[derive(Debug)]
pub struct QwenImage21TextEncoderWeights {
    embedding: QuantizedEmbedding,
    layers: Vec<QwenImage21TextEncoderLayerWeights>,
}

impl QwenImage21TextEncoderWeights {
    pub fn load(
        tensors: &MlxSafetensors,
        layer_count: usize,
    ) -> Result<Self, QwenImage21EngineError> {
        let layers = (0..layer_count)
            .map(|layer_index| load_layer(tensors, layer_index))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            embedding: QuantizedEmbedding::load(tensors)?,
            layers,
        })
    }

    pub(super) fn embedding(&self) -> &QuantizedEmbedding {
        &self.embedding
    }

    pub(super) fn layers(&self) -> &[QwenImage21TextEncoderLayerWeights] {
        &self.layers
    }
}

fn load_layer(
    tensors: &MlxSafetensors,
    layer_index: usize,
) -> Result<QwenImage21TextEncoderLayerWeights, QwenImage21EngineError> {
    let prefix = format!("language_model.model.layers.{layer_index}");
    let layer = QwenImage21TextEncoderLayerWeights {
        input_layernorm: tensors.tensor(&format!("{prefix}.input_layernorm.weight"))?,
        query: QuantizedLinear::load(
            tensors,
            &format!("{prefix}.self_attn.q_proj"),
            HIDDEN_WIDTH,
            QUERY_HEAD_COUNT * HEAD_WIDTH,
        )?,
        key: QuantizedLinear::load(
            tensors,
            &format!("{prefix}.self_attn.k_proj"),
            HIDDEN_WIDTH,
            KEY_VALUE_HEAD_COUNT * HEAD_WIDTH,
        )?,
        value: QuantizedLinear::load(
            tensors,
            &format!("{prefix}.self_attn.v_proj"),
            HIDDEN_WIDTH,
            KEY_VALUE_HEAD_COUNT * HEAD_WIDTH,
        )?,
        output: QuantizedLinear::load(
            tensors,
            &format!("{prefix}.self_attn.o_proj"),
            QUERY_HEAD_COUNT * HEAD_WIDTH,
            HIDDEN_WIDTH,
        )?,
        query_norm: tensors.tensor(&format!("{prefix}.self_attn.q_norm.weight"))?,
        key_norm: tensors.tensor(&format!("{prefix}.self_attn.k_norm.weight"))?,
        post_attention_layernorm: tensors
            .tensor(&format!("{prefix}.post_attention_layernorm.weight"))?,
        gate: QuantizedLinear::load(
            tensors,
            &format!("{prefix}.mlp.gate_proj"),
            HIDDEN_WIDTH,
            FEED_FORWARD_WIDTH,
        )?,
        up: QuantizedLinear::load(
            tensors,
            &format!("{prefix}.mlp.up_proj"),
            HIDDEN_WIDTH,
            FEED_FORWARD_WIDTH,
        )?,
        down: QuantizedLinear::load(
            tensors,
            &format!("{prefix}.mlp.down_proj"),
            FEED_FORWARD_WIDTH,
            HIDDEN_WIDTH,
        )?,
    };
    validate_shape(
        &prefix,
        "input_layernorm.weight",
        &layer.input_layernorm,
        &[HIDDEN_WIDTH],
    )?;
    validate_shape(
        &prefix,
        "self_attn.q_norm.weight",
        &layer.query_norm,
        &[HEAD_WIDTH],
    )?;
    validate_shape(
        &prefix,
        "self_attn.k_norm.weight",
        &layer.key_norm,
        &[HEAD_WIDTH],
    )?;
    validate_shape(
        &prefix,
        "post_attention_layernorm.weight",
        &layer.post_attention_layernorm,
        &[HIDDEN_WIDTH],
    )?;
    Ok(layer)
}
