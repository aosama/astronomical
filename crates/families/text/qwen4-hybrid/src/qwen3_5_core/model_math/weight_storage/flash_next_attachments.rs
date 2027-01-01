//! Opaque extension traits that let Qwen 4 / Flash-Next (`qwen4-flash-next`)
//! attach its per-layer weights, final lane mixer, MTP head, kernel handles,
//! and SSD-backed n-gram table onto the shared Qwen 3.5 model structures
//! without `qwen-model-core` depending on `qwen4-flash-next` (issue #3430).

use std::any::Any;
use std::collections::HashMap;
use std::fmt::Debug;

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_core::configuration::{Qwen3_5Config, Qwen4ExpArchitecture};
use crate::qwen3_5_core::model_math::dense_projection::Qwen3_5DenseProjection;

/// Flash-Next weights attached to one decoder layer (`FlashNextLayerWeights`).
pub trait FlashNextLayerAttachment: Debug + Any {
    fn append_array_references<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>);
    /// Fuses this layer's attention and feed-forward hyper-connection
    /// projections, returning `(fused_count, added_padding_bytes)`.
    fn fuse_hyper_connections(
        &mut self,
        runtime: &MlxRuntime,
    ) -> Result<(usize, u64), MlxRuntimeError>;
    /// Mutable handle to the sparse-attention indexer's QK projection when this
    /// layer carries one, so full-attention QKV fusion can fold it in.
    fn sparse_indexer_query_key_projection_mut(&mut self) -> Option<&mut Qwen3_5DenseProjection>;
}

/// Flash-Next final lane mixer attached to `Qwen3_5Weights`
/// (`HyperConnectionWeights`).
pub trait FlashNextLaneMixerAttachment: Debug + Any {
    fn append_array_references<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>);
    /// Fuses this hyper-connection's sibling projections, returning any added
    /// padding bytes when fused.
    fn fuse_hyper_connection(
        &mut self,
        runtime: &MlxRuntime,
    ) -> Result<Option<u64>, MlxRuntimeError>;
    /// Projects the last token's multi-lane residual through this lane mixer
    /// and the model's language-model head into float32 vocabulary logits.
    fn project_final_vocabulary_logits(
        &self,
        model: &crate::qwen3_5_core::model::Qwen3_5ModelBase,
        hidden_states: &MlxArray,
        token_count: i32,
    ) -> Result<MlxArray, TextExecutionError>;
}

/// Flash-Next multi-token-prediction head weights (`FlashNextMtpHeadWeights`).
pub trait FlashNextMtpHeadAttachment: Debug + Any {
    fn payload_byte_count(&self) -> u64;
}

/// Geometry for binding one Flash-Next decoder layer's weights.
#[derive(Clone, Copy)]
pub struct FlashNextLayerBindContext<'a> {
    pub qwen3_5_config: &'a Qwen3_5Config,
    pub architecture: &'a Qwen4ExpArchitecture,
    pub decoder_layer_index: usize,
}

/// Group width and epsilon for Flash-Next grouped RMSNorm dispatch.
#[derive(Clone, Copy)]
pub struct GroupedRmsNormSpec {
    pub group_width: i32,
    pub epsilon: f32,
}

/// Weight-binding hook supplied by `qwen4-flash-next` when loading a Flash-Next
/// or Qwen 4 MoE checkpoint through `Qwen3_5Weights`.
pub trait FlashNextWeightBinder {
    fn take_layer_weights(
        &self,
        bound_tensors: &mut HashMap<String, MlxArray>,
        layer_context: FlashNextLayerBindContext<'_>,
    ) -> Result<Box<dyn FlashNextLayerAttachment>, TextExecutionError>;

    fn take_final_lane_mixer(
        &self,
        bound_tensors: &mut HashMap<String, MlxArray>,
        qwen3_5_config: &Qwen3_5Config,
    ) -> Result<Box<dyn FlashNextLaneMixerAttachment>, TextExecutionError>;
}

/// Thread-local opaque slot for Flash-Next MLX/Metal accelerator bundles stored
/// on `Qwen3_5ModelBase`, exposing the five Flash-Next forward hooks called by
/// `qwen-model-core`.
pub trait FlashNextDebugSlot: Debug + Any {
    fn grouped_rms_norm_or_composed(
        &self,
        model: &crate::qwen3_5_core::model::Qwen3_5ModelBase,
        norm_input: &MlxArray,
        norm_scale: &MlxArray,
        spec: GroupedRmsNormSpec,
    ) -> Result<MlxArray, TextExecutionError>;

    fn precise_sigmoid_gate_or_composed(
        &self,
        model: &crate::qwen3_5_core::model::Qwen3_5ModelBase,
        normalized_output: &MlxArray,
        output_gate: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError>;

    fn record_forward_tokens(
        &self,
        model: &crate::qwen3_5_core::model::Qwen3_5ModelBase,
        request_decoder_state: &mut text_generation::RequestDecoderStateStack,
        token_ids: Vec<u32>,
    ) -> Result<(), TextExecutionError>;

    fn decoder_layer_input(
        &self,
        model: &crate::qwen3_5_core::model::Qwen3_5ModelBase,
        embeddings: MlxArray,
    ) -> Result<MlxArray, TextExecutionError>;

    fn embed_forward_tokens_with_host_ids(
        &self,
        model: &crate::qwen3_5_core::model::Qwen3_5ModelBase,
        token_indices: &MlxArray,
        host_token_ids: Option<&[u32]>,
        request_decoder_state: &mut text_generation::RequestDecoderStateStack,
    ) -> Result<MlxArray, TextExecutionError>;
}

/// Shared (`Send + Sync`) opaque slot for Flash-Next's SSD-backed `NgramTable`
/// stored on `Qwen3_5ModelBase`.
pub trait FlashNextSyncSlot: Debug + Send + Sync + Any {}
