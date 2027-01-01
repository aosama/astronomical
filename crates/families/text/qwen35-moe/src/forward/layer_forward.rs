//! Native 1-lane decoder-layer forward pass for `qwen35-moe`, delegating
//! RMSNorm, linear/full attention dispatch, QK-norm/RoPE/gate (including
//! target-only `linear` / `YaRN` RoPE scaling), and state handling to
//! `text_generation::layers::hybrid_forward`.

use engine_core::astro_decoder_state_cache::AstroDecoderStateCacheState;
use mlx_bridge::MlxArray;
use model_primitives::PerformanceAttribution;
use text_generation::AstroSsdPromptCacheBoundaryCheckpointCollector;
use text_generation::execution_error::TextExecutionError;
use text_generation::layers::TreeLayerRows;
use text_generation::layers::hybrid_forward::{
    HybridLayerRef, HybridProjectionModel, forward_hybrid_decoder_layer_custom,
    forward_hybrid_tree_decoder_layer_custom, project_and_rotate_hybrid_full_qkv_with_frequencies,
};
use text_generation::layers::hybrid_model::{HybridKernelState, HybridLayerConfig};
use text_generation::speculative::hybrid_tree::HybridTreeInputs;

use super::model::Qwen35MoeModel;
use crate::weights::{
    MoeDecoderLayerWeights, MoeFullAttentionWeights, MoeProjection, NativeFullAttentionQkvLayout,
    NativeLinearAttentionLayout,
};

impl HybridProjectionModel for Qwen35MoeModel {
    type Projection = MoeProjection;
    type LinearLayout = NativeLinearAttentionLayout;
    type FullLayout = NativeFullAttentionQkvLayout;

    fn runtime(&self) -> &runtime_integration::MlxRuntime {
        &self.runtime
    }

    fn hybrid_config(&self) -> HybridLayerConfig {
        let mut config = self.hybrid_layer_config();
        config.attention_logit_scale = self.attention_logit_scale();
        config
    }

    fn hybrid_kernels(&self) -> &HybridKernelState {
        &self.kernels
    }

    fn project_single(
        &self,
        activations: &MlxArray,
        projection: &Self::Projection,
    ) -> Result<MlxArray, TextExecutionError> {
        self.project(activations, projection)
    }

    fn project_siblings(
        &self,
        activations: &MlxArray,
        projections: &[&Self::Projection],
    ) -> Result<Vec<MlxArray>, TextExecutionError> {
        projections
            .iter()
            .map(|proj| self.project(activations, proj))
            .collect()
    }
}

impl<'layer> From<&'layer MoeDecoderLayerWeights>
    for HybridLayerRef<
        'layer,
        MoeProjection,
        NativeLinearAttentionLayout,
        NativeFullAttentionQkvLayout,
    >
{
    fn from(layer: &'layer MoeDecoderLayerWeights) -> Self {
        Self {
            input_norm: &layer.input_normalization_weight,
            post_attn_norm: &layer.post_attention_normalization_weight,
            attention: &layer.attention_weights,
        }
    }
}

impl Qwen35MoeModel {
    /// Runs one complete 1-lane sparse MoE decoder layer.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_decoder_layer(
        &self,
        hidden_states: &MlxArray,
        token_count: i32,
        rope_offset_tokens: i32,
        layer_index: usize,
        layer: &MoeDecoderLayerWeights,
        layer_state: &mut AstroDecoderStateCacheState,
        boundary_collector: Option<&mut AstroSsdPromptCacheBoundaryCheckpointCollector>,
        attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        forward_hybrid_decoder_layer_custom(
            self,
            hidden_states,
            layer.into(),
            token_count,
            layer_index,
            layer_state,
            boundary_collector,
            attribution,
            "qwen35-moe decoder state kind does not match layer weights",
            |norm_input, full| {
                self.project_and_rotate_full_qkv(
                    norm_input,
                    full,
                    token_count,
                    rope_offset_tokens,
                    None,
                )
            },
            |norm_attn, attr| {
                self.forward_moe_layer(norm_attn, &layer.moe_weights, layer_index, attr)
            },
        )
    }

    /// Runs one complete 1-lane sparse MoE draft-tree decoder layer.
    pub fn forward_tree_decoder_layer(
        &self,
        hidden_states: &MlxArray,
        inputs: &HybridTreeInputs,
        context_offset: i32,
        layer_index: usize,
        layer: &MoeDecoderLayerWeights,
        layer_state: &mut AstroDecoderStateCacheState,
    ) -> Result<(MlxArray, TreeLayerRows), TextExecutionError> {
        let mut attribution = PerformanceAttribution::disabled();
        forward_hybrid_tree_decoder_layer_custom(
            self,
            hidden_states,
            layer.into(),
            inputs,
            context_offset,
            layer_index,
            layer_state,
            "qwen35-moe tree decoder state kind does not match layer weights",
            |norm_input, full| {
                self.project_and_rotate_full_qkv(
                    norm_input,
                    full,
                    inputs.row_count,
                    0,
                    Some(&inputs.positions),
                )
            },
            |norm_attn| {
                self.forward_moe_layer(norm_attn, &layer.moe_weights, layer_index, &mut attribution)
            },
        )
    }

    pub(crate) fn project_and_rotate_full_qkv(
        &self,
        norm_input: &MlxArray,
        full: &MoeFullAttentionWeights,
        token_count: i32,
        rope_offset_tokens: i32,
        token_position_offsets: Option<&MlxArray>,
    ) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), TextExecutionError> {
        let custom_freqs = self
            .target_rope_scaling
            .as_ref()
            .map(|scaling| &scaling.frequency_denominators);
        project_and_rotate_hybrid_full_qkv_with_frequencies(
            self,
            norm_input,
            full,
            token_count,
            rope_offset_tokens,
            token_position_offsets,
            custom_freqs,
        )
    }
}
