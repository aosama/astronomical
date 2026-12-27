//! Typed ownership hierarchy for resident Qwen4 language tensors during N-gram compilation.

use mlx_bridge::MlxArray;

use crate::error::Qwen4NgramCompilerError;
use crate::weights::projections::{LinearProjection, StackedExpertsProjection};

/// Hyper-connection norm (`1 + deviation` in Float32) and low-rank lane mixing projections.
#[derive(Debug)]
pub struct HyperConnectionWeights {
    pub norm_scale: MlxArray,
    pub mix_down: LinearProjection,
    pub mix_up: LinearProjection,
    pub write_back: Option<LinearProjection>,
}

/// Layer-1 PLE N-gram projections, centered norms, and dilated depthwise convolution kernel.
#[derive(Debug)]
pub struct PleLayerWeights {
    pub key_projection: LinearProjection,
    pub value_projection: LinearProjection,
    pub key_norm_scale: MlxArray,
    pub query_norm_scale: MlxArray,
    pub conv_norm_scale: MlxArray,
    pub conv_weight: MlxArray,
}

impl PleLayerWeights {
    /// Retains all Layer-1 PLE tensor handles for local `value_and_grad` closures.
    pub fn retain_clone(&self) -> Result<Self, Qwen4NgramCompilerError> {
        Ok(Self {
            key_projection: self.key_projection.retain_clone()?,
            value_projection: self.value_projection.retain_clone()?,
            key_norm_scale: self.key_norm_scale.retain()?,
            query_norm_scale: self.query_norm_scale.retain()?,
            conv_norm_scale: self.conv_norm_scale.retain()?,
            conv_weight: self.conv_weight.retain()?,
        })
    }
}

/// Gated DeltaNet recurrent linear-attention projections and decay parameters.
#[derive(Debug)]
pub struct LinearAttentionWeights {
    pub in_proj_qkv: LinearProjection,
    pub in_proj_z: LinearProjection,
    pub in_proj_b: LinearProjection,
    pub in_proj_a: LinearProjection,
    pub conv1d_weight: MlxArray,
    pub dt_bias: MlxArray,
    pub a_log: MlxArray,
    pub output_norm_weight: MlxArray,
    pub out_proj: LinearProjection,
}

/// Grouped-query causal attention projections and Q/K centered norms.
#[derive(Debug)]
pub struct FullAttentionWeights {
    pub q_proj: LinearProjection,
    pub k_proj: LinearProjection,
    pub v_proj: LinearProjection,
    pub o_proj: LinearProjection,
    pub q_norm_scale: MlxArray,
    pub k_norm_scale: MlxArray,
}

#[derive(Debug)]
pub enum AttentionBlockWeights {
    Linear(LinearAttentionWeights),
    Full(FullAttentionWeights),
}

/// 256-expert SwiGLU Mixture-of-Experts router, stacked specialists, and gated shared expert.
#[derive(Debug)]
pub struct MoeLayerWeights {
    pub router_gate: LinearProjection,
    pub expert_gate_proj: StackedExpertsProjection,
    pub expert_up_proj: StackedExpertsProjection,
    pub expert_down_proj: StackedExpertsProjection,
    pub shared_gate_proj: LinearProjection,
    pub shared_up_proj: LinearProjection,
    pub shared_down_proj: LinearProjection,
    pub shared_expert_gate: LinearProjection,
}

/// Complete weights of one Qwen4 decoder layer (`0..40`).
#[derive(Debug)]
pub struct DecoderLayerWeights {
    pub attn_hyper_connection: HyperConnectionWeights,
    pub attention: AttentionBlockWeights,
    pub mlp_hyper_connection: HyperConnectionWeights,
    pub moe: MoeLayerWeights,
    pub ple: Option<PleLayerWeights>,
}

/// Resident language weights of Qwen4 (`~21 GB` at 4-bit; the `10.73 GB` N-gram shards stay on SSD).
#[derive(Debug)]
pub struct Qwen4LanguageWeights {
    pub embed_tokens: LinearProjection,
    pub layers: Vec<DecoderLayerWeights>,
    pub final_mixer: HyperConnectionWeights,
    pub lm_head: LinearProjection,
    pub linear_query_norm_scale: MlxArray,
    pub linear_key_norm_scale: MlxArray,
}
