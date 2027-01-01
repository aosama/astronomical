//! Decoder-layer and whole-model weight containers for `qwen35-moe`:
//! 1-lane hybrid attention (linear or full) paired with a sparse MoE router
//! and gated shared expert. Routed experts live in `astro_expert_cache` or
//! stream from storage via `paging::Qwen35MoeExpertPager`.

use mlx_bridge::MlxArray;
use text_generation::layers::hybrid_weights::{
    HybridAttentionWeights, HybridFullAttentionWeights, HybridLinearAttentionWeights,
};

use super::fusion::{NativeFullAttentionQkvLayout, NativeLinearAttentionLayout};
use super::projection::{MoeAffineWeights, MoeProjection};

pub type MoeLinearAttentionWeights =
    HybridLinearAttentionWeights<MoeProjection, NativeLinearAttentionLayout>;
pub type MoeFullAttentionWeights =
    HybridFullAttentionWeights<MoeProjection, NativeFullAttentionQkvLayout>;
pub type MoeAttentionWeights = HybridAttentionWeights<
    MoeProjection,
    NativeLinearAttentionLayout,
    NativeFullAttentionQkvLayout,
>;

/// Router gate weights stored affine-quantized or native floating-point.
#[derive(Debug)]
pub enum MoeRouterGateWeights {
    Affine(MoeAffineWeights),
    Unquantized(MlxArray),
}

/// Resident router and gated shared-expert weights for one sparse MoE layer.
#[derive(Debug)]
pub struct MoeFeedForwardWeights {
    pub router_projection: MoeRouterGateWeights,
    pub shared_expert_gate_projection: MoeAffineWeights,
    pub shared_expert_up_projection: MoeAffineWeights,
    pub shared_expert_down_projection: MoeAffineWeights,
    pub shared_expert_output_gate_projection: MoeAffineWeights,
}

impl MoeFeedForwardWeights {
    pub fn append_array_references<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        match &self.router_projection {
            MoeRouterGateWeights::Affine(affine) => affine.append_array_references(arrays),
            MoeRouterGateWeights::Unquantized(weight) => arrays.push(weight),
        }
        text_generation::layers::native_fusion::append_owned_affine_slices(
            &[
                &self.shared_expert_gate_projection,
                &self.shared_expert_up_projection,
                &self.shared_expert_down_projection,
                &self.shared_expert_output_gate_projection,
            ],
            arrays,
        );
    }
}

/// Resident weights for one 1-lane sparse MoE decoder layer.
#[derive(Debug)]
pub struct MoeDecoderLayerWeights {
    pub input_normalization_weight: MlxArray,
    pub post_attention_normalization_weight: MlxArray,
    pub attention_weights: MoeAttentionWeights,
    pub moe_weights: MoeFeedForwardWeights,
}

impl MoeDecoderLayerWeights {
    pub fn append_array_references<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        arrays.push(&self.input_normalization_weight);
        arrays.push(&self.post_attention_normalization_weight);
        text_generation::layers::native_fusion::append_hybrid_attention_array_references(
            &self.attention_weights,
            arrays,
        );
        self.moe_weights.append_array_references(arrays);
    }
}

/// Complete resident weights of a native 1-lane sparse MoE Qwen 3.5 model.
pub type MoeModelWeights =
    qwen_format::decoder::hybrid_binding::HybridModelWeights<MoeProjection, MoeDecoderLayerWeights>;
