//! Thin Qwen 3.5 adapter converting `Qwen3_5AffineWeights` and
//! `Qwen3_5MoEFeedForwardWeights` into `model-primitives`'s family-neutral
//! `MoeFeedForwardWeightViews` and `QuantizedAffineSlice`.

use std::ops::Deref;

use mlx_bridge::MlxArray;
use model_primitives::affine_concatenation::QuantizedAffineSlice;
use model_primitives::moe_decode_gemv::{
    MoeFeedForwardWeightViews, MoeRouterWeightView,
    build_single_expert_views as build_primitive_views,
    prepare_single_expert_view_slices as prepare_primitive_views,
};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights;
use crate::qwen3_5_core::model_math::feed_forward_weights::{
    Qwen3_5MoEFeedForwardWeights, Qwen3_5MoERouterGateWeights,
};

pub use model_primitives::moe_decode_gemv::{
    FUSED_MOE_MAX_WINDOW_ROWS, FusedMoeLayerOutput, FusedMoeSingleExpertViews,
    SingleExpertProjectionView, uses_mlx_qmv_fast_layout,
};

/// Lazy 1-expert offset-0 slice bundle wrapping `model_primitives`'s handle.
pub struct PendingSingleExpertViews(model_primitives::moe_decode_gemv::PendingSingleExpertViews);

impl Deref for PendingSingleExpertViews {
    type Target = model_primitives::moe_decode_gemv::PendingSingleExpertViews;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl PendingSingleExpertViews {
    pub fn append_evaluation_arrays<'a>(
        &'a self,
        gate: &'a Qwen3_5AffineWeights,
        up: &'a Qwen3_5AffineWeights,
        down: &'a Qwen3_5AffineWeights,
        evaluation_arrays: &mut Vec<&'a MlxArray>,
    ) {
        if let Some([g, u, d]) = affine_triple(gate, up, down) {
            self.0.append_evaluation_arrays(g, u, d, evaluation_arrays);
        } else {
            self.0.append_view_arrays(evaluation_arrays);
        }
    }

    pub fn into_evaluated_views(
        self,
        gate: &Qwen3_5AffineWeights,
        up: &Qwen3_5AffineWeights,
        down: &Qwen3_5AffineWeights,
    ) -> Result<Option<FusedMoeSingleExpertViews>, MlxRuntimeError> {
        let Some([g, u, d]) = affine_triple(gate, up, down) else {
            return Ok(None);
        };
        self.0.into_evaluated_views(g, u, d)
    }
}

pub fn prepare_single_expert_view_slices(
    runtime: &MlxRuntime,
    gate: &Qwen3_5AffineWeights,
    up: &Qwen3_5AffineWeights,
    down: &Qwen3_5AffineWeights,
) -> Result<Option<PendingSingleExpertViews>, MlxRuntimeError> {
    let Some([g, u, d]) = affine_triple(gate, up, down) else {
        return Ok(None);
    };
    Ok(prepare_primitive_views(runtime, g, u, d)?.map(PendingSingleExpertViews))
}

pub fn build_single_expert_views(
    runtime: &MlxRuntime,
    gate: &Qwen3_5AffineWeights,
    up: &Qwen3_5AffineWeights,
    down: &Qwen3_5AffineWeights,
) -> Result<Option<FusedMoeSingleExpertViews>, MlxRuntimeError> {
    let Some([g, u, d]) = affine_triple(gate, up, down) else {
        return Ok(None);
    };
    build_primitive_views(runtime, g, u, d)
}

/// Qwen 3.5 adapter around `model_primitives::moe_decode_gemv::FusedMoeDecodeKernels`.
#[derive(Debug)]
pub struct FusedMoeDecodeKernels(model_primitives::moe_decode_gemv::FusedMoeDecodeKernels);

impl FusedMoeDecodeKernels {
    pub fn declare() -> Result<Self, MlxRuntimeError> {
        model_primitives::moe_decode_gemv::FusedMoeDecodeKernels::declare().map(Self)
    }

    pub(in crate::qwen3_5_core::model_math) fn from_primitive(
        primitive: model_primitives::moe_decode_gemv::FusedMoeDecodeKernels,
    ) -> Self {
        Self(primitive)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_qwen_resident_layer(
        &self,
        runtime: &MlxRuntime,
        hidden_states: &MlxArray,
        moe_weights: &Qwen3_5MoEFeedForwardWeights,
        routed_views: &FusedMoeSingleExpertViews,
        expert_count: i32,
        top_k: i32,
        normalizes_top_k_scores: bool,
    ) -> Result<Option<FusedMoeLayerOutput>, MlxRuntimeError> {
        let Some(views) = moe_weight_views(moe_weights) else {
            return Ok(None);
        };
        self.0.forward_resident_layer(
            runtime,
            hidden_states,
            &views,
            routed_views,
            expert_count,
            top_k,
            normalizes_top_k_scores,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_qwen_from_precomputed_slots(
        &self,
        runtime: &MlxRuntime,
        hidden_states: &MlxArray,
        moe_weights: &Qwen3_5MoEFeedForwardWeights,
        routed_views: &FusedMoeSingleExpertViews,
        slots: &MlxArray,
        scores: &MlxArray,
        top_k: i32,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        let Some(views) = moe_weight_views(moe_weights) else {
            return Ok(None);
        };
        self.0.forward_from_precomputed_slots(
            runtime,
            hidden_states,
            &views,
            routed_views,
            slots,
            scores,
            top_k,
        )
    }
}

fn affine_slice(weights: &Qwen3_5AffineWeights) -> Option<QuantizedAffineSlice<'_>> {
    let q = weights.as_quantized()?;
    Some(QuantizedAffineSlice {
        packed_weight: q.packed_weight,
        scales: q.scales,
        biases: q.biases,
        group_size: q.group_size,
        bits: q.bits,
    })
}

fn affine_triple<'a>(
    gate: &'a Qwen3_5AffineWeights,
    up: &'a Qwen3_5AffineWeights,
    down: &'a Qwen3_5AffineWeights,
) -> Option<[QuantizedAffineSlice<'a>; 3]> {
    Some([affine_slice(gate)?, affine_slice(up)?, affine_slice(down)?])
}

fn moe_weight_views(
    weights: &Qwen3_5MoEFeedForwardWeights,
) -> Option<MoeFeedForwardWeightViews<'_>> {
    let router_projection = match &weights.router_projection {
        Qwen3_5MoERouterGateWeights::Unquantized(w)
        | Qwen3_5MoERouterGateWeights::Affine(Qwen3_5AffineWeights::Unquantized { weight: w }) => {
            MoeRouterWeightView::Unquantized(w)
        }
        Qwen3_5MoERouterGateWeights::Affine(a) => MoeRouterWeightView::Quantized(affine_slice(a)?),
    };
    Some(MoeFeedForwardWeightViews {
        router_projection,
        shared_expert_gate_projection: affine_slice(&weights.shared_expert_gate_projection)?,
        shared_expert_up_projection: affine_slice(&weights.shared_expert_up_projection)?,
        shared_expert_down_projection: affine_slice(&weights.shared_expert_down_projection)?,
        shared_expert_output_gate_projection: affine_slice(
            &weights.shared_expert_output_gate_projection,
        )?,
    })
}
