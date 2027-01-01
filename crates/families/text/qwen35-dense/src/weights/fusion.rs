//! Native dense sibling row concatenation via
//! `model_primitives::affine_concatenation`:
//! - Linear attention: native `[in_proj_qkv; in_proj_z; in_proj_b; in_proj_a]`
//!   when all four share quantization (else split `[qkv; z]` + `[b; a]`).
//!   Never uses Qwen4 ANE `[qkv; b; a; z]` order.
//! - Full attention: native interleaved `[q_proj; k_proj; v_proj]`.
//!   Never de-interleaves `q_gate` (#3687) and has zero `index_qk`.
//! - Dense MLP: `[gate_proj; up_proj]`.

pub use model_primitives::affine_concatenation::FusedProjectionCounts;
use model_primitives::affine_concatenation::{
    FusedLinearAttentionLayout, concatenate_affine_weight_views,
};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::layer_weights::{
    DenseDecoderLayerWeights, DenseFullAttentionWeights, DenseLinearAttentionWeights,
    DenseMlpWeights,
};
use super::projection::{DenseProjection, DenseProjectionStorage};

/// Native row offsets for fused Gated DeltaNet inputs ordered
/// `[in_proj_qkv; in_proj_z; in_proj_b; in_proj_a]`.
///
/// Wraps [`FusedLinearAttentionLayout`] to reuse its field layout while
/// preserving native dense `[qkv; z; b; a]` row-offset methods (distinct from
/// Qwen4 ANE `[qkv; b; a; z]` order).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NativeLinearAttentionLayout(FusedLinearAttentionLayout);

impl std::ops::Deref for NativeLinearAttentionLayout {
    type Target = FusedLinearAttentionLayout;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl NativeLinearAttentionLayout {
    #[must_use]
    pub const fn all_four(widths: [i32; 4]) -> Self {
        Self(FusedLinearAttentionLayout {
            is_all_four_combined: true,
            qkv_width: widths[0],
            output_gate_width: widths[1],
            update_rate_width: widths[2],
            decay_interval_width: widths[3],
        })
    }

    #[must_use]
    pub const fn split(qkv_widths: [i32; 2], rate_widths: [i32; 2]) -> Self {
        Self(FusedLinearAttentionLayout {
            is_all_four_combined: false,
            qkv_width: qkv_widths[0],
            output_gate_width: qkv_widths[1],
            update_rate_width: rate_widths[0],
            decay_interval_width: rate_widths[1],
        })
    }

    #[must_use]
    pub const fn output_gate_row_offset(self) -> i32 {
        self.0.qkv_width
    }

    #[must_use]
    pub const fn update_rate_row_offset(self) -> i32 {
        if self.0.is_all_four_combined {
            self.0.qkv_width + self.0.output_gate_width
        } else {
            0
        }
    }

    #[must_use]
    pub const fn decay_interval_row_offset(self) -> i32 {
        self.update_rate_row_offset() + self.0.update_rate_width
    }
}

pub use text_generation::layers::hybrid_weights::{
    HybridFusedFullQkv, HybridFusedLinearInputs, HybridFusedMlpGateUp, hybrid_linear_input_refs,
    mark_hybrid_linear_fused, store_split_hybrid_linear_fusion,
};

/// Concatenated native Gated DeltaNet input projection.
pub type FusedNativeLinearAttentionInputs =
    HybridFusedLinearInputs<DenseProjection, NativeLinearAttentionLayout>;

/// Native row offsets for interleaved `[q_proj; k_proj; v_proj]`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NativeFullAttentionQkvLayout {
    pub query_width: i32,
    pub key_width: i32,
    pub value_width: i32,
}

/// Concatenated native interleaved full-attention projection.
pub type FusedNativeFullAttentionQkv =
    HybridFusedFullQkv<DenseProjection, NativeFullAttentionQkvLayout>;

/// Concatenated `[gate_proj; up_proj]` projection for one dense SwiGLU MLP.
pub type FusedDenseMlpGateUp = HybridFusedMlpGateUp<DenseProjection>;

/// Fuses eligible sibling projections in one dense decoder layer in place.
pub fn fuse_decoder_layer_shared_projections(
    runtime: &MlxRuntime,
    layer: &mut DenseDecoderLayerWeights,
) -> Result<FusedProjectionCounts, MlxRuntimeError> {
    text_generation::layers::hybrid_weights::fuse_hybrid_decoder_layer(
        runtime,
        layer,
        fuse_native_linear_inputs,
        fuse_native_interleaved_qkv,
        fuse_mlp_gate_up,
    )
}

fn fuse_native_linear_inputs(
    runtime: &MlxRuntime,
    linear: &mut DenseLinearAttentionWeights,
) -> Result<Option<u64>, MlxRuntimeError> {
    let all_four_name = format!("{}+z+b+a", linear.qkv_projection.module_name);
    let input_refs = hybrid_linear_input_refs(linear);
    if let Some((combined, widths, padding)) =
        concat_bound_projections(runtime, &all_four_name, &input_refs)?
    {
        mark_linear_fused(linear);
        linear.fused_input_projections = Some(FusedNativeLinearAttentionInputs {
            combined,
            combined_rates: None,
            layout: NativeLinearAttentionLayout::all_four([
                widths[0], widths[1], widths[2], widths[3],
            ]),
        });
        return Ok(Some(padding));
    }
    let qkv_z_name = format!("{}+z", linear.qkv_projection.module_name);
    let Some((combined, qkv_widths, qkv_padding)) = concat_bound_projections(
        runtime,
        &qkv_z_name,
        &[&linear.qkv_projection, &linear.output_gate_projection],
    )?
    else {
        return Ok(None);
    };
    let rates_name = format!("{}+a", linear.update_rate_projection.module_name);
    let Some((combined_rates, rate_widths, rate_padding)) = concat_bound_projections(
        runtime,
        &rates_name,
        &[
            &linear.update_rate_projection,
            &linear.decay_interval_projection,
        ],
    )?
    else {
        return Ok(None);
    };
    let layout = NativeLinearAttentionLayout::split(
        [qkv_widths[0], qkv_widths[1]],
        [rate_widths[0], rate_widths[1]],
    );
    Ok(store_split_hybrid_linear_fusion(
        linear,
        combined,
        combined_rates,
        layout,
        qkv_padding,
        rate_padding,
        |proj| proj.storage = DenseProjectionStorage::FusedIntoParent,
    ))
}

fn mark_linear_fused(linear: &mut DenseLinearAttentionWeights) {
    mark_hybrid_linear_fused(linear, |proj| {
        proj.storage = DenseProjectionStorage::FusedIntoParent;
    });
}

fn fuse_native_interleaved_qkv(
    runtime: &MlxRuntime,
    full: &mut DenseFullAttentionWeights,
) -> Result<Option<u64>, MlxRuntimeError> {
    let fused_name = format!("{}+k+v", full.query_projection.module_name);
    let Some((combined, widths, padding)) = concat_bound_projections(
        runtime,
        &fused_name,
        &[
            &full.query_projection,
            &full.key_projection,
            &full.value_projection,
        ],
    )?
    else {
        return Ok(None);
    };
    full.query_projection.storage = DenseProjectionStorage::FusedIntoParent;
    full.key_projection.storage = DenseProjectionStorage::FusedIntoParent;
    full.value_projection.storage = DenseProjectionStorage::FusedIntoParent;
    full.fused_qkv_projection = Some(FusedNativeFullAttentionQkv {
        combined,
        layout: NativeFullAttentionQkvLayout {
            query_width: widths[0],
            key_width: widths[1],
            value_width: widths[2],
        },
    });
    Ok(Some(padding))
}

fn fuse_mlp_gate_up(
    runtime: &MlxRuntime,
    mlp: &mut DenseMlpWeights,
) -> Result<Option<u64>, MlxRuntimeError> {
    text_generation::layers::hybrid_weights::fuse_hybrid_mlp_gate_up(
        runtime,
        mlp,
        |proj| proj.module_name.as_str(),
        concat_bound_projections,
        |proj| proj.storage = DenseProjectionStorage::FusedIntoParent,
    )
}

fn concat_bound_projections(
    runtime: &MlxRuntime,
    fused_name: &str,
    projections: &[&DenseProjection],
) -> Result<Option<(DenseProjection, Vec<i32>, u64)>, MlxRuntimeError> {
    let mut views = Vec::with_capacity(projections.len());
    for proj in projections {
        let Some(bound) = proj.bound() else {
            return Ok(None);
        };
        views.push(bound.as_view());
    }
    let Some((fused_weights, widths, padding)) = concatenate_affine_weight_views(runtime, &views)?
    else {
        return Ok(None);
    };
    Ok(Some((
        DenseProjection::named(fused_name, fused_weights),
        widths,
        padding,
    )))
}
