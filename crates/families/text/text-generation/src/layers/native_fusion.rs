//! Native `[in_proj_qkv; in_proj_z; in_proj_b; in_proj_a]` linear-attention and
//! interleaved `[q_proj; k_proj; v_proj]` full-attention fusion layouts and
//! concatenation helpers shared by `qwen35-dense` and `qwen35-moe`.
//!
//! Distinct from Qwen4 ANE `[qkv; b; a; z]` order and de-interleaved `q_gate`.

use mlx_bridge::MlxArray;
use model_primitives::affine_concatenation::{
    FusedLinearAttentionLayout, OwnedAffineWeights, concatenate_affine_weight_views,
};
use model_primitives::row_batched_matmul::{
    RegisterOrderedWeight, dequantize_register_ordered_rows,
};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::hybrid_weights::{
    HybridAttentionWeights, HybridFullAttentionWeights, HybridFusedFullQkv,
    HybridFusedLinearInputs, HybridLinearAttentionWeights, HybridProjectionHandle,
    hybrid_linear_input_refs, mark_hybrid_linear_fused, store_split_hybrid_linear_fusion,
};

/// Native row offsets for fused Gated DeltaNet inputs ordered
/// `[in_proj_qkv; in_proj_z; in_proj_b; in_proj_a]`.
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

/// Native row offsets for interleaved `[q_proj; k_proj; v_proj]`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NativeFullAttentionQkvLayout {
    pub query_width: i32,
    pub key_width: i32,
    pub value_width: i32,
}

crate::impl_hybrid_attention_layouts!(
    linear = NativeLinearAttentionLayout,
    full = NativeFullAttentionQkvLayout,
    full_gate_offset = |_layout| None,
    full_gate_width = 0
);

/// Physical storage of a native (unrotated) affine linear projection.
#[derive(Debug)]
pub enum NativeAffineProjectionStorage {
    Bound(OwnedAffineWeights),
    RegisterOrdered(RegisterOrderedWeight),
    FusedIntoParent,
}

/// One native linear projection wrapping [`OwnedAffineWeights`] and optional
/// M5 register-ordered storage.
#[derive(Debug)]
pub struct NativeAffineProjection {
    pub module_name: String,
    pub storage: NativeAffineProjectionStorage,
}

impl NativeAffineProjection {
    #[must_use]
    pub fn named(module_name: &str, weights: OwnedAffineWeights) -> Self {
        Self {
            module_name: module_name.to_owned(),
            storage: NativeAffineProjectionStorage::Bound(weights),
        }
    }

    #[must_use]
    pub fn bound(&self) -> Option<&OwnedAffineWeights> {
        match &self.storage {
            NativeAffineProjectionStorage::Bound(weights) => Some(weights),
            NativeAffineProjectionStorage::RegisterOrdered(_)
            | NativeAffineProjectionStorage::FusedIntoParent => None,
        }
    }

    pub fn append_array_references<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        match &self.storage {
            NativeAffineProjectionStorage::Bound(weights) => {
                weights.append_array_references(arrays);
            }
            NativeAffineProjectionStorage::RegisterOrdered(converted) => {
                arrays.push(&converted.codes);
                arrays.push(&converted.scale_bias_words);
            }
            NativeAffineProjectionStorage::FusedIntoParent => {}
        }
    }

    /// Dequantizes requested output rows for dynamic draft-shortlist verification.
    pub fn dequantized_rows(
        &self,
        runtime: &MlxRuntime,
        row_ids: &[i32],
        restore_operation: &'static str,
    ) -> Option<Result<MlxArray, MlxRuntimeError>> {
        match &self.storage {
            NativeAffineProjectionStorage::Bound(weights) => {
                Some(weights.dequantize_rows(runtime, row_ids))
            }
            NativeAffineProjectionStorage::RegisterOrdered(converted) => Some(
                dequantize_register_ordered_rows(runtime, converted, row_ids, restore_operation),
            ),
            NativeAffineProjectionStorage::FusedIntoParent => None,
        }
    }
}

impl HybridProjectionHandle for NativeAffineProjection {
    fn append_array_references<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        NativeAffineProjection::append_array_references(self, arrays);
    }
}

/// Appends every MLX array referenced by a hybrid layer's linear or full
/// attention block.
pub fn append_hybrid_attention_array_references<'weights, P: HybridProjectionHandle, LL, FL>(
    attention: &'weights HybridAttentionWeights<P, LL, FL>,
    arrays: &mut Vec<&'weights MlxArray>,
) {
    match attention {
        HybridAttentionWeights::Linear(linear) => {
            linear.qkv_projection.append_array_references(arrays);
            linear
                .output_gate_projection
                .append_array_references(arrays);
            linear
                .update_rate_projection
                .append_array_references(arrays);
            linear
                .decay_interval_projection
                .append_array_references(arrays);
            linear.output_projection.append_array_references(arrays);
            if let Some(fused) = &linear.fused_input_projections {
                fused.combined.append_array_references(arrays);
                if let Some(rates) = &fused.combined_rates {
                    rates.append_array_references(arrays);
                }
            }
            arrays.push(&linear.convolution_weight);
            arrays.push(&linear.decay_interval_bias);
            arrays.push(&linear.decay_rate_logarithm);
            arrays.push(&linear.normalization_weight);
        }
        HybridAttentionWeights::Full(full) => {
            full.query_projection.append_array_references(arrays);
            full.key_projection.append_array_references(arrays);
            full.value_projection.append_array_references(arrays);
            full.output_projection.append_array_references(arrays);
            if let Some(fused) = &full.fused_qkv_projection {
                fused.combined.append_array_references(arrays);
            }
            arrays.push(&full.query_normalization_weight);
            arrays.push(&full.key_normalization_weight);
        }
    }
}

/// Appends every MLX array referenced by a slice of [`OwnedAffineWeights`].
pub fn append_owned_affine_slices<'weights>(
    projections: &[&'weights OwnedAffineWeights],
    arrays: &mut Vec<&'weights MlxArray>,
) {
    for projection in projections {
        projection.append_array_references(arrays);
    }
}

/// Converts one bound [`NativeAffineProjection`] into M5 register order when
/// eligible.
pub fn convert_native_projection_to_register_order(
    runtime: &MlxRuntime,
    kernels: &model_primitives::row_batched_matmul::RowBatchedMatmulKernels,
    projection: &mut NativeAffineProjection,
    error_operation: &'static str,
) -> Result<usize, crate::execution_error::TextExecutionError> {
    super::hybrid_weights::convert_single_hybrid_projection(
        runtime,
        kernels,
        projection,
        |proj| proj.bound().map(|weights| (weights, ())),
        |proj, converted, ()| {
            proj.storage = NativeAffineProjectionStorage::RegisterOrdered(converted)
        },
        |error| {
            crate::execution_error::TextExecutionError::from(MlxRuntimeError::RuntimeOperation {
                operation: error_operation,
                description: error.to_string(),
            })
        },
    )
}

/// Concatenates compatible bound projections into a single named parent matrix.
pub fn concat_native_bound_projections<P>(
    runtime: &MlxRuntime,
    fused_name: &str,
    projections: &[&P],
    borrow_bound: impl Fn(&P) -> Option<&OwnedAffineWeights>,
    wrap_named: impl FnOnce(&str, OwnedAffineWeights) -> P,
) -> Result<Option<(P, Vec<i32>, u64)>, MlxRuntimeError> {
    let mut views = Vec::with_capacity(projections.len());
    for proj in projections {
        let Some(bound) = borrow_bound(proj) else {
            return Ok(None);
        };
        views.push(bound.as_view());
    }
    let Some((fused_weights, widths, padding)) = concatenate_affine_weight_views(runtime, &views)?
    else {
        return Ok(None);
    };
    Ok(Some((
        wrap_named(fused_name, fused_weights),
        widths,
        padding,
    )))
}

/// Fuses native linear-attention sibling inputs into `[qkv; z; b; a]` when all
/// four share quantization, else split `[qkv; z]` + `[b; a]`.
pub fn fuse_native_linear_inputs<P>(
    runtime: &MlxRuntime,
    linear: &mut HybridLinearAttentionWeights<P, NativeLinearAttentionLayout>,
    module_name: impl Fn(&P) -> &str,
    borrow_bound: impl Fn(&P) -> Option<&OwnedAffineWeights>,
    wrap_named: impl Fn(&str, OwnedAffineWeights) -> P,
    mark_fused: impl Fn(&mut P),
) -> Result<Option<u64>, MlxRuntimeError> {
    let all_four_name = format!("{}+z+b+a", module_name(&linear.qkv_projection));
    let input_refs = hybrid_linear_input_refs(linear);
    if let Some((combined, widths, padding)) = concat_native_bound_projections(
        runtime,
        &all_four_name,
        &input_refs,
        &borrow_bound,
        &wrap_named,
    )? {
        mark_hybrid_linear_fused(linear, &mark_fused);
        linear.fused_input_projections = Some(HybridFusedLinearInputs {
            combined,
            combined_rates: None,
            layout: NativeLinearAttentionLayout::all_four([
                widths[0], widths[1], widths[2], widths[3],
            ]),
        });
        return Ok(Some(padding));
    }
    let qkv_z_name = format!("{}+z", module_name(&linear.qkv_projection));
    let Some((combined, qkv_widths, qkv_padding)) = concat_native_bound_projections(
        runtime,
        &qkv_z_name,
        &[&linear.qkv_projection, &linear.output_gate_projection],
        &borrow_bound,
        &wrap_named,
    )?
    else {
        return Ok(None);
    };
    let rates_name = format!("{}+a", module_name(&linear.update_rate_projection));
    let Some((combined_rates, rate_widths, rate_padding)) = concat_native_bound_projections(
        runtime,
        &rates_name,
        &[
            &linear.update_rate_projection,
            &linear.decay_interval_projection,
        ],
        &borrow_bound,
        &wrap_named,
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
        mark_fused,
    ))
}

/// Fuses native interleaved full-attention `[q_proj; k_proj; v_proj]`.
pub fn fuse_native_interleaved_qkv<P>(
    runtime: &MlxRuntime,
    full: &mut HybridFullAttentionWeights<P, NativeFullAttentionQkvLayout>,
    module_name: impl Fn(&P) -> &str,
    borrow_bound: impl Fn(&P) -> Option<&OwnedAffineWeights>,
    wrap_named: impl FnOnce(&str, OwnedAffineWeights) -> P,
    mark_fused: impl Fn(&mut P),
) -> Result<Option<u64>, MlxRuntimeError> {
    let fused_name = format!("{}+k+v", module_name(&full.query_projection));
    let Some((combined, widths, padding)) = concat_native_bound_projections(
        runtime,
        &fused_name,
        &[
            &full.query_projection,
            &full.key_projection,
            &full.value_projection,
        ],
        borrow_bound,
        wrap_named,
    )?
    else {
        return Ok(None);
    };
    mark_fused(&mut full.query_projection);
    mark_fused(&mut full.key_projection);
    mark_fused(&mut full.value_projection);
    full.fused_qkv_projection = Some(HybridFusedFullQkv {
        combined,
        layout: NativeFullAttentionQkvLayout {
            query_width: widths[0],
            key_width: widths[1],
            value_width: widths[2],
        },
    });
    Ok(Some(padding))
}

/// Fuses eligible sibling attention projections in one native hybrid layer.
pub fn fuse_native_attention_layer<P>(
    runtime: &MlxRuntime,
    attention: &mut HybridAttentionWeights<
        P,
        NativeLinearAttentionLayout,
        NativeFullAttentionQkvLayout,
    >,
    module_name: impl Fn(&P) -> &str,
    borrow_bound: impl Fn(&P) -> Option<&OwnedAffineWeights>,
    wrap_named: impl Fn(&str, OwnedAffineWeights) -> P,
    mark_fused: impl Fn(&mut P),
) -> Result<model_primitives::affine_concatenation::FusedProjectionCounts, MlxRuntimeError> {
    let mut counts = model_primitives::affine_concatenation::FusedProjectionCounts::default();
    let (target, padding) = match attention {
        HybridAttentionWeights::Linear(linear) => (
            &mut counts.linear_attention_layers,
            fuse_native_linear_inputs(
                runtime,
                linear,
                module_name,
                borrow_bound,
                wrap_named,
                mark_fused,
            )?,
        ),
        HybridAttentionWeights::Full(full) => (
            &mut counts.full_attention_layers,
            fuse_native_interleaved_qkv(
                runtime,
                full,
                module_name,
                borrow_bound,
                wrap_named,
                mark_fused,
            )?,
        ),
    };
    if let Some(bytes) = padding {
        *target += 1;
        counts.added_padding_bytes = counts.added_padding_bytes.saturating_add(bytes);
    }
    Ok(counts)
}

/// Wraps a [`model_primitives::row_batched_matmul::RowBatchedProjectionError`]
/// into a [`crate::execution_error::TextExecutionError`] tagged with `operation`.
#[must_use]
pub fn native_projection_error(
    operation: &'static str,
    error: model_primitives::row_batched_matmul::RowBatchedProjectionError,
) -> crate::execution_error::TextExecutionError {
    crate::execution_error::TextExecutionError::from(MlxRuntimeError::RuntimeOperation {
        operation,
        description: error.to_string(),
    })
}
