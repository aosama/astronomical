//! Generic 1-lane hybrid decoder-layer weight containers and shared
//! traversal helpers reused by isolated dense text families (`qwen35-dense`
//! and `prism-ternary`).

use mlx_bridge::MlxArray;

/// Implemented by a family's projection wrapper so generic hybrid layer
/// structs can collect array references and mutable projection handles without
/// knowing about family-specific rotation or storage variants.
pub trait HybridProjectionHandle {
    fn append_array_references<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>);
}

/// Generic fused linear-attention projection bundle parameterized by
/// projection type `P` and row-layout descriptor `L`.
#[derive(Debug)]
pub struct HybridFusedLinearInputs<P, L> {
    pub layout: L,
    pub combined: P,
    pub combined_rates: Option<P>,
}

/// Generic fused full-attention `[q; k; v(; gate)]` bundle.
#[derive(Debug)]
pub struct HybridFusedFullQkv<P, L> {
    pub layout: L,
    pub combined: P,
}

/// Generic fused dense SwiGLU MLP `[gate; up]` bundle.
#[derive(Debug)]
pub struct HybridFusedMlpGateUp<P> {
    pub combined: P,
    pub gate_width: i32,
    pub up_width: i32,
}

/// Generic Gated DeltaNet linear-attention weights.
#[derive(Debug)]
pub struct HybridLinearAttentionWeights<P, L> {
    pub qkv_projection: P,
    pub output_gate_projection: P,
    pub update_rate_projection: P,
    pub decay_interval_projection: P,
    pub output_projection: P,
    pub fused_input_projections: Option<HybridFusedLinearInputs<P, L>>,
    pub convolution_weight: MlxArray,
    pub decay_interval_bias: MlxArray,
    pub decay_rate_logarithm: MlxArray,
    pub normalization_weight: MlxArray,
}

/// Generic GQA full-attention weights.
#[derive(Debug)]
pub struct HybridFullAttentionWeights<P, L> {
    pub query_projection: P,
    pub key_projection: P,
    pub value_projection: P,
    pub output_projection: P,
    pub fused_qkv_projection: Option<HybridFusedFullQkv<P, L>>,
    pub query_normalization_weight: MlxArray,
    pub key_normalization_weight: MlxArray,
}

/// Attention variant of one 1-lane hybrid decoder layer.
#[derive(Debug)]
pub enum HybridAttentionWeights<P, LL, FL> {
    Linear(HybridLinearAttentionWeights<P, LL>),
    Full(HybridFullAttentionWeights<P, FL>),
}

/// Generic dense SwiGLU MLP weights.
#[derive(Debug)]
pub struct HybridMlpWeights<P> {
    pub gate_projection: P,
    pub up_projection: P,
    pub down_projection: P,
    pub fused_gate_up_projection: Option<HybridFusedMlpGateUp<P>>,
}

/// Complete generic weights for one 1-lane hybrid decoder layer.
#[derive(Debug)]
pub struct HybridDecoderLayerWeights<P, LL, FL> {
    pub input_normalization_weight: MlxArray,
    pub post_attention_normalization_weight: MlxArray,
    pub attention_weights: HybridAttentionWeights<P, LL, FL>,
    pub mlp_weights: HybridMlpWeights<P>,
}

impl<P: HybridProjectionHandle, LL, FL> HybridDecoderLayerWeights<P, LL, FL> {
    pub fn append_array_references<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        arrays.push(&self.input_normalization_weight);
        arrays.push(&self.post_attention_normalization_weight);
        match &self.attention_weights {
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
        self.mlp_weights
            .gate_projection
            .append_array_references(arrays);
        self.mlp_weights
            .up_projection
            .append_array_references(arrays);
        self.mlp_weights
            .down_projection
            .append_array_references(arrays);
        if let Some(fused) = &self.mlp_weights.fused_gate_up_projection {
            fused.combined.append_array_references(arrays);
        }
    }

    pub fn collect_projections_mut(&mut self) -> Vec<&mut P> {
        let mut projections = Vec::with_capacity(9);
        match &mut self.attention_weights {
            HybridAttentionWeights::Linear(linear) => {
                projections.push(&mut linear.qkv_projection);
                projections.push(&mut linear.output_gate_projection);
                projections.push(&mut linear.update_rate_projection);
                projections.push(&mut linear.decay_interval_projection);
                projections.push(&mut linear.output_projection);
                if let Some(fused) = &mut linear.fused_input_projections {
                    projections.push(&mut fused.combined);
                    if let Some(rates) = &mut fused.combined_rates {
                        projections.push(rates);
                    }
                }
            }
            HybridAttentionWeights::Full(full) => {
                projections.push(&mut full.query_projection);
                projections.push(&mut full.key_projection);
                projections.push(&mut full.value_projection);
                projections.push(&mut full.output_projection);
                if let Some(fused) = &mut full.fused_qkv_projection {
                    projections.push(&mut fused.combined);
                }
            }
        }
        projections.push(&mut self.mlp_weights.gate_projection);
        projections.push(&mut self.mlp_weights.up_projection);
        projections.push(&mut self.mlp_weights.down_projection);
        if let Some(fused) = &mut self.mlp_weights.fused_gate_up_projection {
            projections.push(&mut fused.combined);
        }
        projections
    }
}

/// Fuses a hybrid SwiGLU MLP's `gate` and `up` sibling projections in place
/// using the caller's concatenation function and fused-storage marker.
pub fn fuse_hybrid_mlp_gate_up<P>(
    runtime: &runtime_integration::MlxRuntime,
    mlp: &mut HybridMlpWeights<P>,
    module_name: impl FnOnce(&P) -> &str,
    concat: impl FnOnce(
        &runtime_integration::MlxRuntime,
        &str,
        &[&P],
    ) -> Result<Option<(P, Vec<i32>, u64)>, runtime_integration::MlxRuntimeError>,
    mark_fused: impl Fn(&mut P),
) -> Result<Option<u64>, runtime_integration::MlxRuntimeError> {
    let fused_name = format!("{}+up", module_name(&mlp.gate_projection));
    let Some((combined, widths, padding)) = concat(
        runtime,
        &fused_name,
        &[&mlp.gate_projection, &mlp.up_projection],
    )?
    else {
        return Ok(None);
    };
    mark_fused(&mut mlp.gate_projection);
    mark_fused(&mut mlp.up_projection);
    mlp.fused_gate_up_projection = Some(HybridFusedMlpGateUp {
        combined,
        gate_width: widths[0],
        up_width: widths[1],
    });
    Ok(Some(padding))
}

/// Fuses a hybrid decoder layer's linear/full attention and dense MLP
/// siblings and tallies the resulting [`FusedProjectionCounts`].
pub fn fuse_hybrid_decoder_layer<P, LL, FL>(
    runtime: &runtime_integration::MlxRuntime,
    layer: &mut HybridDecoderLayerWeights<P, LL, FL>,
    fuse_linear: impl FnOnce(
        &runtime_integration::MlxRuntime,
        &mut HybridLinearAttentionWeights<P, LL>,
    ) -> Result<Option<u64>, runtime_integration::MlxRuntimeError>,
    fuse_full: impl FnOnce(
        &runtime_integration::MlxRuntime,
        &mut HybridFullAttentionWeights<P, FL>,
    ) -> Result<Option<u64>, runtime_integration::MlxRuntimeError>,
    fuse_mlp: impl FnOnce(
        &runtime_integration::MlxRuntime,
        &mut HybridMlpWeights<P>,
    ) -> Result<Option<u64>, runtime_integration::MlxRuntimeError>,
) -> Result<
    model_primitives::affine_concatenation::FusedProjectionCounts,
    runtime_integration::MlxRuntimeError,
> {
    let mut counts = model_primitives::affine_concatenation::FusedProjectionCounts::default();
    match &mut layer.attention_weights {
        HybridAttentionWeights::Linear(linear) => {
            if let Some(padding) = fuse_linear(runtime, linear)? {
                counts.linear_attention_layers += 1;
                counts.added_padding_bytes = counts.added_padding_bytes.saturating_add(padding);
            }
        }
        HybridAttentionWeights::Full(full) => {
            if let Some(padding) = fuse_full(runtime, full)? {
                counts.full_attention_layers += 1;
                counts.added_padding_bytes = counts.added_padding_bytes.saturating_add(padding);
            }
        }
    }
    if let Some(padding) = fuse_mlp(runtime, &mut layer.mlp_weights)? {
        counts.dense_mlp_layers += 1;
        counts.added_padding_bytes = counts.added_padding_bytes.saturating_add(padding);
    }
    Ok(counts)
}

/// Fuses every decoder layer in `layers` using the caller's layer-fusion
/// callback and accumulates total [`FusedProjectionCounts`].
pub fn fuse_all_hybrid_layers<L>(
    runtime: &runtime_integration::MlxRuntime,
    layers: &mut [L],
    mut fuse_layer: impl FnMut(
        &runtime_integration::MlxRuntime,
        &mut L,
    ) -> Result<
        model_primitives::affine_concatenation::FusedProjectionCounts,
        runtime_integration::MlxRuntimeError,
    >,
) -> Result<
    model_primitives::affine_concatenation::FusedProjectionCounts,
    runtime_integration::MlxRuntimeError,
> {
    let mut totals = model_primitives::affine_concatenation::FusedProjectionCounts::default();
    for layer in layers {
        totals.add_assign(fuse_layer(runtime, layer)?);
    }
    Ok(totals)
}

/// Marks a hybrid linear-attention layer's four input projections as fused
/// into their parent matrix.
pub fn mark_hybrid_linear_fused<P, L>(
    linear: &mut HybridLinearAttentionWeights<P, L>,
    mut mark_fused: impl FnMut(&mut P),
) {
    mark_fused(&mut linear.qkv_projection);
    mark_fused(&mut linear.output_gate_projection);
    mark_fused(&mut linear.update_rate_projection);
    mark_fused(&mut linear.decay_interval_projection);
}

/// Returns the four linear-attention input projections in native
/// `[in_proj_qkv, in_proj_z, in_proj_b, in_proj_a]` order.
#[must_use]
pub fn hybrid_linear_input_refs<P, L>(linear: &HybridLinearAttentionWeights<P, L>) -> [&P; 4] {
    [
        &linear.qkv_projection,
        &linear.output_gate_projection,
        &linear.update_rate_projection,
        &linear.decay_interval_projection,
    ]
}

/// Records split `[qkv; z]` + `[b; a]` fused linear-attention projections on
/// `linear` and returns the combined padding bytes.
pub fn store_split_hybrid_linear_fusion<P, L>(
    linear: &mut HybridLinearAttentionWeights<P, L>,
    combined: P,
    combined_rates: P,
    layout: L,
    qkv_padding: u64,
    rate_padding: u64,
    mark_fused: impl FnMut(&mut P),
) -> Option<u64> {
    mark_hybrid_linear_fused(linear, mark_fused);
    linear.fused_input_projections = Some(HybridFusedLinearInputs {
        combined,
        combined_rates: Some(combined_rates),
        layout,
    });
    Some(qkv_padding.saturating_add(rate_padding))
}

/// Borrowed resident decoder-layer weights for one forward step.
pub enum ResidentLayerWeightGuard<'model, L> {
    Resident(&'model L),
}

impl<'model, L> ResidentLayerWeightGuard<'model, L> {
    #[must_use]
    pub const fn layer(&self) -> &L {
        match self {
            Self::Resident(layer) => layer,
        }
    }
}

/// Converts every eligible projection in a hybrid decoder layer into register
/// order using the caller's single-projection conversion function.
pub fn convert_hybrid_layer_projections<P: HybridProjectionHandle, LL, FL>(
    runtime: &runtime_integration::MlxRuntime,
    kernels: &model_primitives::row_batched_matmul::RowBatchedMatmulKernels,
    layer: &mut HybridDecoderLayerWeights<P, LL, FL>,
    mut convert_one: impl FnMut(
        &runtime_integration::MlxRuntime,
        &model_primitives::row_batched_matmul::RowBatchedMatmulKernels,
        &mut P,
    ) -> Result<usize, crate::execution_error::TextExecutionError>,
) -> Result<usize, crate::execution_error::TextExecutionError> {
    let mut converted_count = 0;
    for projection in layer.collect_projections_mut() {
        converted_count += convert_one(runtime, kernels, projection)?;
    }
    Ok(converted_count)
}

/// Converts one affine projection extracted by `extract` into register order
/// and writes it back with `store`, returning `1` if converted or `0` otherwise.
pub fn convert_single_hybrid_projection<P, C>(
    runtime: &runtime_integration::MlxRuntime,
    kernels: &model_primitives::row_batched_matmul::RowBatchedMatmulKernels,
    projection: &mut P,
    extract: impl FnOnce(
        &P,
    ) -> Option<(
        &model_primitives::affine_concatenation::OwnedAffineWeights,
        C,
    )>,
    store: impl FnOnce(&mut P, model_primitives::row_batched_matmul::RegisterOrderedWeight, C),
    map_error: impl FnOnce(
        model_primitives::row_batched_matmul::RowBatchedProjectionError,
    ) -> crate::execution_error::TextExecutionError,
) -> Result<usize, crate::execution_error::TextExecutionError> {
    let Some((affine, context)) = extract(projection) else {
        return Ok(0);
    };
    let Some(converted) =
        model_primitives::row_batched_matmul::try_convert_owned_affine_to_register_order(
            runtime, kernels, affine,
        )
        .map_err(map_error)?
    else {
        return Ok(0);
    };
    store(projection, converted, context);
    Ok(1)
}
