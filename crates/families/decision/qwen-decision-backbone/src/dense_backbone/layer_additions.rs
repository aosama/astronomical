//! Low-rank linear add-on weights and differentiable recurrence slot held by
//! [`super::DenseQwenModel`] during trained serving and whole-model training.

use std::rc::Rc;

use mlx_bridge::MlxArray;
use model_primitives::adapter_target::AdapterTarget;
use model_primitives::gated_delta::differentiable_gated_delta::DifferentiableGatedDelta;
use model_primitives::linear_adapters::LinearAdapters;
use text_generation::execution_error::TextExecutionError;

use super::weights::{
    DenseAffineWeight, DenseAttentionWeights, DenseDecoderLayerWeights, DenseProjection,
};

/// Add-on weights and optional differentiable Gated DeltaNet recurrence active
/// on a [`super::DenseQwenModel`] forward pass.
pub struct DenseLayerAdditions {
    /// Add-ons keyed by the shipped module name of each dense projection.
    pub adapters: LinearAdapters,
    /// Present only while a training pass builds its backward graph.
    pub differentiable_recurrence: Option<Rc<DifferentiableGatedDelta>>,
}

impl std::fmt::Debug for DenseLayerAdditions {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DenseLayerAdditions")
            .field("has_adapters", &!self.adapters.is_empty())
            .field(
                "has_differentiable_recurrence",
                &self.differentiable_recurrence.is_some(),
            )
            .finish()
    }
}

/// Enumerates every dense projection target per decoder layer in exact forward
/// order so checkpointed backward recomputation pairs arrays with the exact
/// targets that produced them.
pub(super) fn adapter_targets_by_layer(
    layers: &[DenseDecoderLayerWeights],
) -> Result<Vec<Vec<AdapterTarget>>, TextExecutionError> {
    let mut targets_by_layer = Vec::with_capacity(layers.len());
    for layer_weights in layers {
        let mut layer_projections: Vec<&DenseProjection> = Vec::with_capacity(8);
        match &layer_weights.attention {
            DenseAttentionWeights::Linear(linear) => layer_projections.extend([
                &linear.in_proj_qkv,
                &linear.in_proj_z,
                &linear.in_proj_b,
                &linear.in_proj_a,
                &linear.out_proj,
            ]),
            DenseAttentionWeights::Full(full) => {
                layer_projections.extend([&full.q_proj, &full.k_proj, &full.v_proj, &full.o_proj])
            }
        }
        layer_projections.extend([
            &layer_weights.mlp.gate_proj,
            &layer_weights.mlp.up_proj,
            &layer_weights.mlp.down_proj,
        ]);
        let mut layer_targets = Vec::with_capacity(layer_projections.len());
        for projection in layer_projections {
            layer_targets.push(adapter_target_of(projection));
        }
        targets_by_layer.push(layer_targets);
    }
    Ok(targets_by_layer)
}

fn adapter_target_of(projection: &DenseProjection) -> AdapterTarget {
    let (output_width, input_width) = match &projection.weight {
        DenseAffineWeight::Unquantized(weight) => {
            let weight_shape = weight.shape();
            (weight_shape[0], weight_shape[1])
        }
        DenseAffineWeight::Quantized(quantized) => {
            let packed_shape = quantized.packed_weight.shape();
            (packed_shape[0], packed_shape[1] * 32 / quantized.bits)
        }
    };
    AdapterTarget {
        name: projection.module_name.clone(),
        input_width: input_width as usize,
        output_width: output_width as usize,
    }
}

/// Applies the projection's bound linear weight and adds any active add-on.
pub(super) fn project_with_optional_add_on(
    runtime: &runtime_integration::MlxRuntime,
    layer_additions: Option<&DenseLayerAdditions>,
    activations: &MlxArray,
    projection: &DenseProjection,
) -> Result<MlxArray, TextExecutionError> {
    let base_output = projection.weight.project_rows(runtime, activations)?;
    let Some(layer_additions) = layer_additions else {
        return Ok(base_output);
    };
    Ok(layer_additions.adapters.adapted_output(
        runtime,
        &projection.module_name,
        activations,
        base_output,
    )?)
}

/// Slices `[start..end]` along the last axis of `input`.
pub(super) fn slice_last_axis(
    runtime: &runtime_integration::MlxRuntime,
    input: &MlxArray,
    start: i32,
    end: i32,
) -> Result<MlxArray, runtime_integration::MlxRuntimeError> {
    let shape = input.shape();
    let mut starts = vec![0_i32; shape.len()];
    let mut stops = shape.to_vec();
    let strides = vec![1_i32; shape.len()];
    let last_axis = shape.len() - 1;
    starts[last_axis] = start;
    stops[last_axis] = end;
    Ok(runtime.slice(input, &starts, &stops, &strides)?)
}
