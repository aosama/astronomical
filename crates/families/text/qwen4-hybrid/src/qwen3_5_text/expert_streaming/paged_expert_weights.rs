//! Converts bounded SafeTensors tensors into one streamed expert-layer owner.
//!
//! The generic bounded reader returns arrays by manifest-local tensor name. This
//! module is where those names acquire Qwen semantics. It consumes every required
//! gate, up, and down projection component into one owner that can be temporary
//! for a forward or retained as a complete warm layer.
//!
//! Unquantized and affine-quantized layers deliberately take different
//! branches. Quantized execution requires the packed weight *and* its exact
//! scale, bias, bit width, and group size; dropping or synthesizing any
//! component would alter model precision.

use std::collections::HashMap;

use mlx_bridge::MlxArray;

use super::expert_pager::{ExpertPagingError, Qwen3_5PagedExpertWeights};
use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights;
use engine_core::expert_paging::{
    QuantizationMode, QuantizedExpertLayerPlan, QuantizedTensorSource,
};

pub(super) fn build_paged_expert_weights(
    loaded_tensors: &mut HashMap<String, MlxArray>,
    layer_plan: &QuantizedExpertLayerPlan,
) -> Result<Qwen3_5PagedExpertWeights, ExpertPagingError> {
    // `take_projection` removes ownership from the map. Construction therefore
    // either returns one self-contained page or drops all partially taken arrays
    // on error; no incomplete page can escape.
    let gate_projection = take_projection(loaded_tensors, layer_plan, "gate_proj")?;
    let up_projection = take_projection(loaded_tensors, layer_plan, "up_proj")?;
    let down_projection = take_projection(loaded_tensors, layer_plan, "down_proj")?;
    Ok(Qwen3_5PagedExpertWeights {
        gate_projection,
        up_projection,
        down_projection,
        single_expert_views: std::rc::Rc::new(std::cell::OnceCell::new()),
    })
}

fn take_projection(
    loaded_tensors: &mut HashMap<String, MlxArray>,
    layer_plan: &QuantizedExpertLayerPlan,
    projection_name: &str,
) -> Result<Qwen3_5AffineWeights, ExpertPagingError> {
    let quantization_mode = layer_plan.quantization_mode_for_projection(projection_name);
    match quantization_mode {
        QuantizationMode::Unquantized => {
            take_unquantized_projection(loaded_tensors, projection_name)
        }
        QuantizationMode::Affine => {
            take_affine_projection(loaded_tensors, layer_plan, projection_name)
        }
    }
}

fn take_unquantized_projection(
    loaded_tensors: &mut HashMap<String, MlxArray>,
    projection_name: &str,
) -> Result<Qwen3_5AffineWeights, ExpertPagingError> {
    // Native projections have no affine side tensors. Looking for scales or
    // biases here would reject a valid mixed OptiQ source representation.
    let weight = take_tensor(loaded_tensors, &format!("{projection_name}.weight"))?;
    Ok(Qwen3_5AffineWeights::Unquantized { weight })
}

fn take_affine_projection(
    loaded_tensors: &mut HashMap<String, MlxArray>,
    layer_plan: &QuantizedExpertLayerPlan,
    projection_name: &str,
) -> Result<Qwen3_5AffineWeights, ExpertPagingError> {
    // The weight's validated source profile is authoritative for bit width and
    // group size. Never infer these values from filenames or model identity.
    let affine_weight_source =
        require_projection_tensor_source(layer_plan, projection_name, "weight", "quantization")?;
    Ok(Qwen3_5AffineWeights::Quantized {
        packed_weight: take_tensor(loaded_tensors, &format!("{projection_name}.weight"))?,
        quantization_scales: take_tensor(loaded_tensors, &format!("{projection_name}.scales"))?,
        quantization_biases: take_tensor(loaded_tensors, &format!("{projection_name}.biases"))?,
        quantization_bits: affine_weight_source.quantization_bits,
        quantization_group_size: affine_weight_source.quantization_group_size,
    })
}

/// The validated source of one projection's `tensor_parameter_name` tensor,
/// or the runtime error naming the missing `metadata_kind` metadata.
fn require_projection_tensor_source<'plan>(
    layer_plan: &'plan QuantizedExpertLayerPlan,
    projection_name: &str,
    tensor_parameter_name: &str,
    metadata_kind: &str,
) -> Result<&'plan QuantizedTensorSource, ExpertPagingError> {
    layer_plan
        .tensor_sources
        .iter()
        .find(|tensor_source| {
            tensor_source.projection_name == projection_name
                && tensor_source.parameter_name == tensor_parameter_name
        })
        .ok_or_else(|| ExpertPagingError::Runtime {
            description: format!(
                "layer plan is missing {projection_name} {metadata_kind} metadata"
            ),
        })
}

fn take_tensor(
    loaded_tensors: &mut HashMap<String, MlxArray>,
    tensor_name: &str,
) -> Result<MlxArray, ExpertPagingError> {
    loaded_tensors
        .remove(tensor_name)
        .ok_or_else(|| ExpertPagingError::Runtime {
            description: format!("streamed expert layer is missing {tensor_name}"),
        })
}

#[cfg(test)]
#[path = "paged_expert_weights_tests.rs"]
mod paged_expert_weights_tests;
