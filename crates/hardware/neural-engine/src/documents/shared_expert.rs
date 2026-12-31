//! Multifunction CoreML8 MIL document for Qwen4 `Shared Expert MLP`
//! (`2,048 -> 512 -> 2,048` + scalar `shared_expert_gate`) on the Apple Neural
//! Engine (issue #3662).
//!
//! Phase 0 real-checkpoint hardware audits (PR #3627) established that at
//! `T = 512`, plain **FP16** (`0.23 GB` across 40 layers, `18` ANE ops/layer,
//! fused `gate + up` `1x1 conv`, `accurate_silu`, `accurate_sigmoid`) beats
//! `DynW8` on compute latency (`0.43 ms` vs `0.44 ms/layer`), cold load
//! (`-33%`), and single-layer cosine (`0.999976` vs `0.999103`), while
//! achieving `32/32` exact greedy argmax parity and running universally on
//! Apple Silicon M1–M5.
//!
//! Never replace `accurate_silu` with built-in MIL `silu`: CoreML8 fuses
//! `W8A8` conv outputs into built-in `silu` incorrectly (`cosine ~ 0.015`),
//! and built-in FP16 `silu`/`sigmoid` use coarse LUTs (`4.6%` error).

use super::decoder_layer::accurate_activations::{accurate_sigmoid, accurate_silu};
use super::mil_graph::MilGraph;
use super::mil_graph_operations::BinaryOperation;
use super::mil_multi_function::{MilMultiFunctionProgram, MultiFunctionInterfaces};
use super::mixer_out::{
    MIXER_OUT_INPUT_NAME, MIXER_OUT_OUTPUT_NAME, MixerOutBuildOptions, MixerOutError,
    MixerOutShape, mixer_out_function_interface, mixer_out_function_name,
};
use super::package_layout::MlProgramPackageContents;
use super::w8a8_linear_projection::{
    LinearProjectionEncoding, LinearWeightSource, append_linear_projection,
};
use crate::graph_interface::{GraphFeature, GraphInterface};

/// Build options for a multifunction `Shared Expert` Core ML package.
pub type SharedExpertBuildOptions = MixerOutBuildOptions;

/// Why a multifunction `Shared Expert` MIL package could not be constructed.
pub type SharedExpertError = MixerOutError;

/// Geometry of a Qwen4 `Shared Expert` stack compiled for Apple Neural Engine execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedExpertShape {
    pub hidden_channels: usize,
    pub intermediate_channels: usize,
    pub token_count: usize,
}

impl SharedExpertShape {
    #[must_use]
    pub const fn new(
        hidden_channels: usize,
        intermediate_channels: usize,
        token_count: usize,
    ) -> Self {
        Self {
            hidden_channels,
            intermediate_channels,
            token_count,
        }
    }

    fn validate(self) -> Result<(), SharedExpertError> {
        if self.hidden_channels == 0 || self.intermediate_channels == 0 || self.token_count == 0 {
            return Err(MixerOutError::InvalidShape {
                reason: "hidden_channels, intermediate_channels, and token_count must be positive",
            });
        }
        Ok(())
    }
}

/// Dequantized row-major weights for one decoder layer's Shared Expert MLP.
#[derive(Clone, Copy, Debug)]
pub struct SharedExpertLayerWeights<'weights> {
    /// `[intermediate_channels, hidden_channels]`
    pub gate_projection_f32: &'weights [f32],
    /// `[intermediate_channels, hidden_channels]`
    pub up_projection_f32: &'weights [f32],
    /// `[hidden_channels, intermediate_channels]`
    pub down_projection_f32: &'weights [f32],
    /// `[1, hidden_channels]`
    pub output_gate_projection_f32: &'weights [f32],
}

/// Declared `GraphInterface` (`"x"` `[1, hidden, 1, token_count]` ->
/// `"y"` `[1, hidden, 1, token_count]`) shared by every layer function.
pub fn shared_expert_function_interface(
    shape: SharedExpertShape,
) -> Result<GraphInterface, SharedExpertError> {
    shape.validate()?;
    mixer_out_function_interface(MixerOutShape::new(
        shape.hidden_channels,
        shape.hidden_channels,
        shape.token_count,
    ))
}

/// Builds one CoreML8 multifunction package containing every decoder layer's
/// gated Shared Expert MLP (`layer_00`, `layer_01`, ...).
pub fn shared_expert_multifunction_package(
    shape: SharedExpertShape,
    layer_weights: &[SharedExpertLayerWeights<'_>],
    options: SharedExpertBuildOptions,
) -> Result<(MultiFunctionInterfaces, MlProgramPackageContents), SharedExpertError> {
    shape.validate()?;
    options.validate()?;
    if layer_weights.is_empty() {
        return Err(MixerOutError::InvalidShape {
            reason: "at least one decoder layer is required",
        });
    }

    let mut program = MilMultiFunctionProgram::new();
    let default_function_name = mixer_out_function_name(0);
    for (layer_index, weights) in layer_weights.iter().enumerate() {
        let function_name = mixer_out_function_name(layer_index);
        let mut graph = program.start_function();
        build_shared_expert_layer_graph(&mut graph, shape, weights, options)?;
        program.commit_function(&function_name, graph)?;
    }
    Ok(program.finish(&default_function_name)?)
}

fn validate_shared_expert_layer_weights(
    shape: SharedExpertShape,
    weights: &SharedExpertLayerWeights<'_>,
) -> Result<usize, SharedExpertError> {
    let expected_gate_up = shape.intermediate_channels * shape.hidden_channels;
    let lengths_valid = weights.gate_projection_f32.len() == expected_gate_up
        && weights.up_projection_f32.len() == expected_gate_up
        && weights.down_projection_f32.len() == expected_gate_up
        && weights.output_gate_projection_f32.len() == shape.hidden_channels;
    if !lengths_valid {
        return Err(MixerOutError::InvalidShape {
            reason: "shared expert projection weight length does not match shape",
        });
    }
    Ok(expected_gate_up)
}

fn build_shared_expert_layer_graph(
    graph: &mut MilGraph,
    shape: SharedExpertShape,
    weights: &SharedExpertLayerWeights<'_>,
    options: SharedExpertBuildOptions,
) -> Result<(), SharedExpertError> {
    let expected_gate_up = validate_shared_expert_layer_weights(shape, weights)?;

    let input = graph.input(GraphFeature::new(
        MIXER_OUT_INPUT_NAME,
        shape.hidden_channels,
        shape.token_count,
    )?);
    // Fuse gate + up into one wider 1x1 conv (2 * intermediate_channels) so
    // ANE reads `input` once and runs half as many conv segments.
    let mut fused_gate_up = Vec::with_capacity(expected_gate_up * 2);
    fused_gate_up.extend_from_slice(weights.gate_projection_f32);
    fused_gate_up.extend_from_slice(weights.up_projection_f32);
    let gate_up = append_linear_projection(
        graph,
        &input,
        LinearWeightSource::F32(&fused_gate_up),
        shape.intermediate_channels * 2,
        shape.hidden_channels,
        options.encoding,
        options.contraction_part_width,
    )?;
    let gate = graph.slice_axis(&gate_up, 1, 0, shape.intermediate_channels)?;
    let up = graph.slice_axis(
        &gate_up,
        1,
        shape.intermediate_channels,
        shape.intermediate_channels,
    )?;
    let activated_gate = accurate_silu(graph, &gate)?;
    let swiglu = graph.binary(BinaryOperation::Multiply, &activated_gate, &up)?;
    let down = append_linear_projection(
        graph,
        &swiglu,
        LinearWeightSource::F32(weights.down_projection_f32),
        shape.hidden_channels,
        shape.intermediate_channels,
        options.encoding,
        options.contraction_part_width,
    )?;
    // Keep the tiny 1-row scalar output gate in DenseFp16 even if the MLP uses
    // W8A8 so its single channel never suffers INT8 scale rounding.
    let output_gate_logit = append_linear_projection(
        graph,
        &input,
        LinearWeightSource::F32(weights.output_gate_projection_f32),
        1,
        shape.hidden_channels,
        LinearProjectionEncoding::DenseFp16,
        options.contraction_part_width,
    )?;
    let output_gate_scale = accurate_sigmoid(graph, &output_gate_logit)?;
    let gated_output = graph.binary(BinaryOperation::Multiply, &down, &output_gate_scale)?;
    graph.output(MIXER_OUT_OUTPUT_NAME, &gated_output)?;
    Ok(())
}

#[cfg(test)]
#[path = "shared_expert_tests.rs"]
mod tests;
