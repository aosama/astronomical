//! Multifunction CoreML8 MIL document for Qwen4 `Mixer OUT` (`4,096 -> 2,048`)
//! Thermal Offload Mode on the Apple Neural Engine (issue #3661).
//!
//! Each decoder layer's output projection (`linear_attn.out_proj` on Gated
//! DeltaNet layers, `self_attn.o_proj` on sparse full-attention layers) is
//! emitted as a named function (`layer_00`, `layer_01`, ...) inside one
//! multifunction `.mlpackage` backed by a shared `weights/weight.bin`.
//! At `T = 512`, `DynW8` (`W8A8` per-channel signed `int8` weights with
//! dynamic per-token peak rescaling) packs all 40 Qwen4 layers into `0.31 GB`
//! while keeping every contraction part at `<= 2,048` channels inside ANE's
//! systolic sweet spot.

use thiserror::Error;

use super::mil_graph::MilGraphError;
use super::mil_multi_function::{MilMultiFunctionProgram, MultiFunctionInterfaces};
use super::package_layout::MlProgramPackageContents;
use super::w8a8_linear_projection::{
    DEFAULT_CONTRACTION_PART_WIDTH, LinearProjectionEncoding, LinearProjectionError,
    LinearWeightSource, append_linear_projection,
};
use crate::graph_interface::{GraphFeature, GraphInterface, GraphInterfaceError};

pub const MIXER_OUT_INPUT_NAME: &str = "x";
pub const MIXER_OUT_OUTPUT_NAME: &str = "y";
pub const DEFAULT_MIXER_OUT_TOKEN_COUNT: usize = 512;

/// Canonical multifunction entry point name for one decoder layer's `Mixer OUT` projection.
#[must_use]
pub fn mixer_out_function_name(layer_index: usize) -> String {
    format!("layer_{layer_index:02}")
}

/// Geometry of a `Mixer OUT` projection stack compiled for Apple Neural Engine offload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MixerOutShape {
    pub input_channels: usize,
    pub output_channels: usize,
    pub token_count: usize,
}

impl MixerOutShape {
    #[must_use]
    pub const fn new(input_channels: usize, output_channels: usize, token_count: usize) -> Self {
        Self {
            input_channels,
            output_channels,
            token_count,
        }
    }

    fn validate(self) -> Result<(), MixerOutError> {
        if self.input_channels == 0 || self.output_channels == 0 || self.token_count == 0 {
            return Err(MixerOutError::InvalidShape {
                reason: "input_channels, output_channels, and token_count must be positive",
            });
        }
        Ok(())
    }
}

/// Build options for a multifunction `Mixer OUT` Core ML package.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MixerOutBuildOptions {
    pub encoding: LinearProjectionEncoding,
    pub contraction_part_width: usize,
}

impl Default for MixerOutBuildOptions {
    fn default() -> Self {
        Self {
            encoding: LinearProjectionEncoding::DynamicW8A8,
            contraction_part_width: DEFAULT_CONTRACTION_PART_WIDTH,
        }
    }
}

impl MixerOutBuildOptions {
    #[must_use]
    pub const fn pre_scaled_w8a8() -> Self {
        Self {
            encoding: LinearProjectionEncoding::PreScaledW8A8,
            contraction_part_width: DEFAULT_CONTRACTION_PART_WIDTH,
        }
    }

    #[must_use]
    pub const fn dense_fp16() -> Self {
        Self {
            encoding: LinearProjectionEncoding::DenseFp16,
            contraction_part_width: DEFAULT_CONTRACTION_PART_WIDTH,
        }
    }

    pub(super) fn validate(self) -> Result<(), MixerOutError> {
        if self.contraction_part_width == 0 {
            return Err(MixerOutError::InvalidShape {
                reason: "contraction_part_width must be positive",
            });
        }
        Ok(())
    }
}

/// Why a multifunction `Mixer OUT` MIL package could not be constructed.
#[derive(Debug, Error)]
pub enum MixerOutError {
    #[error(transparent)]
    GraphInterface(#[from] GraphInterfaceError),
    #[error(transparent)]
    MilGraph(#[from] MilGraphError),
    #[error(transparent)]
    LinearProjection(#[from] LinearProjectionError),
    #[error("invalid Mixer OUT specification: {reason}")]
    InvalidShape { reason: &'static str },
}

/// Declared `GraphInterface` (`"x"` `[1, input_channels, 1, token_count]` ->
/// `"y"` `[1, output_channels, 1, token_count]`) shared by every layer function.
pub fn mixer_out_function_interface(shape: MixerOutShape) -> Result<GraphInterface, MixerOutError> {
    shape.validate()?;
    let input = GraphFeature::new(
        MIXER_OUT_INPUT_NAME,
        shape.input_channels,
        shape.token_count,
    )?;
    let output = GraphFeature::new(
        MIXER_OUT_OUTPUT_NAME,
        shape.output_channels,
        shape.token_count,
    )?;
    Ok(GraphInterface::new(vec![input], vec![output])?)
}

/// Builds one CoreML8 multifunction package containing every decoder layer in
/// `0..layer_weights_f32.len()` (`layer_00`, `layer_01`, ...).
pub fn mixer_out_multifunction_package(
    shape: MixerOutShape,
    layer_weights_f32: &[&[f32]],
    options: MixerOutBuildOptions,
) -> Result<(MultiFunctionInterfaces, MlProgramPackageContents), MixerOutError> {
    mixer_out_multifunction_package_for_layer_range(0, shape, layer_weights_f32, options)
}

/// Builds one CoreML8 multifunction package containing decoder layers
/// `start_layer_index..(start_layer_index + layer_weights_f32.len())`.
pub fn mixer_out_multifunction_package_for_layer_range(
    start_layer_index: usize,
    shape: MixerOutShape,
    layer_weights_f32: &[&[f32]],
    options: MixerOutBuildOptions,
) -> Result<(MultiFunctionInterfaces, MlProgramPackageContents), MixerOutError> {
    shape.validate()?;
    options.validate()?;
    if layer_weights_f32.is_empty() {
        return Err(MixerOutError::InvalidShape {
            reason: "at least one decoder layer weight slice is required",
        });
    }

    let mut program = MilMultiFunctionProgram::new();
    let default_function_name = mixer_out_function_name(start_layer_index);
    for (offset, weights_f32) in layer_weights_f32.iter().enumerate() {
        commit_linear_layer_function(
            &mut program,
            start_layer_index + offset,
            shape,
            weights_f32,
            options,
        )?;
    }
    Ok(program.finish(&default_function_name)?)
}

pub(super) fn commit_linear_layer_function(
    program: &mut MilMultiFunctionProgram,
    layer_index: usize,
    shape: MixerOutShape,
    weights_f32: &[f32],
    options: MixerOutBuildOptions,
) -> Result<(), MixerOutError> {
    let function_name = mixer_out_function_name(layer_index);
    let mut graph = program.start_function();
    let x_input = graph.input(GraphFeature::new(
        MIXER_OUT_INPUT_NAME,
        shape.input_channels,
        shape.token_count,
    )?);
    let y_output = append_linear_projection(
        &mut graph,
        &x_input,
        LinearWeightSource::F32(weights_f32),
        shape.output_channels,
        shape.input_channels,
        options.encoding,
        options.contraction_part_width,
    )?;
    graph.output(MIXER_OUT_OUTPUT_NAME, &y_output)?;
    program.commit_function(&function_name, graph)?;
    Ok(())
}

#[cfg(test)]
#[path = "mixer_out_tests.rs"]
mod tests;
