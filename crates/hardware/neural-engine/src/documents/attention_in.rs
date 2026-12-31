//! Multifunction CoreML8 MIL document for heterogeneous Qwen4 `Attention-IN`
//! projections (`2,048 -> 12,352` on Gated DeltaNet layers and `2,048 -> 9,216`
//! on sparse full-attention layers) on the Apple Neural Engine (issue #3662).
//!
//! Packing all 40 decoder layers (`layer_00`..`layer_39`) into one multifunction
//! `.mlpackage` backed by a shared `weights/weight.bin` keeps total loaded ANE
//! handles at `40` (or `80` beside `shared_expert.mlpackage`), staying well under
//! macOS's `~119` process-wide ANE program slot ceiling while offloading `33.2%`
//! of Qwen4 text-prefill FLOPs (`37.3%` combined with `Shared Expert`).

use super::mil_multi_function::{MilMultiFunctionProgram, MultiFunctionInterfaces};
use super::mixer_out::{
    MixerOutBuildOptions, MixerOutError, MixerOutShape, commit_linear_layer_function,
    mixer_out_function_interface, mixer_out_function_name,
};
use super::package_layout::MlProgramPackageContents;
use crate::graph_interface::GraphInterface;

/// Build options for a heterogeneous multifunction `Attention-IN` Core ML package.
pub type AttentionInBuildOptions = MixerOutBuildOptions;

/// Why a multifunction `Attention-IN` MIL package could not be constructed.
pub type AttentionInError = MixerOutError;

/// One decoder layer's `Attention-IN` projection shape and row-major weights.
#[derive(Clone, Copy, Debug)]
pub struct AttentionInLayerSpec<'weights> {
    pub layer_index: usize,
    pub output_channels: usize,
    pub weights_f32: &'weights [f32],
}

/// Declared `GraphInterface` for one `Attention-IN` layer (`"x"` `[1, input_channels, 1, T]`
/// -> `"y"` `[1, output_channels, 1, T]`).
pub fn attention_in_layer_interface(
    input_channels: usize,
    output_channels: usize,
    token_count: usize,
) -> Result<GraphInterface, AttentionInError> {
    mixer_out_function_interface(MixerOutShape::new(
        input_channels,
        output_channels,
        token_count,
    ))
}

/// Builds one CoreML8 multifunction package containing every layer in `layers`
/// (`layer_00`, `layer_01`, ...), allowing each layer to declare its own
/// `output_channels` (e.g. `12,352` for GDN and `9,216` for sparse full attention).
pub fn attention_in_multifunction_package(
    input_channels: usize,
    token_count: usize,
    layers: &[AttentionInLayerSpec<'_>],
    options: AttentionInBuildOptions,
) -> Result<(MultiFunctionInterfaces, MlProgramPackageContents), AttentionInError> {
    if input_channels == 0 || token_count == 0 {
        return Err(MixerOutError::InvalidShape {
            reason: "input_channels and token_count must be positive",
        });
    }
    options.validate()?;
    if layers.is_empty() {
        return Err(MixerOutError::InvalidShape {
            reason: "at least one Attention-IN layer is required",
        });
    }

    let mut program = MilMultiFunctionProgram::new();
    let default_function_name = mixer_out_function_name(layers[0].layer_index);
    for layer in layers {
        let shape = MixerOutShape::new(input_channels, layer.output_channels, token_count);
        if layer.output_channels == 0 {
            return Err(MixerOutError::InvalidShape {
                reason: "layer output_channels must be positive",
            });
        }
        commit_linear_layer_function(
            &mut program,
            layer.layer_index,
            shape,
            layer.weights_f32,
            options,
        )?;
    }
    Ok(program.finish(&default_function_name)?)
}

#[cfg(test)]
#[path = "attention_in_tests.rs"]
mod tests;
