//! Apple Neural Engine runtime runner for multifunction `Mixer OUT` packages
//! (`layer_00`, `layer_01`, ..., issue #3661).
//!
//! Supports lazy or eager per-layer Core ML function loading, fail-closed
//! `MLComputePlan` placement verification, idle handle release back to `0`
//! wired surfaces, and multi-tile `[tile_count, channels, token_count]` fp16
//! execution with zero intermediate per-tile allocations.

use std::path::{Path, PathBuf};

use super::run_error::DecoderRunError;
use crate::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram, CoreMlTiledSurfacePair};
use crate::documents::mixer_out::{
    MIXER_OUT_INPUT_NAME, MIXER_OUT_OUTPUT_NAME, MixerOutShape, mixer_out_function_interface,
    mixer_out_function_name,
};
use crate::graph_interface::GraphInterface;

/// Per-stage microsecond breakdown of one multi-tile `Mixer OUT` execution
/// across Core ML IOSurface write, ANE prediction, and IOSurface readback.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MixerOutTileTimings {
    pub write_input_microseconds: u64,
    pub predict_microseconds: u64,
    pub read_output_microseconds: u64,
}

/// Runs a compiled `mixer_out.mlmodelc` multifunction package on the Apple Neural Engine.
pub struct MixerOutRunner {
    compiled_package_path: PathBuf,
    shape: MixerOutShape,
    layer_count: usize,
    compute_units: CoreMlComputeUnits,
    interface: GraphInterface,
    layer_programs: Vec<Option<CoreMlGraphProgram>>,
    /// Lazily allocated 2-slot ping-pong IOSurface pair shared across all
    /// layers so multi-tile execution hides host IOSurface memcpy behind ANE
    /// prediction using only 12 MiB total wired surface memory (#3661).
    ping_pong_surfaces: Option<CoreMlTiledSurfacePair>,
}

impl std::fmt::Debug for MixerOutRunner {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("MixerOutRunner")
            .field("compiled_package_path", &self.compiled_package_path)
            .field("shape", &self.shape)
            .field("layer_count", &self.layer_count)
            .field("loaded_layer_count", &self.loaded_layer_count())
            .finish()
    }
}

impl MixerOutRunner {
    /// Opens a compiled `mixer_out.mlmodelc` bundle without loading any layer
    /// functions yet (call [`Self::load_all_layers`] for eager warm load or
    /// let [`Self::project_layer_fp16_tiles`] load layers on demand).
    pub fn open(
        compiled_package_path: PathBuf,
        shape: MixerOutShape,
        layer_count: usize,
        compute_units: CoreMlComputeUnits,
    ) -> Result<Self, DecoderRunError> {
        if layer_count == 0 {
            return Err(DecoderRunError::MixerOut(
                "Mixer OUT runner requires at least one layer".to_owned(),
            ));
        }
        let interface = mixer_out_function_interface(shape)
            .map_err(|error| DecoderRunError::MixerOut(error.to_string()))?;
        let mut layer_programs = Vec::with_capacity(layer_count);
        for _ in 0..layer_count {
            layer_programs.push(None);
        }
        Ok(Self {
            compiled_package_path,
            shape,
            layer_count,
            compute_units,
            interface,
            layer_programs,
            ping_pong_surfaces: None,
        })
    }

    #[must_use]
    pub fn compiled_package_path(&self) -> &Path {
        &self.compiled_package_path
    }

    #[must_use]
    pub const fn shape(&self) -> MixerOutShape {
        self.shape
    }

    #[must_use]
    pub const fn layer_count(&self) -> usize {
        self.layer_count
    }

    /// Number of per-layer Core ML handles currently resident in memory.
    #[must_use]
    pub fn loaded_layer_count(&self) -> usize {
        self.layer_programs
            .iter()
            .filter(|slot| slot.is_some())
            .count()
    }

    /// Loads every layer function (`0..layer_count`) up front so the first
    /// prompt pays zero per-layer Core ML load latency.
    pub fn load_all_layers(&mut self) -> Result<(), DecoderRunError> {
        for layer_index in 0..self.layer_count {
            self.ensure_layer_loaded(layer_index)?;
        }
        Ok(())
    }

    /// Drops every resident layer handle, releasing its Core ML / ANE program
    /// slots and wired IOSurfaces immediately.
    pub fn release_loaded_layers(&mut self) -> usize {
        self.ping_pong_surfaces = None;
        let mut released_count = 0;
        for slot in &mut self.layer_programs {
            if slot.take().is_some() {
                released_count += 1;
            }
        }
        released_count
    }

    /// Queries Core ML `MLComputePlan` for `layer_index` and returns its full
    /// [`crate::core_ml::GraphPlacementReport`].
    pub fn layer_placement_report(
        &mut self,
        layer_index: usize,
    ) -> Result<crate::core_ml::GraphPlacementReport, DecoderRunError> {
        let program = self.ensure_layer_loaded(layer_index)?;
        Ok(program.placement_report()?)
    }

    /// Queries Core ML `MLComputePlan` for `layer_index` and returns
    /// `(operations_off_neural_engine, has_operation_on_gpu)`.
    pub fn verify_layer_placement(
        &mut self,
        layer_index: usize,
    ) -> Result<(usize, bool), DecoderRunError> {
        let report = self.layer_placement_report(layer_index)?;
        Ok((
            report.operations_off_neural_engine().len(),
            report.has_operation_on_gpu(),
        ))
    }

    /// Runs `tile_count` consecutive channel-major fp16 tiles for `layer_index`,
    /// writing outputs directly into caller-provided `output_tiles_fp16`
    /// (`tile_count * output_channels * token_count` elements) to avoid any
    /// intermediate copy before handing storage to MLX.
    pub fn project_layer_fp16_tiles_into(
        &mut self,
        layer_index: usize,
        channel_major_tiles_fp16: &[u16],
        tile_count: usize,
        output_tiles_fp16: &mut [u16],
    ) -> Result<MixerOutTileTimings, DecoderRunError> {
        let input_tile_elements = self.shape.input_channels * self.shape.token_count;
        let output_tile_elements = self.shape.output_channels * self.shape.token_count;
        let expected_input_elements = tile_count.saturating_mul(input_tile_elements);
        let expected_output_elements = tile_count.saturating_mul(output_tile_elements);
        if channel_major_tiles_fp16.len() != expected_input_elements {
            return Err(DecoderRunError::MixerOut(format!(
                "layer {layer_index} expected {expected_input_elements} fp16 input elements for {tile_count} tiles, got {}",
                channel_major_tiles_fp16.len()
            )));
        }
        if output_tiles_fp16.len() != expected_output_elements {
            return Err(DecoderRunError::MixerOut(format!(
                "layer {layer_index} expected {expected_output_elements} fp16 output elements for {tile_count} tiles, got {}",
                output_tiles_fp16.len()
            )));
        }
        if tile_count == 0 {
            return Ok(MixerOutTileTimings::default());
        }
        self.ensure_layer_loaded(layer_index)?;
        if self.ping_pong_surfaces.is_none() {
            self.ping_pong_surfaces = Some(CoreMlTiledSurfacePair::new(
                MIXER_OUT_INPUT_NAME,
                self.shape.input_channels,
                MIXER_OUT_OUTPUT_NAME,
                self.shape.output_channels,
                self.shape.token_count,
            )?);
        }
        if let Some(ping_pong) = self.ping_pong_surfaces.as_mut()
            && let Some(program) = self.layer_programs[layer_index].as_mut()
        {
            let pipeline = ping_pong.run_tiled_fp16(
                program,
                channel_major_tiles_fp16,
                output_tiles_fp16,
                tile_count,
            )?;
            return Ok(MixerOutTileTimings {
                write_input_microseconds: pipeline.write_input_nanoseconds / 1_000,
                predict_microseconds: pipeline.predict_nanoseconds / 1_000,
                read_output_microseconds: pipeline.read_output_nanoseconds / 1_000,
            });
        }
        Err(DecoderRunError::MixerOut(
            "Mixer OUT tiled surface pool unavailable".to_owned(),
        ))
    }

    /// Runs `tile_count` consecutive channel-major fp16 tiles for `layer_index`.
    ///
    /// - `channel_major_tiles_fp16` holds `tile_count * input_channels * token_count`
    ///   contiguous `u16` values (`[tile_count, input_channels, token_count]`).
    /// - `output_tiles_fp16` is resized to `tile_count * output_channels * token_count`
    ///   and filled in `[tile_count, output_channels, token_count]` order.
    pub fn project_layer_fp16_tiles(
        &mut self,
        layer_index: usize,
        channel_major_tiles_fp16: &[u16],
        tile_count: usize,
        output_tiles_fp16: &mut Vec<u16>,
    ) -> Result<(), DecoderRunError> {
        let output_tile_elements = self.shape.output_channels * self.shape.token_count;
        output_tiles_fp16.resize(tile_count.saturating_mul(output_tile_elements), 0);
        let _ = self.project_layer_fp16_tiles_into(
            layer_index,
            channel_major_tiles_fp16,
            tile_count,
            output_tiles_fp16.as_mut_slice(),
        )?;
        Ok(())
    }

    fn ensure_layer_loaded(
        &mut self,
        layer_index: usize,
    ) -> Result<&mut CoreMlGraphProgram, DecoderRunError> {
        if layer_index >= self.layer_count {
            return Err(DecoderRunError::MixerOut(format!(
                "layer index {layer_index} out of bounds for {} layers",
                self.layer_count
            )));
        }
        if self.layer_programs[layer_index].is_none() {
            let function_name = mixer_out_function_name(layer_index);
            let mut program = CoreMlGraphProgram::load_function(
                &self.compiled_package_path,
                Some(&function_name),
                self.interface.clone(),
                self.compute_units,
            )?;
            // Release per-layer IOSurfaces immediately so all 40 layers share
            // only the runner's 2-slot ping-pong pair (12 MiB vs 240+ MiB).
            program.release_default_surfaces();
            self.layer_programs[layer_index] = Some(program);
        }
        Ok(self.layer_programs[layer_index]
            .as_mut()
            .expect("layer program initialized above"))
    }
}

#[cfg(test)]
#[path = "mixer_out_runner_tests.rs"]
mod tests;
