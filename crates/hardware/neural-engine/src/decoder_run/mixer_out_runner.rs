//! Apple Neural Engine runtime runner for multifunction `Mixer OUT` packages
//! (`layer_00`, `layer_01`, ..., issue #3661).
//!
//! Supports lazy or eager per-layer Core ML function loading, fail-closed
//! `MLComputePlan` placement verification, idle handle release back to `0`
//! wired surfaces, and multi-tile `[tile_count, channels, token_count]` fp16
//! execution with zero intermediate per-tile allocations.

use std::path::{Path, PathBuf};

use super::parallel_layer_loading::{
    DEFAULT_PARALLEL_LAYER_LOAD_CONCURRENCY, load_layer_slots_parallel,
};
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

/// Parameters for one multi-tile fp16 execution through [`TiledFp16LayerRunner`].
pub struct TiledFp16Run<'a> {
    pub layer_index: usize,
    pub input_tiles_fp16: &'a [u16],
    pub tile_count: usize,
    pub output_tiles_fp16: &'a mut [u16],
}

/// Shared multi-tile channel-major fp16 execution and lifecycle interface
/// implemented by uniform ([`MixerOutRunner`]) and heterogeneous
/// ([`super::attention_in_runner::AttentionInRunner`]) Apple Neural Engine
/// prefill runners.
pub trait TiledFp16LayerRunner {
    fn run_tiled_fp16(
        &mut self,
        run: TiledFp16Run<'_>,
    ) -> Result<MixerOutTileTimings, DecoderRunError>;

    fn load_all_layers_parallel_boxed(
        &mut self,
        max_concurrency: usize,
        on_layer_loaded: &mut dyn FnMut(usize, usize),
    ) -> Result<(), DecoderRunError>;

    fn verify_layer_placement_slot(
        &mut self,
        layer_index: usize,
    ) -> Result<(usize, bool), DecoderRunError>;

    fn release_loaded_layer_slots(&mut self) -> usize;

    fn current_loaded_layer_count(&self) -> usize;
}

/// Shares `loaded_layer_count`, `load_layer`, `load_all_layers`, and
/// `load_all_layers_with_progress` across multifunction ANE layer runners so
/// uniform (`MixerOutRunner`) and heterogeneous (`AttentionInRunner`) runners
/// never drift or duplicate lifecycle boilerplate (#3682).
macro_rules! impl_multifunction_layer_loading {
    ($runner_ty:ty) => {
        impl $runner_ty {
            /// Number of per-layer Core ML handles currently resident in memory.
            #[must_use]
            pub fn loaded_layer_count(&self) -> usize {
                count_loaded_program_slots(&self.layer_programs)
            }

            /// Loads a single layer function (`layer_index`) into memory if not yet resident.
            pub fn load_layer(&mut self, layer_index: usize) -> Result<(), DecoderRunError> {
                let _ = self.ensure_layer_loaded(layer_index)?;
                Ok(())
            }

            /// Loads every layer function (`0..layer_count`) up front using
            /// bounded parallel worker threads so the first prompt pays zero
            /// per-layer Core ML load latency (#3691).
            pub fn load_all_layers(&mut self) -> Result<(), DecoderRunError> {
                self.load_all_layers_with_progress(|_, _| {})
            }

            /// Loads every layer function (`0..layer_count`) up front using
            /// [`DEFAULT_PARALLEL_LAYER_LOAD_CONCURRENCY`] worker threads and
            /// invokes `on_layer_loaded(completed_layers, total_layers)`
            /// monotonically on the caller thread (#3682, #3691).
            pub fn load_all_layers_with_progress(
                &mut self,
                on_layer_loaded: impl FnMut(usize, usize),
            ) -> Result<(), DecoderRunError> {
                self.load_all_layers_parallel_with_progress(
                    DEFAULT_PARALLEL_LAYER_LOAD_CONCURRENCY,
                    on_layer_loaded,
                )
            }

            /// Loads every layer function (`0..layer_count`) using up to
            /// `max_concurrency` worker threads (#3691).
            pub fn load_all_layers_parallel_with_progress(
                &mut self,
                max_concurrency: usize,
                on_layer_loaded: impl FnMut(usize, usize),
            ) -> Result<(), DecoderRunError> {
                let compiled_package_path = self.compiled_package_path.clone();
                let compute_units = self.compute_units;
                let build_interface = self.layer_interface_builder();
                load_layer_slots_parallel(
                    &mut self.layer_programs,
                    max_concurrency,
                    |layer_index| {
                        load_multifunction_layer_program(
                            &compiled_package_path,
                            layer_index,
                            build_interface(layer_index)?,
                            compute_units,
                        )
                    },
                    on_layer_loaded,
                )
            }
        }
    };
}
pub(super) use impl_multifunction_layer_loading;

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
        Ok(Self {
            compiled_package_path,
            shape,
            layer_count,
            compute_units,
            interface,
            layer_programs: new_empty_program_slots(layer_count),
            ping_pong_surfaces: None,
        })
    }

    /// Opens a compiled `mixer_out.mlmodelc` bundle on `CpuAndNeuralEngine`.
    pub fn open_ane(
        compiled_package_path: PathBuf,
        shape: MixerOutShape,
        layer_count: usize,
    ) -> Result<Self, DecoderRunError> {
        Self::open(
            compiled_package_path,
            shape,
            layer_count,
            CoreMlComputeUnits::CpuAndNeuralEngine,
        )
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

    /// Drops every resident layer handle, releasing its Core ML / ANE program
    /// slots and wired IOSurfaces immediately.
    pub fn release_loaded_layers(&mut self) -> usize {
        self.ping_pong_surfaces = None;
        release_program_slots(&mut self.layer_programs)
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
        validate_tiled_fp16_buffers(
            layer_index,
            self.shape,
            tile_count,
            channel_major_tiles_fp16.len(),
            output_tiles_fp16.len(),
        )
        .map_err(DecoderRunError::MixerOut)?;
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
            return execute_tiled_fp16_pair(
                ping_pong,
                program,
                channel_major_tiles_fp16,
                output_tiles_fp16,
                tile_count,
            );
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

    fn layer_interface_builder(
        &self,
    ) -> impl Fn(usize) -> Result<GraphInterface, DecoderRunError> + Sync + use<> {
        let interface = self.interface.clone();
        move |_layer_index| Ok(interface.clone())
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
        let interface = self.interface.clone();
        load_multifunction_layer_slot(
            &mut self.layer_programs[layer_index],
            &self.compiled_package_path,
            layer_index,
            || Ok(interface),
            self.compute_units,
        )
    }
}

macro_rules! impl_tiled_fp16_layer_runner {
    ($runner:ty, |$self_arg:ident, $run_arg:ident| $run_body:expr) => {
        impl TiledFp16LayerRunner for $runner {
            fn run_tiled_fp16(
                &mut self,
                $run_arg: TiledFp16Run<'_>,
            ) -> Result<MixerOutTileTimings, DecoderRunError> {
                let $self_arg = self;
                $run_body
            }

            fn load_all_layers_parallel_boxed(
                &mut self,
                max_concurrency: usize,
                on_layer_loaded: &mut dyn FnMut(usize, usize),
            ) -> Result<(), DecoderRunError> {
                self.load_all_layers_parallel_with_progress(max_concurrency, |done, total| {
                    on_layer_loaded(done, total);
                })
            }

            fn verify_layer_placement_slot(
                &mut self,
                layer_index: usize,
            ) -> Result<(usize, bool), DecoderRunError> {
                self.verify_layer_placement(layer_index)
            }

            fn release_loaded_layer_slots(&mut self) -> usize {
                self.release_loaded_layers()
            }

            fn current_loaded_layer_count(&self) -> usize {
                self.loaded_layer_count()
            }
        }
    };
}
pub(super) use impl_tiled_fp16_layer_runner;

impl_tiled_fp16_layer_runner!(MixerOutRunner, |runner, run| {
    runner.project_layer_fp16_tiles_into(
        run.layer_index,
        run.input_tiles_fp16,
        run.tile_count,
        run.output_tiles_fp16,
    )
});

pub(super) fn new_empty_program_slots(layer_count: usize) -> Vec<Option<CoreMlGraphProgram>> {
    std::iter::repeat_with(|| None).take(layer_count).collect()
}

pub(super) fn count_loaded_program_slots(slots: &[Option<CoreMlGraphProgram>]) -> usize {
    slots.iter().filter(|slot| slot.is_some()).count()
}

pub(super) fn verify_program_placement(
    program: &mut CoreMlGraphProgram,
) -> Result<(usize, bool), DecoderRunError> {
    let report = program.placement_report()?;
    Ok((
        report.operations_off_neural_engine().len(),
        report.has_operation_on_gpu(),
    ))
}

pub(super) fn load_multifunction_layer_program(
    compiled_package_path: &Path,
    layer_index: usize,
    interface: GraphInterface,
    compute_units: CoreMlComputeUnits,
) -> Result<CoreMlGraphProgram, DecoderRunError> {
    let function_name = mixer_out_function_name(layer_index);
    let mut program = CoreMlGraphProgram::load_function(
        compiled_package_path,
        Some(&function_name),
        interface,
        compute_units,
    )?;
    // Release per-layer IOSurfaces immediately so all layers share only
    // the runner's 2-slot ping-pong pair (12 MiB vs 240+ MiB).
    program.release_default_surfaces();
    Ok(program)
}

pub(super) fn load_multifunction_layer_slot<'a, F>(
    slot: &'a mut Option<CoreMlGraphProgram>,
    compiled_package_path: &Path,
    layer_index: usize,
    build_interface: F,
    compute_units: CoreMlComputeUnits,
) -> Result<&'a mut CoreMlGraphProgram, DecoderRunError>
where
    F: FnOnce() -> Result<GraphInterface, DecoderRunError>,
{
    if slot.is_none() {
        let program = load_multifunction_layer_program(
            compiled_package_path,
            layer_index,
            build_interface()?,
            compute_units,
        )?;
        *slot = Some(program);
    }
    Ok(slot.as_mut().expect("layer program initialized above"))
}

impl_multifunction_layer_loading!(MixerOutRunner);

pub(super) fn release_program_slots(slots: &mut [Option<CoreMlGraphProgram>]) -> usize {
    let mut released_count = 0;
    for slot in slots {
        if slot.take().is_some() {
            released_count += 1;
        }
    }
    released_count
}

pub(super) fn validate_tiled_fp16_buffers(
    layer_index: usize,
    shape: MixerOutShape,
    tile_count: usize,
    actual_input_len: usize,
    actual_output_len: usize,
) -> Result<(), String> {
    let expected_input = tile_count
        .saturating_mul(shape.input_channels)
        .saturating_mul(shape.token_count);
    let expected_output = tile_count
        .saturating_mul(shape.output_channels)
        .saturating_mul(shape.token_count);
    if actual_input_len != expected_input {
        return Err(format!(
            "layer {layer_index} expected {expected_input} fp16 input elements for {tile_count} tiles, got {actual_input_len}"
        ));
    }
    if actual_output_len != expected_output {
        return Err(format!(
            "layer {layer_index} expected {expected_output} fp16 output elements for {tile_count} tiles, got {actual_output_len}"
        ));
    }
    Ok(())
}

pub(super) fn execute_tiled_fp16_pair(
    ping_pong: &mut CoreMlTiledSurfacePair,
    program: &mut CoreMlGraphProgram,
    channel_major_tiles_fp16: &[u16],
    output_tiles_fp16: &mut [u16],
    tile_count: usize,
) -> Result<MixerOutTileTimings, DecoderRunError> {
    let pipeline = ping_pong.run_tiled_fp16(
        program,
        channel_major_tiles_fp16,
        output_tiles_fp16,
        tile_count,
    )?;
    Ok(MixerOutTileTimings {
        write_input_microseconds: pipeline.write_input_nanoseconds / 1_000,
        predict_microseconds: pipeline.predict_nanoseconds / 1_000,
        read_output_microseconds: pipeline.read_output_nanoseconds / 1_000,
    })
}

#[cfg(test)]
#[path = "mixer_out_runner_tests.rs"]
mod tests;
