//! Apple Neural Engine runner for heterogeneous multifunction `Attention-IN`
//! packages (`layer_00`..`layer_39`, e.g., `2,048 -> 12,352` on GDN layers and
//! `2,048 -> 9,216` on full-attention layers, issue #3662).
//!
//! Shares one 2-slot ping-pong `CoreMlTiledSurfacePair` per unique output width
//! (only two pairs across all 40 Qwen4 layers) while releasing per-layer
//! default IOSurfaces on load so wired surface memory stays compact.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::mixer_out_runner::{
    MixerOutTileTimings, TiledFp16LayerRunner, TiledFp16Run, count_loaded_program_slots,
    execute_tiled_fp16_pair, impl_multifunction_layer_loading, load_multifunction_layer_program,
    load_multifunction_layer_slot, new_empty_program_slots, release_program_slots,
    validate_tiled_fp16_buffers, verify_program_placement,
};
use super::parallel_layer_loading::{
    DEFAULT_PARALLEL_LAYER_LOAD_CONCURRENCY, load_layer_slots_parallel,
};
use super::run_error::DecoderRunError;
use crate::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram, CoreMlTiledSurfacePair};
use crate::documents::attention_in::attention_in_layer_interface;
use crate::documents::mixer_out::{MIXER_OUT_INPUT_NAME, MIXER_OUT_OUTPUT_NAME, MixerOutShape};

/// Runs a compiled heterogeneous `attn_in.mlmodelc` multifunction package on ANE.
pub struct AttentionInRunner {
    compiled_package_path: PathBuf,
    input_channels: usize,
    token_count: usize,
    layer_output_channels: Vec<usize>,
    compute_units: CoreMlComputeUnits,
    layer_programs: Vec<Option<CoreMlGraphProgram>>,
    /// One shared 2-slot ping-pong IOSurface pair per distinct output width.
    ping_pong_by_output_channels: BTreeMap<usize, CoreMlTiledSurfacePair>,
}

impl std::fmt::Debug for AttentionInRunner {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AttentionInRunner")
            .field("compiled_package_path", &self.compiled_package_path)
            .field("input_channels", &self.input_channels)
            .field("token_count", &self.token_count)
            .field("layer_count", &self.layer_output_channels.len())
            .field("loaded_layer_count", &self.loaded_layer_count())
            .finish()
    }
}

impl AttentionInRunner {
    /// Opens a compiled heterogeneous `attn_in.mlmodelc` bundle lazily.
    pub fn open(
        compiled_package_path: PathBuf,
        input_channels: usize,
        token_count: usize,
        layer_output_channels: Vec<usize>,
        compute_units: CoreMlComputeUnits,
    ) -> Result<Self, DecoderRunError> {
        if input_channels == 0 || token_count == 0 || layer_output_channels.is_empty() {
            return Err(DecoderRunError::AttentionIn(
                "Attention-IN runner requires positive input_channels, token_count, and layers"
                    .to_owned(),
            ));
        }
        if layer_output_channels.contains(&0) {
            return Err(DecoderRunError::AttentionIn(
                "every Attention-IN layer must have positive output_channels".to_owned(),
            ));
        }
        let layer_count = layer_output_channels.len();
        Ok(Self {
            compiled_package_path,
            input_channels,
            token_count,
            layer_output_channels,
            compute_units,
            layer_programs: new_empty_program_slots(layer_count),
            ping_pong_by_output_channels: BTreeMap::new(),
        })
    }

    #[must_use]
    pub fn compiled_bundle_path(&self) -> &Path {
        &self.compiled_package_path
    }

    #[must_use]
    pub const fn input_channels(&self) -> usize {
        self.input_channels
    }

    #[must_use]
    pub const fn token_count(&self) -> usize {
        self.token_count
    }

    #[must_use]
    pub fn layer_count(&self) -> usize {
        self.layer_output_channels.len()
    }

    #[must_use]
    pub fn layer_output_channels(&self, layer_index: usize) -> Option<usize> {
        self.layer_output_channels.get(layer_index).copied()
    }

    /// Releases every resident layer handle and shared ping-pong IOSurface pair.
    pub fn release_loaded_layers(&mut self) -> usize {
        self.ping_pong_by_output_channels.clear();
        release_program_slots(&mut self.layer_programs)
    }

    /// Queries Core ML `MLComputePlan` for `layer_index` and returns
    /// `(operations_off_neural_engine, has_operation_on_gpu)`.
    pub fn verify_layer_placement(
        &mut self,
        layer_index: usize,
    ) -> Result<(usize, bool), DecoderRunError> {
        verify_program_placement(self.ensure_layer_loaded(layer_index)?)
    }

    /// Runs `run.tile_count` consecutive channel-major fp16 tiles for
    /// `run.layer_index`, writing outputs directly into `run.output_tiles_fp16`.
    pub fn project_heterogeneous_layer_tiles_into(
        &mut self,
        run: TiledFp16Run<'_>,
    ) -> Result<MixerOutTileTimings, DecoderRunError> {
        let output_channels = self.require_layer_output_channels(run.layer_index)?;
        let shape = MixerOutShape::new(self.input_channels, output_channels, self.token_count);
        validate_tiled_fp16_buffers(
            run.layer_index,
            shape,
            run.tile_count,
            run.input_tiles_fp16.len(),
            run.output_tiles_fp16.len(),
        )
        .map_err(DecoderRunError::AttentionIn)?;
        if run.tile_count == 0 {
            return Ok(MixerOutTileTimings::default());
        }
        self.ensure_layer_loaded(run.layer_index)?;
        if !self
            .ping_pong_by_output_channels
            .contains_key(&output_channels)
        {
            let pair = CoreMlTiledSurfacePair::new(
                MIXER_OUT_INPUT_NAME,
                self.input_channels,
                MIXER_OUT_OUTPUT_NAME,
                output_channels,
                self.token_count,
            )?;
            self.ping_pong_by_output_channels
                .insert(output_channels, pair);
        }
        let ping_pong = self
            .ping_pong_by_output_channels
            .get_mut(&output_channels)
            .ok_or_else(|| {
                DecoderRunError::AttentionIn("Attention-IN tiled surface unavailable".to_owned())
            })?;
        let program = self.layer_programs[run.layer_index]
            .as_mut()
            .expect("layer program initialized above");
        execute_tiled_fp16_pair(
            ping_pong,
            program,
            run.input_tiles_fp16,
            run.output_tiles_fp16,
            run.tile_count,
        )
    }

    fn require_layer_output_channels(&self, layer_index: usize) -> Result<usize, DecoderRunError> {
        self.layer_output_channels(layer_index).ok_or_else(|| {
            DecoderRunError::AttentionIn(format!(
                "layer index {layer_index} out of bounds for {} layers",
                self.layer_output_channels.len()
            ))
        })
    }

    fn layer_interface_builder(
        &self,
    ) -> impl Fn(usize) -> Result<crate::graph_interface::GraphInterface, DecoderRunError> + Sync + use<>
    {
        let input_channels = self.input_channels;
        let token_count = self.token_count;
        let layer_output_channels = self.layer_output_channels.clone();
        move |layer_index| {
            let output_channels =
                layer_output_channels
                    .get(layer_index)
                    .copied()
                    .ok_or_else(|| {
                        DecoderRunError::AttentionIn(format!(
                            "layer index {layer_index} out of bounds for {} layers",
                            layer_output_channels.len()
                        ))
                    })?;
            attention_in_layer_interface(input_channels, output_channels, token_count)
                .map_err(|error| DecoderRunError::AttentionIn(error.to_string()))
        }
    }

    fn ensure_layer_loaded(
        &mut self,
        layer_index: usize,
    ) -> Result<&mut CoreMlGraphProgram, DecoderRunError> {
        let output_channels = self.require_layer_output_channels(layer_index)?;
        let input_channels = self.input_channels;
        let token_count = self.token_count;
        load_multifunction_layer_slot(
            &mut self.layer_programs[layer_index],
            &self.compiled_package_path,
            layer_index,
            || {
                attention_in_layer_interface(input_channels, output_channels, token_count)
                    .map_err(|error| DecoderRunError::AttentionIn(error.to_string()))
            },
            self.compute_units,
        )
    }
}

impl_multifunction_layer_loading!(AttentionInRunner);

impl TiledFp16LayerRunner for AttentionInRunner {
    fn run_tiled_fp16(
        &mut self,
        run: TiledFp16Run<'_>,
    ) -> Result<MixerOutTileTimings, DecoderRunError> {
        self.project_heterogeneous_layer_tiles_into(run)
    }
}

#[cfg(test)]
#[path = "attention_in_runner_tests.rs"]
mod tests;
