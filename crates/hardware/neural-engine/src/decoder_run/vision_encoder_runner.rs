//! Pure Apple Neural Engine Vision Transformer runner with lazy per-bucket
//! loading and exact padding-mask isolation.
//!
//! Each patch-count bucket (`patches_256`, `patches_576`, `patches_1024`, ...)
//! is loaded on demand the first time an image selects it, so text-only
//! sessions spend zero load time and zero memory on the vision tower.

use std::path::{Path, PathBuf};

use super::run_error::DecoderRunError;
use super::vision_position_table::{
    VisionPositionTable, write_vision_rotary_tables_fp16_with_variant,
};
use crate::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram};
use crate::documents::vision_tower::{
    VISION_ATTENTION_MASK_NAME, VISION_EMBEDDINGS_OUTPUT_NAME, VISION_MASKED_ATTENTION_SCORE,
    VISION_PATCH_INPUTS_NAME, VISION_POSITION_EMBEDDINGS_NAME, VISION_ROTARY_COSINES_NAME,
    VISION_ROTARY_SINES_NAME, VisionTowerShape, VisionTowerVariant,
    vision_function_name_for_patches, vision_tower_function_interface,
};
use crate::graph_interface::GraphInterface;
use crate::weights::half_precision::f32_to_f16_bits;

/// Deferred descriptor for loading one vision-tower patch bucket on first use.
#[derive(Clone, Debug)]
pub struct LazyVisionBucketSpec {
    pub vision_tower_path: PathBuf,
    pub function_name: String,
    pub interface: GraphInterface,
    pub compute_units: CoreMlComputeUnits,
}

/// Loads one deferred vision-tower patch bucket from its descriptor.
pub fn load_lazy_vision_bucket_spec(
    spec: &LazyVisionBucketSpec,
) -> Result<CoreMlGraphProgram, DecoderRunError> {
    Ok(CoreMlGraphProgram::load_function(
        &spec.vision_tower_path,
        Some(&spec.function_name),
        spec.interface.clone(),
        spec.compute_units,
    )?)
}

/// Maximum number of patch-bucket Core ML programs kept resident at once in
/// `VisionEncoderRunner`. Keeping up to 5 buckets resident matches the full
/// Qwen vision bucket ladder (`256..=4096`) while holding 0 bytes of MLX GPU
/// memory and at most 5 ANE handles (`80 + 5 = 85 < 89`), so multi-size image
/// sessions never evict a previously loaded bucket and force a reload (#3682).
const MAX_RESIDENT_VISION_BUCKETS: usize = 5;

struct VisionBucketSlot {
    patch_count: usize,
    program: Option<CoreMlGraphProgram>,
    last_used_generation: u64,
}

/// Runs a pre-compiled `vision_tower.mlmodelc` multifunction bundle on the
/// Apple Neural Engine, returning row-major fp16 visual embeddings ready to
/// splice into [`super::stateful_decoder_stack::StatefulDecoderStack`].
pub struct VisionEncoderRunner {
    vision_tower_path: PathBuf,
    shape: VisionTowerShape,
    compute_units: CoreMlComputeUnits,
    position_table: VisionPositionTable,
    buckets: Vec<VisionBucketSlot>,
    max_resident_buckets: usize,
    use_generation: u64,
}

impl VisionEncoderRunner {
    /// Opens `vision_pos_embed.bin` and prepares lazy bucket slots for
    /// `vision_tower.mlmodelc` without loading any Core ML function yet.
    pub fn open(
        vision_tower_path: PathBuf,
        position_table_path: &Path,
        shape: VisionTowerShape,
        mut patch_buckets: Vec<usize>,
        compute_units: CoreMlComputeUnits,
    ) -> Result<Self, DecoderRunError> {
        if patch_buckets.is_empty() {
            return Err(DecoderRunError::Vision(
                "vision encoder requires at least one patch bucket".to_owned(),
            ));
        }
        patch_buckets.sort_unstable();
        patch_buckets.dedup();
        let position_table = VisionPositionTable::read_from_file(position_table_path)?;
        if position_table.hidden_channels() != shape.hidden_channels {
            return Err(DecoderRunError::Vision(format!(
                "vision position table hidden_channels {} does not match tower {}",
                position_table.hidden_channels(),
                shape.hidden_channels,
            )));
        }
        let mut buckets = Vec::with_capacity(patch_buckets.len());
        for patch_count in patch_buckets {
            buckets.push(VisionBucketSlot {
                patch_count,
                program: None,
                last_used_generation: 0,
            });
        }
        Ok(Self {
            vision_tower_path,
            shape,
            compute_units,
            position_table,
            buckets,
            max_resident_buckets: MAX_RESIDENT_VISION_BUCKETS,
            use_generation: 0,
        })
    }

    /// Bounds how many patch-bucket Core ML handles stay resident in memory at
    /// once before least-recently-used eviction (#3792).
    #[must_use]
    pub fn with_max_resident_buckets(mut self, max_resident_buckets: usize) -> Self {
        self.max_resident_buckets = max_resident_buckets.max(1);
        self
    }

    /// Sorted patch-count buckets configured on this runner.
    #[must_use]
    pub fn patch_buckets(&self) -> Vec<usize> {
        self.buckets.iter().map(|slot| slot.patch_count).collect()
    }

    /// Bitmask of resident bucket slots (`slot_index < 64`) for lock-free
    /// cross-thread residency snapshots (#3794).
    #[must_use]
    pub fn loaded_bucket_bitmask(&self) -> u64 {
        let mut mask = 0_u64;
        for (slot_index, slot) in self.buckets.iter().enumerate().take(64) {
            if slot.program.is_some() {
                mask |= 1_u64 << slot_index;
            }
        }
        mask
    }

    #[must_use]
    pub const fn shape(&self) -> VisionTowerShape {
        self.shape
    }

    #[must_use]
    pub fn max_patch_count(&self) -> usize {
        self.buckets.last().map_or(0, |slot| slot.patch_count)
    }

    /// Number of patch-bucket Core ML programs currently held resident.
    #[must_use]
    pub fn loaded_bucket_count(&self) -> usize {
        self.buckets
            .iter()
            .filter(|slot| slot.program.is_some())
            .count()
    }

    /// True when the Core ML function for `bucket_patches` is already resident
    /// in this runner and ready for immediate ANE prediction without calling
    /// `MLModel.load_function`.
    #[must_use]
    pub fn is_bucket_loaded(&self, bucket_patches: usize) -> bool {
        self.buckets
            .iter()
            .any(|slot| slot.patch_count == bucket_patches && slot.program.is_some())
    }

    /// Ensures the Core ML function for `bucket_patches` is compiled and
    /// loaded into memory, evicting the least-recently-used bucket if
    /// [`MAX_RESIDENT_VISION_BUCKETS`] are already resident. Returns `Ok(true)`
    /// when a cold/disk load occurred and `Ok(false)` on a warm hit.
    pub fn load_bucket(&mut self, bucket_patches: usize) -> Result<bool, DecoderRunError> {
        let Some(slot_index) = self
            .buckets
            .iter()
            .position(|slot| slot.patch_count == bucket_patches)
        else {
            return Err(DecoderRunError::Vision(format!(
                "unknown vision patch bucket {bucket_patches}"
            )));
        };
        let was_loaded = self.buckets[slot_index].program.is_some();
        let _ = self.ensure_bucket_loaded(slot_index)?;
        Ok(!was_loaded)
    }

    /// Drops every resident patch-bucket Core ML handle so idle model unloads
    /// keep zero wired Neural Engine vision surfaces, while leaving the
    /// compiled package path and position table ready for lazy reload.
    pub fn release_loaded_buckets(&mut self) -> usize {
        let mut released_count = 0;
        for slot in &mut self.buckets {
            if slot.program.take().is_some() {
                slot.last_used_generation = 0;
                released_count += 1;
            }
        }
        released_count
    }

    /// Encodes one preprocessed image whose patch rows are laid out as
    /// `[actual_patches][patch_input_channels]` in Qwen3-VL block-major order.
    ///
    /// Returns row-major fp16 embeddings `[actual_patches / merge_area][output_channels]`.
    pub fn encode_image_patches(
        &mut self,
        patch_rows_f32: &[f32],
        grid_height: usize,
        grid_width: usize,
    ) -> Result<Vec<u16>, DecoderRunError> {
        let actual_patches = grid_height * grid_width;
        let expected_inputs = actual_patches * self.shape.patch_input_channels;
        if patch_rows_f32.len() != expected_inputs {
            return Err(DecoderRunError::Vision(format!(
                "expected {expected_inputs} patch values for {grid_height}x{grid_width} grid, got {}",
                patch_rows_f32.len(),
            )));
        }
        let slot_index = self.select_bucket_index(actual_patches)?;
        let bucket_patches = self.buckets[slot_index].patch_count;
        let shape = self.shape;

        let patch_buffer = pack_channel_major_patches_fp16(
            patch_rows_f32,
            actual_patches,
            shape.patch_input_channels,
            bucket_patches,
        );
        let sequence_length = shape.sequence_length_for_patches(bucket_patches);
        let mut pos_buffer = vec![0_u16; shape.hidden_channels * bucket_patches];
        self.position_table
            .interpolate_channel_major_fp16_with_variant(
                shape.variant,
                grid_height,
                grid_width,
                shape.spatial_merge_size,
                bucket_patches,
                &mut pos_buffer,
            )?;
        let mut cosines = vec![0_u16; shape.head_dimension() * sequence_length];
        let mut sines = vec![0_u16; shape.head_dimension() * sequence_length];
        write_vision_rotary_tables_fp16_with_variant(
            shape.variant,
            grid_height,
            grid_width,
            shape.spatial_merge_size,
            shape.head_dimension(),
            bucket_patches,
            &mut cosines,
            &mut sines,
        )?;
        let mask_buffer =
            build_attention_mask_fp16_with_variant(shape.variant, actual_patches, bucket_patches);

        let program = self.ensure_bucket_loaded(slot_index)?;
        program.write_input(VISION_PATCH_INPUTS_NAME, &patch_buffer)?;
        program.write_input(VISION_POSITION_EMBEDDINGS_NAME, &pos_buffer)?;
        program.write_input(VISION_ROTARY_COSINES_NAME, &cosines)?;
        program.write_input(VISION_ROTARY_SINES_NAME, &sines)?;
        program.write_input(VISION_ATTENTION_MASK_NAME, &mask_buffer)?;
        program.predict()?;

        let bucket_merged = bucket_patches / shape.spatial_merge_area();
        let actual_merged = actual_patches / shape.spatial_merge_area();
        let mut output_channel_major = vec![0_u16; shape.output_channels * bucket_merged];
        program.read_output(VISION_EMBEDDINGS_OUTPUT_NAME, &mut output_channel_major)?;
        Ok(unpack_row_major_visual_embeddings(
            &output_channel_major,
            shape.output_channels,
            bucket_merged,
            actual_merged,
        ))
    }

    /// Loads `bucket_patches` if needed and reports how many operations Core ML
    /// placed off the Apple Neural Engine.
    pub fn operations_off_neural_engine_for_bucket(
        &mut self,
        bucket_patches: usize,
    ) -> Result<usize, DecoderRunError> {
        let Some(slot_index) = self
            .buckets
            .iter()
            .position(|slot| slot.patch_count == bucket_patches)
        else {
            return Err(DecoderRunError::Vision(format!(
                "unknown vision patch bucket {bucket_patches}"
            )));
        };
        let program = self.ensure_bucket_loaded(slot_index)?;
        Ok(program
            .placement_report()?
            .operations_off_neural_engine()
            .len())
    }

    /// Selects the smallest compiled patch-count bucket that fits
    /// `actual_patches`, or returns an error when the image exceeds the
    /// largest bucket.
    pub fn select_bucket_patches(&self, actual_patches: usize) -> Result<usize, DecoderRunError> {
        let slot_index = self.select_bucket_index(actual_patches)?;
        Ok(self.buckets[slot_index].patch_count)
    }

    fn select_bucket_index(&self, actual_patches: usize) -> Result<usize, DecoderRunError> {
        for (slot_index, slot) in self.buckets.iter().enumerate() {
            if slot.patch_count >= actual_patches {
                return Ok(slot_index);
            }
        }
        Err(DecoderRunError::Vision(format!(
            "image needs {actual_patches} patches which exceeds maximum vision bucket {}",
            self.max_patch_count(),
        )))
    }

    /// Collects lazy load descriptors for every distinct patch bucket required
    /// by `patch_counts` that is not yet resident, so callers can compile cold
    /// vision buckets concurrently alongside cold decoder prefill buckets.
    pub fn unloaded_bucket_specs_for_patch_counts(
        &self,
        patch_counts: &[usize],
    ) -> Result<Vec<(usize, LazyVisionBucketSpec)>, DecoderRunError> {
        let mut pending = Vec::new();
        for &actual_patches in patch_counts {
            let slot_index = self.select_bucket_index(actual_patches)?;
            if self.buckets[slot_index].program.is_some() {
                continue;
            }
            if pending
                .iter()
                .any(|(seen_slot, _)| *seen_slot == slot_index)
            {
                continue;
            }
            pending.push((slot_index, self.build_bucket_spec(slot_index)?));
        }
        Ok(pending)
    }

    /// Installs a program loaded from [`Self::unloaded_bucket_specs_for_patch_counts`].
    pub fn install_loaded_bucket(&mut self, slot_index: usize, program: CoreMlGraphProgram) {
        self.use_generation = self.use_generation.saturating_add(1);
        self.buckets[slot_index].program = Some(program);
        self.buckets[slot_index].last_used_generation = self.use_generation;
    }

    fn build_bucket_spec(
        &self,
        slot_index: usize,
    ) -> Result<LazyVisionBucketSpec, DecoderRunError> {
        let patch_count = self.buckets[slot_index].patch_count;
        let interface = vision_tower_function_interface(self.shape, patch_count)
            .map_err(|error| DecoderRunError::Vision(error.to_string()))?;
        Ok(LazyVisionBucketSpec {
            vision_tower_path: self.vision_tower_path.clone(),
            function_name: vision_function_name_for_patches(patch_count),
            interface,
            compute_units: self.compute_units,
        })
    }

    fn ensure_bucket_loaded(
        &mut self,
        slot_index: usize,
    ) -> Result<&mut CoreMlGraphProgram, DecoderRunError> {
        if self.buckets[slot_index].program.is_none() {
            while self.loaded_bucket_count() >= self.max_resident_buckets
                && let Some(victim_index) = select_lru_eviction_slot(
                    self.buckets
                        .iter()
                        .enumerate()
                        .filter(|(candidate_index, slot)| {
                            *candidate_index != slot_index && slot.program.is_some()
                        })
                        .map(|(candidate_index, slot)| {
                            (candidate_index, slot.last_used_generation)
                        }),
                )
            {
                self.buckets[victim_index].program = None;
                self.buckets[victim_index].last_used_generation = 0;
            }
            let spec = self.build_bucket_spec(slot_index)?;
            let program = load_lazy_vision_bucket_spec(&spec)?;
            self.buckets[slot_index].program = Some(program);
        }
        self.use_generation = self.use_generation.saturating_add(1);
        self.buckets[slot_index].last_used_generation = self.use_generation;
        Ok(self.buckets[slot_index]
            .program
            .as_mut()
            .expect("bucket loaded above"))
    }
}

fn select_lru_eviction_slot(loaded_slots: impl Iterator<Item = (usize, u64)>) -> Option<usize> {
    loaded_slots
        .min_by_key(|&(_, last_used_generation)| last_used_generation)
        .map(|(slot_index, _)| slot_index)
}

fn pack_channel_major_patches_fp16(
    patch_rows_f32: &[f32],
    actual_patches: usize,
    patch_input_channels: usize,
    bucket_patches: usize,
) -> Vec<u16> {
    let mut channel_major = vec![0_u16; patch_input_channels * bucket_patches];
    for patch_index in 0..actual_patches {
        let row_start = patch_index * patch_input_channels;
        for channel_index in 0..patch_input_channels {
            channel_major[channel_index * bucket_patches + patch_index] =
                f32_to_f16_bits(patch_rows_f32[row_start + channel_index]);
        }
    }
    channel_major
}

fn build_attention_mask_fp16_with_variant(
    variant: VisionTowerVariant,
    actual_patches: usize,
    bucket_patches: usize,
) -> Vec<u16> {
    let masked_bits = f32_to_f16_bits(VISION_MASKED_ATTENTION_SCORE);
    let (sequence_length, valid_prefix) = match variant {
        VisionTowerVariant::Qwen3_5 => (bucket_patches, actual_patches),
        // Index 0 is `[CLS]`, indices `1..1+actual_patches` are real patches,
        // and everything past `1+actual_patches` is masked out.
        VisionTowerVariant::Inkling2 => (
            bucket_patches + crate::documents::vision_tower::INKLING2_VISION_SEQUENCE_PADDING,
            1 + actual_patches,
        ),
    };
    let mut mask = vec![masked_bits; sequence_length];
    for slot in &mut mask[..valid_prefix] {
        *slot = 0;
    }
    mask
}

fn unpack_row_major_visual_embeddings(
    channel_major: &[u16],
    output_channels: usize,
    bucket_merged: usize,
    actual_merged: usize,
) -> Vec<u16> {
    let mut row_major = vec![0_u16; actual_merged * output_channels];
    for token_index in 0..actual_merged {
        let row_start = token_index * output_channels;
        for channel_index in 0..output_channels {
            row_major[row_start + channel_index] =
                channel_major[channel_index * bucket_merged + token_index];
        }
    }
    row_major
}

#[cfg(test)]
mod tests {
    use super::select_lru_eviction_slot;

    #[test]
    fn should_select_oldest_loaded_bucket_slot_for_lru_eviction() {
        assert_eq!(select_lru_eviction_slot(std::iter::empty()), None);
        assert_eq!(
            select_lru_eviction_slot([(0, 4), (2, 1), (3, 9)].into_iter()),
            Some(2)
        );
        assert_eq!(select_lru_eviction_slot([(4, 7)].into_iter()), Some(4));
    }
}
