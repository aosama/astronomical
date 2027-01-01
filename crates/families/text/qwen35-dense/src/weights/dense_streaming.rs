//! Low-memory SSD dense layer streaming built on
//! `engine_core::dense_streaming`.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs::File;
use std::rc::Rc;

use artifact_validation::TensorSemanticRole;
use engine_core::dense_streaming::{
    DENSE_STREAMING_LAYER_SLOT_COUNT, DenseLayerSlabLayout, DenseLayerTensorRange,
    DenseStreamingError, DenseStreamingSlotLease, DenseStreamingSlotPool,
    kept_layer_count_after_release, streaming_slot_count_in_use,
};
use qwen_format::configuration::Qwen3_5Config;
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;

use super::binding::bind_dense_decoder_layer_from_tensors;
use super::fusion::fuse_decoder_layer_shared_projections;
use super::layer_weights::DenseDecoderLayerWeights;
use crate::artifact::ValidatedQwen35DenseArtifact;

/// Where a forward pass obtains one dense decoder layer.
pub type StreamedDenseLayerWeights =
    engine_core::dense_streaming::DenseLayerWeights<DenseDecoderLayerWeights>;

/// Streams dense decoder layers through `engine_core::dense_streaming` when
/// the full model exceeds the active memory limit.
#[derive(Debug)]
pub struct DenseLayerStreamer {
    shard_files: Vec<Option<File>>,
    layer_payload_bytes: Vec<u64>,
    kept_layer_weights: RefCell<Vec<Rc<DenseDecoderLayerWeights>>>,
    streaming_slots: Rc<RefCell<DenseStreamingSlotPool>>,
}

impl DenseLayerStreamer {
    pub fn from_validated_artifact(
        validated_artifact: &ValidatedQwen35DenseArtifact,
    ) -> Result<Self, TextExecutionError> {
        let layer_count = validated_artifact.config().layer_count() as usize;
        let shard_names = validated_artifact.shard_index().model_shard_file_names();
        let source_ids = validated_artifact
            .source_ids_for_file_names(shard_names)
            .map_err(TextExecutionError::Artifact)?;
        let mut position_by_source = std::collections::HashMap::with_capacity(source_ids.len());
        for (position, source_id) in source_ids.into_iter().enumerate() {
            position_by_source.insert(source_id, position);
        }
        let mut shard_files: Vec<Option<File>> = vec![];
        shard_files.resize_with(position_by_source.len(), Option::default);
        let mut ranges_by_layer: Vec<BTreeMap<usize, Vec<DenseLayerTensorRange>>> =
            vec![BTreeMap::new(); layer_count];
        for location in validated_artifact.tensor_inventory().locations() {
            if location.semantic_role() != TensorSemanticRole::Target {
                continue;
            }
            let Some(layer_index) = decoder_layer_index_of(location.canonical_name()) else {
                continue;
            };
            let (range, source) = validated_artifact
                .tensor_file_range(location.canonical_name())
                .ok_or_else(|| TextExecutionError::MissingTensor {
                    tensor_name: location.canonical_name().to_owned(),
                })?;
            let shard_pos = position_by_source[&location.source_id()];
            if shard_files[shard_pos].is_none() {
                shard_files[shard_pos] = Some(source.duplicate_file().map_err(|source| {
                    TextExecutionError::WeightSourceDescriptor {
                        description: "failed to duplicate dense streaming shard descriptor",
                        source,
                    }
                })?);
            }
            ranges_by_layer[layer_index]
                .entry(shard_pos)
                .or_default()
                .push(DenseLayerTensorRange {
                    canonical_name: location.canonical_name().to_owned(),
                    stored_dtype: range.dtype.to_owned(),
                    shape: range.shape.to_vec(),
                    file_start_offset: range.file_start_offset,
                    file_end_offset: range.file_end_offset,
                });
        }
        let mut slab_layouts = Vec::with_capacity(layer_count);
        let mut layer_payload_bytes = Vec::with_capacity(layer_count);
        for layer_ranges in ranges_by_layer {
            let payload: u64 = layer_ranges
                .values()
                .flat_map(|ranges| ranges.iter())
                .map(|r| r.file_end_offset.saturating_sub(r.file_start_offset))
                .sum();
            slab_layouts.push(
                DenseLayerSlabLayout::from_layer_ranges(&layer_ranges)
                    .map_err(streaming_error_to_text)?,
            );
            layer_payload_bytes.push(payload);
        }
        Ok(Self {
            shard_files,
            layer_payload_bytes,
            kept_layer_weights: RefCell::new(Vec::new()),
            streaming_slots: Rc::new(RefCell::new(DenseStreamingSlotPool::new(slab_layouts))),
        })
    }

    #[must_use]
    pub fn layer_payload_bytes(&self) -> &[u64] {
        &self.layer_payload_bytes
    }

    #[must_use]
    pub fn kept_layer_count(&self) -> usize {
        self.kept_layer_weights.borrow().len()
    }

    pub fn release_trailing_kept_layers(&self, required_bytes: u64) -> u64 {
        let mut kept = self.kept_layer_weights.borrow_mut();
        let (new_len, freed) =
            kept_layer_count_after_release(&self.layer_payload_bytes, kept.len(), required_bytes);
        kept.truncate(new_len);
        freed
    }

    pub fn release_streaming_slots(&self, runtime: &MlxRuntime) {
        self.streaming_slots.borrow_mut().release_all_slots(runtime);
    }

    pub fn layer_weights_in_slot(
        &self,
        runtime: &MlxRuntime,
        config: &Qwen3_5Config,
        raw_hf_offsets: bool,
        layer_index: usize,
    ) -> Result<StreamedDenseLayerWeights, TextExecutionError> {
        if let Some(kept) = self.kept_layer_weights.borrow().get(layer_index) {
            return Ok(StreamedDenseLayerWeights::Kept(Rc::clone(kept)));
        }
        let slot_count = streaming_slot_count_in_use(
            self.layer_payload_bytes.len(),
            self.kept_layer_count(),
            DENSE_STREAMING_LAYER_SLOT_COUNT,
        ) as usize;
        let (slot_index, tensors) = self
            .streaming_slots
            .borrow_mut()
            .load_layer_into_next_slot(runtime, &self.shard_files, layer_index, slot_count)
            .map_err(streaming_error_to_text)?;
        let mut weights = bind_dense_decoder_layer_from_tensors(
            runtime,
            config,
            layer_index,
            raw_hf_offsets,
            tensors,
        )?;
        let _ = fuse_decoder_layer_shared_projections(runtime, &mut weights)?;
        Ok(StreamedDenseLayerWeights::StreamedSlot {
            weights: Box::new(weights),
            slot_lease: DenseStreamingSlotLease::new(slot_index, Rc::clone(&self.streaming_slots)),
        })
    }
}

fn decoder_layer_index_of(canonical_name: &str) -> Option<usize> {
    let rest = canonical_name.strip_prefix("language_model.model.layers.")?;
    let (index_text, _) = rest.split_once('.')?;
    index_text.parse().ok()
}

fn streaming_error_to_text(error: DenseStreamingError) -> TextExecutionError {
    TextExecutionError::TextModelForward {
        description: error.to_string(),
    }
}
