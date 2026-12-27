//! Dense decoder layers kept in memory or read from the SSD per forward.
//!
//! A dense model that does not fit its limit keeps a prefix of its decoder
//! layers resident and reads the rest for every forward (issue #1985). The
//! streamer owns every decoder layer of such a model: kept layers are read
//! once through the bounded-range reader and evaluated, and streamed layers
//! are read again each time they run. Layers are never bound from the shard
//! maps for execution, because a map entry would pin an evaluated layer's
//! bytes for the model's lifetime.

use std::rc::Rc;

use crate::qwen3_5_core::model_math::folded_ternary_weights::FoldedTernaryRotations;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;

use super::dense_streaming_slots::{
    DenseLayerSlabLayout, DenseStreamingSlotLease, DenseStreamingSlotPool,
};
use crate::TensorProfile;
use crate::artifact_validation::TensorSemanticRole;
use crate::model::dense_layer_counts::{
    kept_layer_count_after_release, streaming_slot_count_in_use,
};
use crate::model::dense_layer_reads::{
    DenseLayerShardRead, DenseLayerTensorRange, dense_layer_shard_reads,
};
use crate::model::dense_layer_register_order::LayerBinding;
use crate::qwen3_5_core::artifacts::ValidatedQwen3_5Artifact;
use crate::qwen3_5_core::configuration::Qwen3_5Config;
use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5DecoderLayerWeights;
use crate::qwen3_5_core::model_math::streamed_layer_binding::{
    bind_decoder_layer_from_tensors, decoder_layer_index_of, decoder_layer_tensor_profiles,
};
use crate::row_batched_matmul::RowBatchedMatmulKernels;
use text_generation::execution_error::TextExecutionError;

/// Layers a streamed forward holds at once: the one computing and the one
/// being read for it next. A structural count, not a memory amount; the
/// bytes come from the measured layer sizes.
pub const DENSE_STREAMING_LAYER_SLOT_COUNT: u64 = 2;

/// The decoder layers of a dense model the engine serves.
#[derive(Debug)]
pub struct Qwen3_5DenseLayerStreamer {
    /// Duplicated shard descriptors by model shard position; `None` for a
    /// shard that holds no decoder layer tensor.
    shard_files: Vec<Option<File>>,
    layer_shard_reads: Vec<Vec<DenseLayerShardRead>>,
    layer_tensor_profiles: Vec<Vec<TensorProfile>>,
    layer_payload_bytes: Vec<u64>,
    /// Layers `0..kept_layer_weights.len()` stay resident. Interior
    /// mutability lets request admission give kept layers back, so they
    /// stream, when a request needs their room.
    pub(in crate::model) kept_layer_weights: RefCell<Vec<Rc<Qwen3_5DecoderLayerWeights>>>,
    /// Alignment padding bytes added when sibling projections on each kept
    /// layer are fused; stays length-synchronized with `kept_layer_weights`.
    pub(in crate::model) kept_layer_padding_bytes: RefCell<Vec<u64>>,
    /// MLX working buffers the load-time probe measured, reused whenever the kept
    /// layers are planned again; `None` when the probe could not run, and
    /// then nothing is kept, since a plan without it would overrun.
    measured_mlx_working_buffer_bytes: Cell<Option<u64>>,
    /// A folded ternary pack's rotations, applied to every layer read from
    /// the SSD as they are to the layers bound at load; `None` otherwise.
    folded_ternary_rotations: Option<Rc<FoldedTernaryRotations>>,
    /// Lazily allocated reusable `UInt8` Metal slabs for zero-wait dense layer
    /// streaming (issue #2570).
    streaming_slots: Rc<RefCell<DenseStreamingSlotPool>>,
}

/// Where a forward finds one decoder layer.
pub enum DenseLayerWeights {
    Kept(Rc<Qwen3_5DecoderLayerWeights>),
    Streamed(Box<Qwen3_5DecoderLayerWeights>),
    StreamedSlot {
        weights: Box<Qwen3_5DecoderLayerWeights>,
        slot_lease: DenseStreamingSlotLease,
    },
}

impl DenseLayerWeights {
    pub fn decoder_layer_weights(&self) -> &Qwen3_5DecoderLayerWeights {
        match self {
            Self::Kept(kept_layer_weights) => kept_layer_weights,
            Self::Streamed(streamed_layer_weights) => streamed_layer_weights,
            Self::StreamedSlot { weights, .. } => weights,
        }
    }

    /// Whether the forward must submit after this layer so its read bytes
    /// free before the next streamed layer arrives.
    pub const fn is_streamed(&self) -> bool {
        matches!(self, Self::Streamed(_) | Self::StreamedSlot { .. })
    }

    /// Whether this layer's tensors alias a pre-mapped reusable `UInt8` Metal
    /// slab whose in-flight GPU roots must be registered on submission.
    pub const fn uses_pre_mapped_slot(&self) -> bool {
        matches!(self, Self::StreamedSlot { .. })
    }

    /// Registers submitted GPU roots reading this layer's pre-mapped slab so
    /// the slot waits for them before any later layer overwrites its bytes.
    pub fn record_slot_in_flight_roots(
        &self,
        roots: &[&MlxArray],
    ) -> Result<(), TextExecutionError> {
        let Self::StreamedSlot { slot_lease, .. } = self else {
            return Ok(());
        };
        slot_lease.record_in_flight_roots(roots)
    }
}

impl Qwen3_5DenseLayerStreamer {
    /// Plans every decoder layer's reads from the validated headers and
    /// duplicates the shard descriptors, before the engine takes the sources.
    pub fn from_validated_artifact(
        validated_artifact: &ValidatedQwen3_5Artifact,
    ) -> Result<Self, TextExecutionError> {
        let qwen3_5_config = validated_artifact.config();
        let layer_count = qwen3_5_config.layer_count() as usize;
        let shard_position_by_source_id = shard_position_by_source_id(validated_artifact)?;
        let mut shard_files = Vec::new();
        shard_files.resize_with(shard_position_by_source_id.len(), Option::default);
        let mut tensor_ranges_by_layer_then_shard: Vec<
            BTreeMap<usize, Vec<DenseLayerTensorRange>>,
        > = vec![BTreeMap::new(); layer_count];
        for tensor_location in validated_artifact.tensor_inventory().locations() {
            if tensor_location.semantic_role() != TensorSemanticRole::Target {
                continue;
            }
            let Some(layer_index) = decoder_layer_index_of(tensor_location.canonical_name()) else {
                continue;
            };
            let (tensor_range, shard_position) = located_layer_tensor(
                validated_artifact,
                tensor_location.canonical_name(),
                &shard_position_by_source_id,
                &mut shard_files,
            )?;
            tensor_ranges_by_layer_then_shard
                .get_mut(layer_index)
                .ok_or_else(|| TextExecutionError::MissingDecoderLayerWeights { layer_index })?
                .entry(shard_position)
                .or_default()
                .push(tensor_range);
        }
        Self::from_layer_ranges(
            qwen3_5_config,
            shard_files,
            tensor_ranges_by_layer_then_shard,
        )
    }

    fn from_layer_ranges(
        qwen3_5_config: &Qwen3_5Config,
        shard_files: Vec<Option<File>>,
        tensor_ranges_by_layer_then_shard: Vec<BTreeMap<usize, Vec<DenseLayerTensorRange>>>,
    ) -> Result<Self, TextExecutionError> {
        let mut layer_shard_reads = Vec::with_capacity(tensor_ranges_by_layer_then_shard.len());
        let mut layer_payload_bytes = Vec::with_capacity(tensor_ranges_by_layer_then_shard.len());
        let mut layer_slab_layouts = Vec::with_capacity(tensor_ranges_by_layer_then_shard.len());
        for layer_ranges in tensor_ranges_by_layer_then_shard {
            layer_slab_layouts.push(DenseLayerSlabLayout::from_layer_ranges(&layer_ranges)?);
            let shard_reads = dense_layer_shard_reads(layer_ranges);
            let mut payload_bytes = 0_u64;
            for shard_read in &shard_reads {
                payload_bytes = payload_bytes.saturating_add(shard_read.payload_bytes);
            }
            layer_payload_bytes.push(payload_bytes);
            layer_shard_reads.push(shard_reads);
        }
        Ok(Self {
            shard_files,
            layer_shard_reads,
            layer_tensor_profiles: decoder_layer_tensor_profiles(qwen3_5_config)?,
            layer_payload_bytes,
            kept_layer_weights: RefCell::new(Vec::new()),
            kept_layer_padding_bytes: RefCell::new(Vec::new()),
            measured_mlx_working_buffer_bytes: Cell::new(None),
            folded_ternary_rotations: None,
            streaming_slots: Rc::new(RefCell::new(DenseStreamingSlotPool::new(
                layer_slab_layouts,
            ))),
        })
    }

    /// Has every layer read from the SSD take a folded ternary pack's
    /// rotations, as the layers bound at load did.
    pub fn attach_folded_ternary_rotations(
        &mut self,
        folded_ternary_rotations: Rc<FoldedTernaryRotations>,
    ) {
        self.folded_ternary_rotations = Some(folded_ternary_rotations);
    }

    /// Every decoder layer's payload, in layer order.
    pub fn layer_payload_bytes(&self) -> &[u64] {
        &self.layer_payload_bytes
    }

    /// How many leading layers stay resident.
    pub fn kept_layer_count(&self) -> usize {
        self.kept_layer_weights.borrow().len()
    }

    /// Payload of the layers kept resident.
    pub fn kept_layer_payload_bytes(&self) -> u64 {
        let mut kept_layer_payload_bytes = 0_u64;
        for layer_payload_bytes in &self.layer_payload_bytes[..self.kept_layer_count()] {
            kept_layer_payload_bytes =
                kept_layer_payload_bytes.saturating_add(*layer_payload_bytes);
        }
        kept_layer_payload_bytes
    }

    pub fn record_measured_mlx_working_buffer_bytes(&self, mlx_working_buffer_bytes: u64) {
        self.measured_mlx_working_buffer_bytes
            .set(Some(mlx_working_buffer_bytes));
    }

    pub fn measured_mlx_working_buffer_bytes(&self) -> Option<u64> {
        self.measured_mlx_working_buffer_bytes.get()
    }

    /// Bytes the slots occupy when every layer streams: the floor the model
    /// needs beside its always-resident tensors, whatever is kept now.
    pub fn streaming_slot_bytes(&self) -> u64 {
        let per_slot_bytes = self
            .largest_layer_payload_bytes()
            .max(self.streaming_slots.borrow().slot_capacity_bytes() as u64);
        per_slot_bytes.saturating_mul(streaming_slot_count_in_use(
            self.layer_payload_bytes.len(),
            0,
            DENSE_STREAMING_LAYER_SLOT_COUNT,
        ))
    }

    /// Bytes currently occupied by allocated reusable streaming slabs (`0`
    /// while all layers fit or after request-end release).
    pub fn held_streaming_slot_bytes(&self) -> u64 {
        self.streaming_slots.borrow().held_slot_bytes()
    }

    /// Waits for any in-flight GPU consumers and frees the reusable streaming
    /// slabs so idle or fully resident models hold zero streaming slot memory.
    pub fn release_streaming_slots(&self, runtime: &MlxRuntime) {
        self.streaming_slots.borrow_mut().release_all_slots(runtime);
    }

    /// The bytes one streamed layer occupies while it is read and used.
    pub fn largest_layer_payload_bytes(&self) -> u64 {
        let mut largest_layer_payload_bytes = 0_u64;
        for layer_payload_bytes in &self.layer_payload_bytes {
            largest_layer_payload_bytes = largest_layer_payload_bytes.max(*layer_payload_bytes);
        }
        largest_layer_payload_bytes
    }

    /// Total alignment padding bytes currently held by fused projections on
    /// kept dense layers.
    pub fn total_fused_padding_bytes(&self) -> u64 {
        self.kept_layer_padding_bytes
            .borrow()
            .iter()
            .copied()
            .fold(0_u64, u64::saturating_add)
    }

    /// Gives back kept layers from the last one down until at least
    /// `required_bytes` are freed or none are kept, returning the bytes freed.
    /// Those layers stream from then on.
    /// A forward that already holds a released layer keeps it alive through
    /// its own `Rc` until that forward ends.
    pub fn release_trailing_kept_layers(&self, required_bytes: u64) -> u64 {
        let mut kept_layer_weights = self.kept_layer_weights.borrow_mut();
        let (kept_layer_count, released_bytes) = kept_layer_count_after_release(
            &self.layer_payload_bytes,
            kept_layer_weights.len(),
            required_bytes,
        );
        kept_layer_weights.truncate(kept_layer_count);
        self.kept_layer_padding_bytes
            .borrow_mut()
            .truncate(kept_layer_count);
        released_bytes
    }

    /// Payload of the layers read per forward.
    pub fn streamed_layer_payload_bytes(&self) -> u64 {
        let mut streamed_layer_payload_bytes = 0_u64;
        for layer_payload_bytes in &self.layer_payload_bytes[self.kept_layer_count()..] {
            streamed_layer_payload_bytes =
                streamed_layer_payload_bytes.saturating_add(*layer_payload_bytes);
        }
        streamed_layer_payload_bytes
    }

    /// The weights a forward uses for `layer_index`: the kept copy, or a
    /// fresh independent lazy read that frees its bytes once the forward
    /// completes. Used by callers that do not submit per-layer (such as
    /// whole-pass measurements or decision readouts).
    pub fn layer_weights(
        &self,
        runtime: &MlxRuntime,
        qwen3_5_config: &Qwen3_5Config,
        raw_hugging_face_norm_offsets_apply: bool,
        layer_index: usize,
    ) -> Result<DenseLayerWeights, TextExecutionError> {
        if let Some(kept_layer_weights) = self.kept_layer_weights.borrow().get(layer_index) {
            return Ok(DenseLayerWeights::Kept(Rc::clone(kept_layer_weights)));
        }
        Ok(DenseLayerWeights::Streamed(Box::new(self.read_layer(
            runtime,
            qwen3_5_config,
            raw_hugging_face_norm_offsets_apply,
            layer_index,
        )?)))
    }

    /// Like [`Self::layer_weights`], reading non-kept layers straight into a
    /// pre-mapped reusable `UInt8` Metal slab with zero MLX CPU primitives and
    /// zero GPU-CPU cross-stream waits (issue #2570). Callers MUST submit the
    /// layer's GPU outputs and register them through
    /// [`DenseLayerWeights::record_slot_in_flight_roots`].
    pub fn layer_weights_in_streaming_slot(
        &self,
        runtime: &MlxRuntime,
        qwen3_5_config: &Qwen3_5Config,
        raw_hugging_face_norm_offsets_apply: bool,
        layer_index: usize,
    ) -> Result<DenseLayerWeights, TextExecutionError> {
        if let Some(kept_layer_weights) = self.kept_layer_weights.borrow().get(layer_index) {
            return Ok(DenseLayerWeights::Kept(Rc::clone(kept_layer_weights)));
        }
        let desired_slot_count = streaming_slot_count_in_use(
            self.layer_payload_bytes.len(),
            self.kept_layer_count(),
            DENSE_STREAMING_LAYER_SLOT_COUNT,
        ) as usize;
        let (slot_index, layer_tensors) = self
            .streaming_slots
            .borrow_mut()
            .load_layer_into_next_slot(
                runtime,
                &self.shard_files,
                layer_index,
                desired_slot_count,
            )?;
        let bound_weights = self.bound_layer(
            runtime,
            qwen3_5_config,
            (layer_index, raw_hugging_face_norm_offsets_apply),
            layer_tensors,
        )?;
        Ok(DenseLayerWeights::StreamedSlot {
            weights: Box::new(bound_weights),
            slot_lease: DenseStreamingSlotLease::new(slot_index, Rc::clone(&self.streaming_slots)),
        })
    }

    /// Makes layers `0..kept_layer_count` resident, reading and evaluating
    /// any not yet kept and dropping any beyond the new count. With
    /// `register_order_kernels`, a layer read here is converted to register
    /// order before it is kept (`dense_layer_register_order`).
    pub fn keep_layers(
        &self,
        runtime: &MlxRuntime,
        qwen3_5_config: &Qwen3_5Config,
        raw_hugging_face_norm_offsets_apply: bool,
        kept_layer_count: usize,
        register_order_kernels: Option<&RowBatchedMatmulKernels>,
        fusion_policy: (bool, bool),
    ) -> Result<(), TextExecutionError> {
        let kept_layer_count = kept_layer_count.min(self.layer_payload_bytes.len());
        self.kept_layer_weights
            .borrow_mut()
            .truncate(kept_layer_count);
        self.kept_layer_padding_bytes
            .borrow_mut()
            .truncate(kept_layer_count);
        while self.kept_layer_count() < kept_layer_count {
            let (layer_weights, added_padding_bytes) = self.read_layer_to_keep(
                runtime,
                LayerBinding {
                    qwen3_5_config,
                    raw_hugging_face_norm_offsets_apply,
                },
                self.kept_layer_count(),
                register_order_kernels,
                fusion_policy,
            )?;
            self.kept_layer_weights
                .borrow_mut()
                .push(Rc::new(layer_weights));
            self.kept_layer_padding_bytes
                .borrow_mut()
                .push(added_padding_bytes);
        }
        if self.kept_layer_count() >= self.layer_payload_bytes.len() {
            self.release_streaming_slots(runtime);
        }
        Ok(())
    }

    /// Reads one layer's tensors through bounded loads and binds them.
    pub fn read_layer(
        &self,
        runtime: &MlxRuntime,
        qwen3_5_config: &Qwen3_5Config,
        raw_hugging_face_norm_offsets_apply: bool,
        layer_index: usize,
    ) -> Result<Qwen3_5DecoderLayerWeights, TextExecutionError> {
        let shard_reads = self
            .layer_shard_reads
            .get(layer_index)
            .ok_or(TextExecutionError::MissingDecoderLayerWeights { layer_index })?;
        let mut layer_tensors = HashMap::new();
        for shard_read in shard_reads {
            self.read_shard_tensors(runtime, shard_read, &mut layer_tensors)?;
        }
        self.bound_layer(
            runtime,
            qwen3_5_config,
            (layer_index, raw_hugging_face_norm_offsets_apply),
            layer_tensors,
        )
    }

    /// Binds one layer's tensors, and gives a folded pack's layer its
    /// rotations and float16 auxiliaries.
    fn bound_layer(
        &self,
        runtime: &MlxRuntime,
        qwen3_5_config: &Qwen3_5Config,
        (layer_index, raw_hugging_face_norm_offsets_apply): (usize, bool),
        layer_tensors: HashMap<String, MlxArray>,
    ) -> Result<Qwen3_5DecoderLayerWeights, TextExecutionError> {
        let mut layer_weights = bind_decoder_layer_from_tensors(
            runtime,
            qwen3_5_config,
            layer_index,
            &self.layer_tensor_profiles[layer_index],
            raw_hugging_face_norm_offsets_apply,
            layer_tensors,
        )?;
        if let Some(folded_ternary_rotations) = &self.folded_ternary_rotations {
            folded_ternary_rotations.apply_to_layer(runtime, &mut layer_weights)?;
        }
        Ok(layer_weights)
    }

    fn read_shard_tensors(
        &self,
        runtime: &MlxRuntime,
        shard_read: &DenseLayerShardRead,
        layer_tensors: &mut HashMap<String, MlxArray>,
    ) -> Result<(), TextExecutionError> {
        let shard_file = self
            .shard_files
            .get(shard_read.shard_position)
            .and_then(Option::as_ref)
            .ok_or(TextExecutionError::InvalidInput {
                description: "a dense layer read names a shard without a retained descriptor",
            })?;
        let duplicated_shard_file = shard_file.try_clone().map_err(|source| {
            TextExecutionError::WeightSourceDescriptor {
                description: "could not duplicate a dense layer shard descriptor",
                source,
            }
        })?;
        let layer_load = runtime.load_safetensors_from_bounded_ranges(
            duplicated_shard_file,
            shard_read.synthetic_header_bytes.clone(),
            shard_read.read_intervals.clone(),
            shard_read.payload_bytes,
            None,
        )?;
        for canonical_name in &shard_read.tensor_names {
            let tensor = layer_load.tensor(canonical_name)?;
            layer_tensors.insert(canonical_name.clone(), tensor);
        }
        Ok(())
    }
}

/// Model shard position of every validated source.
fn shard_position_by_source_id(
    validated_artifact: &ValidatedQwen3_5Artifact,
) -> Result<HashMap<crate::artifact_validation::TensorSourceId, usize>, TextExecutionError> {
    let model_shard_source_ids = validated_artifact
        .source_ids_for_file_names(validated_artifact.shard_index().model_shard_file_names())?;
    let mut shard_position_by_source_id = HashMap::with_capacity(model_shard_source_ids.len());
    for (shard_position, source_id) in model_shard_source_ids.into_iter().enumerate() {
        shard_position_by_source_id.insert(source_id, shard_position);
    }
    Ok(shard_position_by_source_id)
}

/// One layer tensor's range and shard position, duplicating that shard's
/// descriptor the first time a tensor needs it.
fn located_layer_tensor(
    validated_artifact: &ValidatedQwen3_5Artifact,
    canonical_name: &str,
    shard_position_by_source_id: &HashMap<crate::artifact_validation::TensorSourceId, usize>,
    shard_files: &mut [Option<File>],
) -> Result<(DenseLayerTensorRange, usize), TextExecutionError> {
    let (tensor_file_range, safetensors_source) = validated_artifact
        .tensor_file_range(canonical_name)
        .ok_or_else(|| missing_layer_tensor(canonical_name))?;
    let source_id = validated_artifact
        .tensor_inventory()
        .location(canonical_name)
        .ok_or_else(|| missing_layer_tensor(canonical_name))?
        .source_id();
    let shard_position = *shard_position_by_source_id
        .get(&source_id)
        .ok_or_else(|| missing_layer_tensor(canonical_name))?;
    let shard_file_slot = shard_files
        .get_mut(shard_position)
        .ok_or_else(|| missing_layer_tensor(canonical_name))?;
    if shard_file_slot.is_none() {
        *shard_file_slot = Some(safetensors_source.duplicate_file().map_err(|source| {
            TextExecutionError::WeightSourceDescriptor {
                description: "could not duplicate a dense layer shard descriptor",
                source,
            }
        })?);
    }
    Ok((
        DenseLayerTensorRange {
            canonical_name: canonical_name.to_owned(),
            stored_dtype: tensor_file_range.dtype.to_owned(),
            shape: tensor_file_range.shape.to_vec(),
            file_start_offset: tensor_file_range.file_start_offset,
            file_end_offset: tensor_file_range.file_end_offset,
        },
        shard_position,
    ))
}

fn missing_layer_tensor(canonical_name: &str) -> TextExecutionError {
    TextExecutionError::MissingTensor {
        tensor_name: canonical_name.to_owned(),
    }
}
