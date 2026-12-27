//! Pre-mapped reusable `UInt8` MLX streaming slabs for dense decoder layers
//! (issue #2570).
//!
//! Streaming dense layers through MLX's SafeTensors loader creates one CPU
//! `Load` primitive and one GPU-CPU cross-stream wait per tensor (~28 per
//! layer, 630–705 per streamed 27B forward). Instead, this pool lazily
//! allocates up to two evaluated, detached `UInt8` Metal slabs sized to the
//! largest 16-byte-aligned layer, fills each slab in parallel from the shard
//! descriptors via `ExpertRecordReader`, and exposes zero-copy pre-built
//! `(slot, layer)` typed views (`slice` + `view` + `reshape`) aliasing the
//! slab's unified memory directly.
//!
//! Measured on a 204 MiB 28-tensor dense layer: 1.96 ms (`~104 GB/s`) via
//! sampled-`mincore` parallel userspace copy from `macos_file_cache` (falling
//! back to 3.28 ms parallel `preadv` when pages are cold on SSD), with zero
//! Metal page-table mapping, zero MLX CPU primitives, and zero GPU-CPU
//! cross-stream waits, overlapping host reads for layer `L + 1` with GPU
//! execution of layer `L`.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, allocate_detached_uint8_slabs, evaluated_array_storage_mut};
use text_generation::execution_error::TextExecutionError;

use crate::model::dense_layer_reads::DenseLayerTensorRange;

/// Alignment of every tensor slice inside a `UInt8` streaming slab. Sixteen
/// bytes satisfies MLX's dtype alignment for all scalar/packed types and
/// Metal's `vec<T, 4>` device-load alignment.
const SLAB_TENSOR_ALIGNMENT_BYTES: usize = 16;

/// Parallel reader helper threads filling one streamed dense layer slab.
#[cfg(unix)]
const DENSE_STREAMING_READER_HELPER_THREADS: u32 = 8;

/// Upper bound on one parallel copy/read chunk inside a large tensor so all
/// eight helper threads stay balanced even when a single weight matrix is
/// 30–40 MiB.
#[cfg(unix)]
const MAX_PARALLEL_RECORD_CHUNK_BYTES: usize = 8 * 1024 * 1024;

/// Maximum evenly-spaced page residency probes (`mincore`) per layer before
/// deciding between direct userspace parallel `memcpy` from `macos_file_cache`
/// (~104 GB/s) and parallel `preadv` for cold storage reads. Eight probes cost
/// ~5 microseconds total and avoid per-chunk kernel `vm_map` lock contention.
#[cfg(unix)]
const LAYER_RESIDENCY_SAMPLE_COUNT: usize = 8;

/// One tensor's source file location and 16-byte-aligned slice inside a slab.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(in crate::model::layer_loading) struct DenseSlabTensorPlan {
    pub canonical_name: String,
    pub shard_position: usize,
    pub file_start_offset: u64,
    pub byte_count: usize,
    pub slab_byte_offset: usize,
    pub dtype: MlxDtype,
    pub shape: Vec<i32>,
}

/// Complete slab placement for one decoder layer's tensors.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(in crate::model::layer_loading) struct DenseLayerSlabLayout {
    pub tensors: Vec<DenseSlabTensorPlan>,
    pub aligned_byte_count: usize,
}

impl DenseLayerSlabLayout {
    /// Plans 16-byte-aligned slab offsets in ascending `(shard, file_offset)`
    /// order so parallel storage reads stream sequentially across each shard.
    pub(in crate::model::layer_loading) fn from_layer_ranges(
        tensor_ranges_by_shard: &BTreeMap<usize, Vec<DenseLayerTensorRange>>,
    ) -> Result<Self, TextExecutionError> {
        let mut tensors = Vec::new();
        let mut slab_cursor = 0_usize;
        for (&shard_position, shard_ranges) in tensor_ranges_by_shard {
            let mut sorted_ranges: Vec<&DenseLayerTensorRange> = shard_ranges.iter().collect();
            sorted_ranges.sort_by_key(|range| range.file_start_offset);
            for tensor_range in sorted_ranges {
                let tensor_plan =
                    build_slab_tensor_plan(shard_position, tensor_range, slab_cursor)?;
                slab_cursor = align_up(
                    slab_cursor
                        .checked_add(tensor_plan.byte_count)
                        .ok_or_else(|| {
                            invalid_slab_layout(
                                &tensor_range.canonical_name,
                                "slab offset overflow",
                            )
                        })?,
                    SLAB_TENSOR_ALIGNMENT_BYTES,
                )?;
                tensors.push(tensor_plan);
            }
        }
        Ok(Self {
            tensors,
            aligned_byte_count: slab_cursor,
        })
    }
}

struct DenseStreamingSlot {
    slab: MlxArray,
    /// Submitted GPU roots that still read from `self.slab`. Before any host
    /// write overwrites `self.slab`, every root here is waited to completion.
    in_flight_roots: Vec<MlxArray>,
    /// Pre-built zero-copy typed views into `self.slab`, indexed by layer.
    /// Built lazily once per `(slot, layer)` and reused across every forward.
    views_by_layer: Vec<Option<Vec<(String, MlxArray)>>>,
}

impl std::fmt::Debug for DenseStreamingSlot {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DenseStreamingSlot")
            .field("slab_bytes", &self.slab.byte_count())
            .field("in_flight_root_count", &self.in_flight_roots.len())
            .finish()
    }
}

/// Opaque handle binding one streamed dense layer's weights to its reusable
/// slab slot so submission sites can register in-flight GPU roots without
/// exposing the internal slot pool.
pub struct DenseStreamingSlotLease {
    slot_index: usize,
    slot_pool: std::rc::Rc<std::cell::RefCell<DenseStreamingSlotPool>>,
}

impl DenseStreamingSlotLease {
    pub(in crate::model::layer_loading) fn new(
        slot_index: usize,
        slot_pool: std::rc::Rc<std::cell::RefCell<DenseStreamingSlotPool>>,
    ) -> Self {
        Self {
            slot_index,
            slot_pool,
        }
    }

    /// Registers submitted GPU roots reading this slab so the slot waits for
    /// them before any later layer overwrites its bytes.
    pub fn record_in_flight_roots(&self, roots: &[&MlxArray]) -> Result<(), TextExecutionError> {
        self.slot_pool
            .borrow_mut()
            .append_slot_in_flight_roots(self.slot_index, roots)
    }
}

/// Lazily allocated pool of up to two pre-mapped `UInt8` MLX streaming slabs.
pub(in crate::model::layer_loading) struct DenseStreamingSlotPool {
    layer_layouts: Vec<DenseLayerSlabLayout>,
    slot_capacity_bytes: usize,
    slots: Vec<DenseStreamingSlot>,
    next_slot_index: usize,
    #[cfg(unix)]
    record_reader: Option<expert_record_reader::ExpertRecordReader>,
    /// Lazy read-only `MAP_PRIVATE` shard mappings used for fast parallel
    /// userspace copies when sampled `mincore` confirms the layer's pages are
    /// resident in `macos_file_cache`.
    #[cfg(unix)]
    mapped_shards: Vec<Option<expert_record_reader::MappedReadOnlyFile>>,
}

impl std::fmt::Debug for DenseStreamingSlotPool {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DenseStreamingSlotPool")
            .field("layer_count", &self.layer_layouts.len())
            .field("slot_capacity_bytes", &self.slot_capacity_bytes)
            .field("allocated_slots", &self.slots.len())
            .finish()
    }
}

impl DenseStreamingSlotPool {
    pub(in crate::model::layer_loading) fn new(layer_layouts: Vec<DenseLayerSlabLayout>) -> Self {
        let slot_capacity_bytes = layer_layouts
            .iter()
            .map(|layout| layout.aligned_byte_count)
            .max()
            .unwrap_or(0);
        Self {
            layer_layouts,
            slot_capacity_bytes,
            slots: Vec::new(),
            next_slot_index: 0,
            #[cfg(unix)]
            record_reader: None,
            #[cfg(unix)]
            mapped_shards: Vec::new(),
        }
    }

    /// Size of one pre-mapped streaming slab in bytes (16-byte aligned).
    pub(in crate::model::layer_loading) const fn slot_capacity_bytes(&self) -> usize {
        self.slot_capacity_bytes
    }

    /// Total GPU memory currently held by allocated streaming slabs.
    pub(crate) fn held_slot_bytes(&self) -> u64 {
        (self.slots.len() as u64).saturating_mul(self.slot_capacity_bytes as u64)
    }

    /// Waits for the next reusable slab's previous GPU consumer, fills it with
    /// `layer_index`'s tensor bytes from storage, and returns `(slot_index,
    /// retained_tensor_views)` aliasing that slab with zero copies.
    pub(in crate::model::layer_loading) fn load_layer_into_next_slot(
        &mut self,
        runtime: &MlxRuntime,
        shard_files: &[Option<File>],
        layer_index: usize,
        desired_slot_count: usize,
    ) -> Result<(usize, HashMap<String, MlxArray>), TextExecutionError> {
        if layer_index >= self.layer_layouts.len() {
            return Err(TextExecutionError::MissingDecoderLayerWeights { layer_index });
        }
        let target_slots = desired_slot_count.max(1);
        self.ensure_slots_allocated(runtime, target_slots)?;
        #[cfg(unix)]
        {
            self.ensure_record_reader()?;
            self.ensure_mapped_shards(shard_files);
        }

        let slot_index = self.next_slot_index % self.slots.len();
        self.next_slot_index = (slot_index + 1) % self.slots.len();

        let layout = &self.layer_layouts[layer_index];
        let slot = &mut self.slots[slot_index];
        wait_for_slot_in_flight_roots(runtime, &mut slot.in_flight_roots)?;

        let slab_bytes = evaluated_array_storage_mut(&mut slot.slab)?;
        #[cfg(unix)]
        {
            let reader = self
                .record_reader
                .as_ref()
                .expect("record reader initialized above");
            read_layout_into_slab_unix(
                reader,
                shard_files,
                &self.mapped_shards,
                layout,
                slab_bytes,
            )?;
        }
        #[cfg(not(unix))]
        {
            read_layout_into_slab_fallback(shard_files, layout, slab_bytes)?;
        }

        let layer_tensors = retain_or_build_layer_views(runtime, slot, layer_index, layout)?;
        Ok((slot_index, layer_tensors))
    }

    /// Records submitted GPU roots that depend on `slot_index`'s slab bytes so
    /// the slot cannot be overwritten before those roots complete.
    pub(crate) fn append_slot_in_flight_roots(
        &mut self,
        slot_index: usize,
        roots: &[&MlxArray],
    ) -> Result<(), TextExecutionError> {
        let Some(slot) = self.slots.get_mut(slot_index) else {
            return Ok(());
        };
        slot.in_flight_roots.reserve(roots.len());
        for root in roots {
            slot.in_flight_roots.push(root.retain()?);
        }
        Ok(())
    }

    /// Waits for any in-flight GPU consumers and drops every allocated slab
    /// and memoized view, returning their unified memory immediately.
    pub(crate) fn release_all_slots(&mut self, runtime: &MlxRuntime) {
        for slot in &mut self.slots {
            let _ = wait_for_slot_in_flight_roots(runtime, &mut slot.in_flight_roots);
        }
        self.slots.clear();
        self.next_slot_index = 0;
    }

    fn ensure_slots_allocated(
        &mut self,
        runtime: &MlxRuntime,
        target_slots: usize,
    ) -> Result<(), TextExecutionError> {
        if self.slots.len() >= target_slots || self.slot_capacity_bytes == 0 {
            return Ok(());
        }
        let missing_slot_count = target_slots - self.slots.len();
        let new_slabs =
            allocate_detached_uint8_slabs(runtime, missing_slot_count, self.slot_capacity_bytes)?;
        let layer_count = self.layer_layouts.len();
        for slab in new_slabs {
            let mut views_by_layer = Vec::with_capacity(layer_count);
            views_by_layer.resize_with(layer_count, Option::default);
            self.slots.push(DenseStreamingSlot {
                slab,
                in_flight_roots: Vec::new(),
                views_by_layer,
            });
        }
        Ok(())
    }

    #[cfg(unix)]
    fn ensure_record_reader(&mut self) -> Result<(), TextExecutionError> {
        if self.record_reader.is_some() {
            return Ok(());
        }
        let reader =
            expert_record_reader::ExpertRecordReader::new(DENSE_STREAMING_READER_HELPER_THREADS)
                .map_err(|reader_error| TextExecutionError::WeightSourceDescriptor {
                    description: "could not start dense layer streaming record reader",
                    source: std::io::Error::other(reader_error.to_string()),
                })?;
        self.record_reader = Some(reader);
        Ok(())
    }

    #[cfg(unix)]
    fn ensure_mapped_shards(&mut self, shard_files: &[Option<File>]) {
        if self.mapped_shards.len() < shard_files.len() {
            self.mapped_shards
                .resize_with(shard_files.len(), Option::default);
        }
        for (shard_index, shard_file) in shard_files.iter().enumerate() {
            if self.mapped_shards[shard_index].is_some() {
                continue;
            }
            let Some(file) = shard_file.as_ref() else {
                continue;
            };
            if let Ok(Some(mapped)) = expert_record_reader::MappedReadOnlyFile::map(file) {
                self.mapped_shards[shard_index] = Some(mapped);
            }
        }
    }
}

fn wait_for_slot_in_flight_roots(
    runtime: &MlxRuntime,
    in_flight_roots: &mut Vec<MlxArray>,
) -> Result<(), TextExecutionError> {
    if in_flight_roots.is_empty() {
        return Ok(());
    }
    let root_refs: Vec<&MlxArray> = in_flight_roots.iter().collect();
    let eval_result = runtime.evaluate_arrays(&root_refs);
    in_flight_roots.clear();
    eval_result?;
    Ok(())
}

/// Retains pre-built zero-copy views for `(slot, layer_index)`, lazily creating
/// the `slice` + `view` + `reshape` metadata once on the first stream of that
/// `(slot, layer_index)` pair.
fn retain_or_build_layer_views(
    runtime: &MlxRuntime,
    slot: &mut DenseStreamingSlot,
    layer_index: usize,
    layout: &DenseLayerSlabLayout,
) -> Result<HashMap<String, MlxArray>, TextExecutionError> {
    if slot.views_by_layer[layer_index].is_none() {
        let mut built_views = Vec::with_capacity(layout.tensors.len());
        for tensor in &layout.tensors {
            let view = build_tensor_slab_view(runtime, &slot.slab, tensor)?;
            built_views.push((tensor.canonical_name.clone(), view));
        }
        slot.views_by_layer[layer_index] = Some(built_views);
    }
    let memoized_views = slot.views_by_layer[layer_index]
        .as_ref()
        .expect("views populated above");
    let mut layer_tensors = HashMap::with_capacity(memoized_views.len());
    for (canonical_name, view_array) in memoized_views {
        layer_tensors.insert(canonical_name.clone(), view_array.retain()?);
    }
    Ok(layer_tensors)
}

fn build_tensor_slab_view(
    runtime: &MlxRuntime,
    slab: &MlxArray,
    tensor: &DenseSlabTensorPlan,
) -> Result<MlxArray, TextExecutionError> {
    let start_offset = i32::try_from(tensor.slab_byte_offset).map_err(|_| {
        invalid_slab_layout(&tensor.canonical_name, "slab byte offset exceeds int32")
    })?;
    let end_offset = i32::try_from(
        tensor
            .slab_byte_offset
            .checked_add(tensor.byte_count)
            .ok_or_else(|| invalid_slab_layout(&tensor.canonical_name, "slab slice overflow"))?,
    )
    .map_err(|_| invalid_slab_layout(&tensor.canonical_name, "slab end offset exceeds int32"))?;
    let byte_slice = runtime.slice(slab, &[start_offset], &[end_offset], &[1])?;
    let typed_view = if tensor.dtype == MlxDtype::UInt8 {
        byte_slice
    } else {
        runtime.view(&byte_slice, tensor.dtype)?
    };
    Ok(runtime.reshape(&typed_view, &tensor.shape)?)
}

#[cfg(unix)]
fn mapped_shard_at(
    mapped_shards: &[Option<expert_record_reader::MappedReadOnlyFile>],
    shard_position: usize,
) -> Option<&expert_record_reader::MappedReadOnlyFile> {
    mapped_shards.get(shard_position).and_then(Option::as_ref)
}

#[cfg(unix)]
fn layer_is_resident_in_macos_file_cache(
    mapped_shards: &[Option<expert_record_reader::MappedReadOnlyFile>],
    layout: &DenseLayerSlabLayout,
) -> bool {
    if layout.tensors.is_empty() {
        return false;
    }
    // Every tensor must fit inside an available read-only shard mapping before
    // we skip `preadv`.
    for tensor in &layout.tensors {
        let Some(mapped) = mapped_shard_at(mapped_shards, tensor.shard_position) else {
            return false;
        };
        if mapped
            .slice_at(tensor.file_start_offset, tensor.byte_count)
            .is_none()
        {
            return false;
        }
    }
    let sample_step = (layout.tensors.len() / LAYER_RESIDENCY_SAMPLE_COUNT).max(1);
    for tensor in layout.tensors.iter().step_by(sample_step) {
        let Some(mapped) = mapped_shard_at(mapped_shards, tensor.shard_position) else {
            return false;
        };
        if !mapped.is_page_resident(tensor.file_start_offset) {
            return false;
        }
        if tensor.byte_count > 1 {
            let last_byte_offset = tensor.file_start_offset + (tensor.byte_count as u64 - 1);
            if !mapped.is_page_resident(last_byte_offset) {
                return false;
            }
        }
    }
    true
}

#[cfg(unix)]
fn split_slab_tensor_slices<'slab>(
    layout: &DenseLayerSlabLayout,
    slab_bytes: &'slab mut [u8],
) -> Result<Vec<(&'slab mut [u8], usize)>, TextExecutionError> {
    let mut remaining_slab = slab_bytes.get_mut(..layout.aligned_byte_count).ok_or(
        TextExecutionError::InvalidInput {
            description: "dense streaming slab is smaller than the layer layout",
        },
    )?;
    let mut current_offset = 0_usize;
    let mut tensor_slices = Vec::with_capacity(layout.tensors.len());
    for (tensor_index, tensor) in layout.tensors.iter().enumerate() {
        let padding_bytes = tensor.slab_byte_offset.saturating_sub(current_offset);
        let (_, after_padding) = remaining_slab.split_at_mut(padding_bytes);
        let (tensor_slice, tail_slab) = after_padding.split_at_mut(tensor.byte_count);
        remaining_slab = tail_slab;
        current_offset = tensor.slab_byte_offset + tensor.byte_count;
        if !tensor_slice.is_empty() {
            tensor_slices.push((tensor_slice, tensor_index));
        }
    }
    Ok(tensor_slices)
}

#[cfg(unix)]
fn copy_layout_from_mapped_shards_unix(
    reader: &expert_record_reader::ExpertRecordReader,
    mapped_shards: &[Option<expert_record_reader::MappedReadOnlyFile>],
    layout: &DenseLayerSlabLayout,
    slab_bytes: &mut [u8],
) -> Result<(), TextExecutionError> {
    let mut memory_copies = Vec::with_capacity(layout.tensors.len() * 2);
    for (tensor_slice, tensor_index) in split_slab_tensor_slices(layout, slab_bytes)? {
        let tensor = &layout.tensors[tensor_index];
        let mapped_shard = mapped_shard_at(mapped_shards, tensor.shard_position).ok_or(
            TextExecutionError::InvalidInput {
                description: "a dense layer copy names a shard without a read-only mapping",
            },
        )?;
        let source_slice = mapped_shard
            .slice_at(tensor.file_start_offset, tensor.byte_count)
            .ok_or(TextExecutionError::InvalidInput {
                description: "a dense layer tensor extends past its mapped shard",
            })?;
        for (source_chunk, destination_chunk) in source_slice
            .chunks(MAX_PARALLEL_RECORD_CHUNK_BYTES)
            .zip(tensor_slice.chunks_mut(MAX_PARALLEL_RECORD_CHUNK_BYTES))
        {
            memory_copies.push(expert_record_reader::MemoryCopy {
                source: source_chunk,
                destination: destination_chunk,
            });
        }
    }
    reader
        .copy_parallel(&mut memory_copies)
        .map_err(|copy_error| TextExecutionError::WeightSourceDescriptor {
            description: "failed to copy resident dense layer into pre-mapped slab",
            source: std::io::Error::other(copy_error.to_string()),
        })
}

#[cfg(unix)]
fn read_layout_into_slab_unix(
    reader: &expert_record_reader::ExpertRecordReader,
    shard_files: &[Option<File>],
    mapped_shards: &[Option<expert_record_reader::MappedReadOnlyFile>],
    layout: &DenseLayerSlabLayout,
    slab_bytes: &mut [u8],
) -> Result<(), TextExecutionError> {
    if layer_is_resident_in_macos_file_cache(mapped_shards, layout) {
        return copy_layout_from_mapped_shards_unix(reader, mapped_shards, layout, slab_bytes);
    }
    use std::os::fd::AsFd;
    let mut record_reads = Vec::with_capacity(layout.tensors.len() * 2);
    for (tensor_slice, tensor_index) in split_slab_tensor_slices(layout, slab_bytes)? {
        let tensor = &layout.tensors[tensor_index];
        let shard_file = shard_files
            .get(tensor.shard_position)
            .and_then(Option::as_ref)
            .ok_or(TextExecutionError::InvalidInput {
                description: "a dense layer read names a shard without a retained descriptor",
            })?;
        let mut chunk_file_offset = tensor.file_start_offset;
        for chunk in tensor_slice.chunks_mut(MAX_PARALLEL_RECORD_CHUNK_BYTES) {
            let chunk_len = chunk.len() as u64;
            record_reads.push(expert_record_reader::RecordRead {
                file: shard_file.as_fd(),
                file_offset: chunk_file_offset,
                destinations: vec![chunk],
            });
            chunk_file_offset = chunk_file_offset.saturating_add(chunk_len);
        }
    }
    reader.read(&mut record_reads).map_err(|read_error| {
        TextExecutionError::WeightSourceDescriptor {
            description: "failed to read streamed dense layer into pre-mapped slab",
            source: std::io::Error::other(read_error.to_string()),
        }
    })
}

#[cfg(not(unix))]
fn read_layout_into_slab_fallback(
    shard_files: &[Option<File>],
    layout: &DenseLayerSlabLayout,
    slab_bytes: &mut [u8],
) -> Result<(), TextExecutionError> {
    for tensor in &layout.tensors {
        let shard_file = shard_files
            .get(tensor.shard_position)
            .and_then(Option::as_ref)
            .ok_or(TextExecutionError::InvalidInput {
                description: "a dense layer read names a shard without a retained descriptor",
            })?;
        let destination =
            &mut slab_bytes[tensor.slab_byte_offset..tensor.slab_byte_offset + tensor.byte_count];
        crate::qwen3_5_core::model::disk_embedding_rows::read_exact_at_file_offset(
            shard_file,
            tensor.file_start_offset,
            destination,
        )?;
    }
    Ok(())
}

fn build_slab_tensor_plan(
    shard_position: usize,
    tensor_range: &DenseLayerTensorRange,
    slab_byte_offset: usize,
) -> Result<DenseSlabTensorPlan, TextExecutionError> {
    let raw_byte_count = tensor_range
        .file_end_offset
        .saturating_sub(tensor_range.file_start_offset);
    let byte_count = usize::try_from(raw_byte_count).map_err(|_| {
        invalid_slab_layout(
            &tensor_range.canonical_name,
            "tensor byte count exceeds usize",
        )
    })?;
    let dtype = crate::qwen3_5_core::model::disk_embedding_rows::parse_safetensors_dtype(
        &tensor_range.stored_dtype,
    )
    .ok_or_else(|| {
        invalid_slab_layout(
            &tensor_range.canonical_name,
            "unsupported SafeTensors dtype for dense streaming slab",
        )
    })?;
    let mut shape = Vec::with_capacity(tensor_range.shape.len());
    for &dimension in &tensor_range.shape {
        shape.push(i32::try_from(dimension).map_err(|_| {
            invalid_slab_layout(
                &tensor_range.canonical_name,
                "tensor dimension exceeds MLX int32 range",
            )
        })?);
    }
    Ok(DenseSlabTensorPlan {
        canonical_name: tensor_range.canonical_name.clone(),
        shard_position,
        file_start_offset: tensor_range.file_start_offset,
        byte_count,
        slab_byte_offset,
        dtype,
        shape,
    })
}

fn align_up(offset: usize, alignment: usize) -> Result<usize, TextExecutionError> {
    let remainder = offset % alignment;
    if remainder == 0 {
        return Ok(offset);
    }
    offset
        .checked_add(alignment - remainder)
        .ok_or(TextExecutionError::InvalidInput {
            description: "dense streaming slab alignment overflowed usize",
        })
}

fn invalid_slab_layout(tensor_name: &str, description: &'static str) -> TextExecutionError {
    TextExecutionError::InvalidTensor {
        tensor_name: tensor_name.to_owned(),
        description,
    }
}

#[cfg(test)]
#[path = "dense_streaming_slots_tests.rs"]
mod dense_streaming_slots_tests;
