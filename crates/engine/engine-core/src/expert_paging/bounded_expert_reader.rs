//! Bounded SafeTensors loading for one Rust-selected expert page.
//!
//! # Why this exists
//!
//! A model shard can contain far more expert data than one forward needs. Asking
//! the ordinary SafeTensors loader to open the whole shard would make a routed
//! top-K decode miss behave like a whole-shard load. The manifest built earlier
//! in the pipeline instead describes only the exact source byte intervals for the
//! selected experts. This module turns that validated description into lazy MLX
//! arrays without teaching this generic reader anything about Qwen projections.
//!
//! # Ownership and ordering
//!
//! 1. The caller has already validated tensor geometry and selected experts.
//! 2. Each source shard receives a synthetic SafeTensors header whose offsets
//!    refer to a compact *virtual* payload.
//! 3. The bounded MLX reader presents exact ranges from the real file as that
//!    virtual payload. Gaps and unselected experts are never part of the request.
//! 4. Arrays remain lazy until the model evaluates them. Keeping file ownership
//!    inside the bounded load result is therefore required for correctness.
//! 5. The returned name-to-array map is consumed by the architecture-specific
//!    page builder, which gives the arrays their gate/up/down meaning.
//!
//! The optional positional-read metrics count logical reads issued by this path.
//! They are not proof of equal physical SSD traffic; macOS may satisfy reads from
//! the `macos_file_cache`.

use std::{collections::HashMap, sync::Arc};

use runtime_integration::{
    PositionalFileReadMetrics, ResidentPayloadOverlay, ResidentPayloadSlice, RetainedEvaluatedArray,
};

use super::quantized_expert_manifest::{
    ExpertManifestError, QuantizedExpertPageManifest, QuantizedExpertShardManifest,
};
use mlx_bridge::MlxArray;

/// Resident table tensors already sitting in `astro_expert_cache` that can
/// fulfill matching expert rows from RAM instead of reading storage.
pub struct ResidentTensorOverlay {
    /// Evaluated, row-contiguous warm-table tensors keyed by `"<proj>.<param>"`
    /// (matching `QuantizedExpertTensorRange::tensor_name`).
    pub resident_arrays_by_tensor_name: HashMap<String, RetainedEvaluatedArray>,
    /// `(global_expert_id, warm_table_slot)` pairs resident in those arrays.
    pub resident_expert_slots: Vec<(usize, usize)>,
}

/// Loads only the validated tensor ranges described by one expert-page manifest.
///
/// This is public so architecture-neutral acceptance tools can compare the
/// production bounded-reader baseline with alternative expert-pack layouts.
pub fn load_quantized_expert_page(
    runtime: &runtime_integration::MlxRuntime,
    page_manifest: &QuantizedExpertPageManifest,
    expert_file_read_metrics: Option<Arc<PositionalFileReadMetrics>>,
) -> Result<HashMap<String, MlxArray>, ExpertManifestError> {
    let (loaded_tensors, _) = load_quantized_expert_page_with_resident_overlay(
        runtime,
        page_manifest,
        None,
        expert_file_read_metrics,
    )?;
    Ok(loaded_tensors)
}

/// Like [`load_quantized_expert_page`], copying any expert rows present in
/// `resident_overlay` directly from RAM and returning `(tensors, avoided_bytes)`.
pub fn load_quantized_expert_page_with_resident_overlay(
    runtime: &runtime_integration::MlxRuntime,
    page_manifest: &QuantizedExpertPageManifest,
    resident_overlay: Option<&ResidentTensorOverlay>,
    expert_file_read_metrics: Option<Arc<PositionalFileReadMetrics>>,
) -> Result<(HashMap<String, MlxArray>, u64), ExpertManifestError> {
    let mut loaded_tensors = HashMap::new();
    let mut total_avoided_bytes = 0_u64;
    for source_manifest in &page_manifest.source_manifests {
        let (shard_overlay, shard_avoided_bytes) =
            build_shard_resident_overlay(page_manifest, source_manifest, resident_overlay)?;
        total_avoided_bytes = total_avoided_bytes.saturating_add(shard_avoided_bytes);
        let shard_tensors = load_shard_manifest(
            runtime,
            source_manifest,
            shard_overlay,
            expert_file_read_metrics.as_ref().map(Arc::clone),
        )?;
        for (tensor_name, tensor) in shard_tensors {
            if loaded_tensors.insert(tensor_name, tensor).is_some() {
                return Err(ExpertManifestError::OverlappingSourceIntervals {
                    source_file_offset: 0,
                });
            }
        }
    }
    Ok((loaded_tensors, total_avoided_bytes))
}

fn build_shard_resident_overlay(
    page_manifest: &QuantizedExpertPageManifest,
    source_manifest: &QuantizedExpertShardManifest,
    resident_overlay: Option<&ResidentTensorOverlay>,
) -> Result<(ResidentPayloadOverlay, u64), ExpertManifestError> {
    let Some(resident_overlay) = resident_overlay else {
        return Ok((ResidentPayloadOverlay::default(), 0));
    };
    let page_expert_count = page_manifest.expert_ids.len();
    if page_expert_count == 0 || resident_overlay.resident_expert_slots.is_empty() {
        return Ok((ResidentPayloadOverlay::default(), 0));
    }
    let mut owners = Vec::new();
    let mut slices = Vec::new();
    let mut avoided_bytes = 0_u64;
    for tensor_range in &source_manifest.tensor_ranges {
        let Some(resident_array) = resident_overlay
            .resident_arrays_by_tensor_name
            .get(&tensor_range.tensor_name)
        else {
            continue;
        };
        if tensor_range.byte_count % page_expert_count != 0 {
            continue;
        }
        let bytes_per_expert = tensor_range.byte_count / page_expert_count;
        if bytes_per_expert == 0 {
            continue;
        }
        let cloned_owner = RetainedEvaluatedArray::retain_from_shared(resident_array);
        let owner_byte_len = cloned_owner.as_bytes().len();
        let owner_index = owners.len();
        let mut added_any_slice = false;
        for &(expert_id, table_slot) in &resident_overlay.resident_expert_slots {
            let Some(&page_slot_u32) = page_manifest.page_slot_by_global_expert_id.get(expert_id)
            else {
                continue;
            };
            if page_slot_u32 == u32::MAX {
                continue;
            }
            let owner_byte_offset = table_slot.saturating_mul(bytes_per_expert);
            if owner_byte_offset.saturating_add(bytes_per_expert) > owner_byte_len {
                continue;
            }
            let virtual_payload_offset = tensor_range
                .virtual_payload_offset
                .saturating_add((page_slot_u32 as u64).saturating_mul(bytes_per_expert as u64));
            slices.push(ResidentPayloadSlice {
                virtual_payload_offset,
                owner_index,
                owner_byte_offset,
                byte_count: bytes_per_expert,
            });
            avoided_bytes = avoided_bytes.saturating_add(bytes_per_expert as u64);
            added_any_slice = true;
        }
        if added_any_slice {
            owners.push(cloned_owner);
        }
    }
    Ok((ResidentPayloadOverlay { slices, owners }, avoided_bytes))
}

fn load_shard_manifest(
    runtime: &runtime_integration::MlxRuntime,
    source_manifest: &QuantizedExpertShardManifest,
    shard_resident_overlay: ResidentPayloadOverlay,
    expert_file_read_metrics: Option<Arc<PositionalFileReadMetrics>>,
) -> Result<HashMap<String, MlxArray>, ExpertManifestError> {
    let synthetic_header_bytes = source_manifest.rebased_safetensors_header()?;
    let source_file = std::fs::File::open(&source_manifest.source_file).map_err(|source| {
        ExpertManifestError::SafetensorsHeader(
            super::safetensors_header::SafetensorsHeaderError::Io(source),
        )
    })?;
    let source_intervals = source_manifest
        .source_intervals
        .iter()
        .map(|source_interval| runtime_integration::BoundedReadInterval {
            virtual_payload_offset: source_interval.virtual_payload_offset,
            source_file_offset: source_interval.source_file_offset,
            source_byte_count: source_interval.source_byte_count,
        })
        .collect();
    let load_result = runtime
        .load_safetensors_from_bounded_ranges_with_resident_overlay(
            source_file,
            synthetic_header_bytes,
            source_intervals,
            shard_resident_overlay,
            source_manifest.payload_byte_count,
            expert_file_read_metrics,
        )
        .map_err(|source| ExpertManifestError::ReaderError {
            description: source.to_string(),
        })?;
    // Do not return every tensor the synthetic loader happens to expose. Iterate
    // the validated plan so the architecture layer receives exactly the names it
    // requested and a missing lazy array becomes a typed error at this boundary.
    source_manifest
        .tensor_ranges
        .iter()
        .map(|tensor_range| {
            load_result
                .tensor(&tensor_range.tensor_name)
                .map(|tensor| (tensor_range.tensor_name.clone(), tensor))
                .map_err(|source| ExpertManifestError::ReaderError {
                    description: source.to_string(),
                })
        })
        .collect()
}
