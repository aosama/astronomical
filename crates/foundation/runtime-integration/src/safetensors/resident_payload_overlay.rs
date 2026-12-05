//! Resident RAM overlay validation and gap-reading support for
//! `bounded_range_reader`.
//!
//! When warm experts are already held in `astro_expert_cache`, a complete-layer
//! prefill span can copy those resident bytes directly from RAM and issue
//! positional SSD reads only for the uncovered gaps.

use std::fs::File;

use super::bounded_range_read_concurrency::{SourcePiece, read_source_pieces};
use super::bounded_range_reader::{IntervalPiece, plan_interval_pieces};
use super::lazy_map::{BoundedReadInterval, ResidentPayloadOverlay, ResidentPayloadSlice};
use super::read_metrics::PositionalFileReadMetrics;
use crate::MlxRuntimeError;

/// Validates and sorts `resident_overlay` slices so every slice stays within
/// both its owning array and the virtual payload without overlapping.
pub(super) fn validate_resident_overlay(
    mut resident_overlay: ResidentPayloadOverlay,
    total_payload_bytes: u64,
) -> Result<ResidentPayloadOverlay, MlxRuntimeError> {
    let owner_byte_counts: Vec<usize> = resident_overlay
        .owners
        .iter()
        .map(|owner| owner.as_bytes().len())
        .collect();
    validate_resident_overlay_slices(
        &mut resident_overlay.slices,
        &owner_byte_counts,
        total_payload_bytes,
    )?;
    Ok(resident_overlay)
}

fn overlay_validation_error(description: &str) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: "validate resident payload overlay",
        description: description.to_owned(),
    }
}

/// Pure validator for resident payload overlay slices against their owning
/// buffer lengths and the virtual payload length.
pub(super) fn validate_resident_overlay_slices(
    resident_slices: &mut Vec<ResidentPayloadSlice>,
    owner_byte_counts: &[usize],
    total_payload_bytes: u64,
) -> Result<(), MlxRuntimeError> {
    resident_slices.retain(|resident_slice| resident_slice.byte_count > 0);
    resident_slices.sort_by_key(|resident_slice| resident_slice.virtual_payload_offset);
    let mut previous_virtual_end = 0_u64;
    for resident_slice in resident_slices.iter() {
        let &owner_byte_count = owner_byte_counts
            .get(resident_slice.owner_index)
            .ok_or_else(|| {
                overlay_validation_error("resident slice references a missing owner array")
            })?;
        let owner_end = resident_slice
            .owner_byte_offset
            .checked_add(resident_slice.byte_count)
            .ok_or_else(|| overlay_validation_error("resident slice owner offset overflowed"))?;
        if owner_end > owner_byte_count {
            return Err(overlay_validation_error(
                "resident slice exceeds its owning array bounds",
            ));
        }
        let virtual_end = resident_slice
            .virtual_payload_offset
            .checked_add(resident_slice.byte_count as u64)
            .ok_or_else(|| overlay_validation_error("resident slice virtual offset overflowed"))?;
        if resident_slice.virtual_payload_offset < previous_virtual_end
            || virtual_end > total_payload_bytes
        {
            return Err(overlay_validation_error(
                "resident slices overlap or exceed the virtual payload",
            ));
        }
        previous_virtual_end = virtual_end;
    }
    Ok(())
}

/// Copies resident RAM slices for the requested span and reads only the
/// uncovered gaps from `source_file` via the parallel piece pool.
#[allow(clippy::too_many_arguments)]
pub(super) fn read_payload_with_resident_overlay(
    source_file: &File,
    intervals: &[BoundedReadInterval],
    resident_overlay: &ResidentPayloadOverlay,
    expert_file_read_metrics: Option<&PositionalFileReadMetrics>,
    destination: &mut [u8],
    destination_offset: usize,
    byte_count: usize,
    virtual_payload_offset: u64,
) -> bool {
    let request_end = virtual_payload_offset + byte_count as u64;
    let resident_slices = &resident_overlay.slices;
    let first_candidate = resident_slices.partition_point(|resident_slice| {
        resident_slice.virtual_payload_offset + resident_slice.byte_count as u64
            <= virtual_payload_offset
    });
    let mut file_pieces = Vec::new();
    let mut cursor_virtual = virtual_payload_offset;
    let mut cursor_destination = destination_offset;
    for resident_slice in &resident_slices[first_candidate..] {
        if resident_slice.virtual_payload_offset >= request_end {
            break;
        }
        if resident_slice.virtual_payload_offset > cursor_virtual {
            let gap_bytes = (resident_slice.virtual_payload_offset - cursor_virtual) as usize;
            if !append_planned_file_pieces(
                intervals,
                &mut file_pieces,
                cursor_destination,
                gap_bytes,
                cursor_virtual,
            ) {
                return false;
            }
            cursor_virtual += gap_bytes as u64;
            cursor_destination += gap_bytes;
        }
        let offset_in_slice = (cursor_virtual - resident_slice.virtual_payload_offset) as usize;
        let overlap_bytes = (resident_slice.byte_count - offset_in_slice)
            .min((request_end - cursor_virtual) as usize);
        let owner_bytes = resident_overlay.owners[resident_slice.owner_index].as_bytes();
        let owner_source_start = resident_slice.owner_byte_offset + offset_in_slice;
        destination[cursor_destination..cursor_destination + overlap_bytes]
            .copy_from_slice(&owner_bytes[owner_source_start..owner_source_start + overlap_bytes]);
        cursor_virtual += overlap_bytes as u64;
        cursor_destination += overlap_bytes;
    }
    if cursor_virtual < request_end {
        let tail_bytes = (request_end - cursor_virtual) as usize;
        if !append_planned_file_pieces(
            intervals,
            &mut file_pieces,
            cursor_destination,
            tail_bytes,
            cursor_virtual,
        ) {
            return false;
        }
    }
    if file_pieces.is_empty() {
        return true;
    }
    read_source_pieces(
        source_file,
        claim_disjoint_piece_destinations(destination, &file_pieces),
        expert_file_read_metrics,
    )
}

fn append_planned_file_pieces(
    intervals: &[BoundedReadInterval],
    file_pieces: &mut Vec<IntervalPiece>,
    destination_offset: usize,
    byte_count: usize,
    virtual_payload_offset: u64,
) -> bool {
    let Some(planned_pieces) = plan_interval_pieces(
        intervals,
        destination_offset,
        byte_count,
        virtual_payload_offset,
    ) else {
        return false;
    };
    file_pieces.extend(planned_pieces);
    true
}

/// Splits `destination` into disjoint mutable slices for file pieces that may
/// have gaps between them (already filled by resident RAM copies).
pub(super) fn claim_disjoint_piece_destinations<'destination>(
    destination: &'destination mut [u8],
    interval_pieces: &[IntervalPiece],
) -> Vec<SourcePiece<'destination>> {
    let mut unclaimed_destination = destination;
    let mut consumed_offset = 0_usize;
    let mut source_pieces = Vec::with_capacity(interval_pieces.len());
    for interval_piece in interval_pieces {
        let gap_before_piece = interval_piece.destination_offset - consumed_offset;
        let (_, from_piece_start) =
            std::mem::take(&mut unclaimed_destination).split_at_mut(gap_before_piece);
        let (piece_destination, remaining_destination) =
            from_piece_start.split_at_mut(interval_piece.byte_count);
        source_pieces.push(SourcePiece {
            destination: piece_destination,
            source_file_offset: interval_piece.source_file_offset,
        });
        consumed_offset = interval_piece.destination_offset + interval_piece.byte_count;
        unclaimed_destination = remaining_destination;
    }
    source_pieces
}
