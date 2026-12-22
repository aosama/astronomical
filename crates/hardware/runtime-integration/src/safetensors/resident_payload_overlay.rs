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

struct ResidentCopyPlan {
    destination_offset: usize,
    owner_index: usize,
    owner_source_start: usize,
    byte_count: usize,
}

/// Copies resident RAM slices for the requested span and reads only the
/// uncovered gaps from `source_file` via the parallel piece pool.
///
/// When both RAM copies and SSD gap reads are needed, the RAM copies run on a
/// scoped thread concurrently with the NVMe reads so tens of gigabytes of
/// layer-to-layer host copies overlap with storage DMA instead of stalling
/// before the first `pread`.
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
    let Some((file_pieces, ram_copy_plans)) = plan_overlay_pieces(
        intervals,
        &resident_overlay.slices,
        destination_offset,
        byte_count,
        virtual_payload_offset,
    ) else {
        return false;
    };
    if file_pieces.is_empty() {
        execute_resident_copies(destination, resident_overlay, &ram_copy_plans);
        return true;
    }
    if ram_copy_plans.is_empty() {
        return read_source_pieces(
            source_file,
            claim_disjoint_piece_destinations(destination, &file_pieces),
            expert_file_read_metrics,
        );
    }
    let DisjointOverlayDestinations {
        source_pieces,
        ram_copy_slices,
    } = claim_disjoint_file_and_ram_destinations(
        destination,
        resident_overlay,
        &file_pieces,
        &ram_copy_plans,
    );
    std::thread::scope(|scope| {
        scope.spawn(move || {
            for (destination_slice, source_slice) in ram_copy_slices {
                destination_slice.copy_from_slice(source_slice);
            }
        });
        read_source_pieces(source_file, source_pieces, expert_file_read_metrics)
    })
}

fn plan_overlay_pieces(
    intervals: &[BoundedReadInterval],
    resident_slices: &[ResidentPayloadSlice],
    destination_offset: usize,
    byte_count: usize,
    virtual_payload_offset: u64,
) -> Option<(Vec<IntervalPiece>, Vec<ResidentCopyPlan>)> {
    let request_end = virtual_payload_offset + byte_count as u64;
    let first_candidate = resident_slices.partition_point(|resident_slice| {
        resident_slice.virtual_payload_offset + resident_slice.byte_count as u64
            <= virtual_payload_offset
    });
    let mut file_pieces = Vec::new();
    let mut ram_copy_plans = Vec::new();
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
                return None;
            }
            cursor_virtual += gap_bytes as u64;
            cursor_destination += gap_bytes;
        }
        let offset_in_slice = (cursor_virtual - resident_slice.virtual_payload_offset) as usize;
        let overlap_bytes = (resident_slice.byte_count - offset_in_slice)
            .min((request_end - cursor_virtual) as usize);
        ram_copy_plans.push(ResidentCopyPlan {
            destination_offset: cursor_destination,
            owner_index: resident_slice.owner_index,
            owner_source_start: resident_slice.owner_byte_offset + offset_in_slice,
            byte_count: overlap_bytes,
        });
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
            return None;
        }
    }
    Some((file_pieces, ram_copy_plans))
}

fn execute_resident_copies(
    destination: &mut [u8],
    resident_overlay: &ResidentPayloadOverlay,
    ram_copy_plans: &[ResidentCopyPlan],
) {
    for copy_plan in ram_copy_plans {
        let owner_bytes = resident_overlay.owners[copy_plan.owner_index].as_bytes();
        destination
            [copy_plan.destination_offset..copy_plan.destination_offset + copy_plan.byte_count]
            .copy_from_slice(
                &owner_bytes[copy_plan.owner_source_start
                    ..copy_plan.owner_source_start + copy_plan.byte_count],
            );
    }
}

/// Disjoint destination slices for concurrent storage reads and RAM copies.
struct DisjointOverlayDestinations<'destination, 'overlay> {
    source_pieces: Vec<SourcePiece<'destination>>,
    ram_copy_slices: Vec<(&'destination mut [u8], &'overlay [u8])>,
}

/// Splits `destination` in one ascending pass into disjoint mutable slices for
/// file reads and resident RAM copies so both can execute concurrently safely.
/// `plan_overlay_pieces` emits both lists in strictly non-overlapping ascending
/// destination-offset order.
fn claim_disjoint_file_and_ram_destinations<'destination, 'overlay>(
    destination: &'destination mut [u8],
    resident_overlay: &'overlay ResidentPayloadOverlay,
    file_pieces: &[IntervalPiece],
    ram_copy_plans: &[ResidentCopyPlan],
) -> DisjointOverlayDestinations<'destination, 'overlay> {
    let mut unclaimed_destination = destination;
    let mut consumed_offset = 0_usize;
    let mut source_pieces = Vec::with_capacity(file_pieces.len());
    let mut ram_copy_slices = Vec::with_capacity(ram_copy_plans.len());
    let mut file_piece_index = 0_usize;
    let mut ram_plan_index = 0_usize;
    while file_piece_index < file_pieces.len() || ram_plan_index < ram_copy_plans.len() {
        let should_claim_file_piece = match (
            file_pieces.get(file_piece_index),
            ram_copy_plans.get(ram_plan_index),
        ) {
            (Some(file_piece), Some(ram_plan)) => {
                file_piece.destination_offset < ram_plan.destination_offset
            }
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (None, None) => break,
        };
        if should_claim_file_piece {
            let file_piece = &file_pieces[file_piece_index];
            let piece_destination = claim_next_destination_slice(
                &mut unclaimed_destination,
                &mut consumed_offset,
                file_piece.destination_offset,
                file_piece.byte_count,
            );
            source_pieces.push(SourcePiece {
                destination: piece_destination,
                source_file_offset: file_piece.source_file_offset,
            });
            file_piece_index += 1;
        } else {
            let ram_plan = &ram_copy_plans[ram_plan_index];
            let copy_destination = claim_next_destination_slice(
                &mut unclaimed_destination,
                &mut consumed_offset,
                ram_plan.destination_offset,
                ram_plan.byte_count,
            );
            let owner_bytes = resident_overlay.owners[ram_plan.owner_index].as_bytes();
            let copy_source = &owner_bytes
                [ram_plan.owner_source_start..ram_plan.owner_source_start + ram_plan.byte_count];
            ram_copy_slices.push((copy_destination, copy_source));
            ram_plan_index += 1;
        }
    }
    DisjointOverlayDestinations {
        source_pieces,
        ram_copy_slices,
    }
}

/// Advances `unclaimed_destination` past any gap before `target_offset` and
/// returns the disjoint mutable slice of length `byte_count`.
fn claim_next_destination_slice<'destination>(
    unclaimed_destination: &mut &'destination mut [u8],
    consumed_offset: &mut usize,
    target_offset: usize,
    byte_count: usize,
) -> &'destination mut [u8] {
    let gap_before_slice = target_offset - *consumed_offset;
    let (_, slice_and_tail) = std::mem::take(unclaimed_destination).split_at_mut(gap_before_slice);
    let (claimed_slice, remaining_destination) = slice_and_tail.split_at_mut(byte_count);
    *consumed_offset = target_offset + byte_count;
    *unclaimed_destination = remaining_destination;
    claimed_slice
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
