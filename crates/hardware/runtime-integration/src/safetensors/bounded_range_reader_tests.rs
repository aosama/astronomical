//! Span planning for the bounded multi-range reader: how one virtual span
//! MLX asks for is cut into per-interval source reads.

use super::super::resident_payload_overlay::{
    claim_disjoint_piece_destinations, validate_resident_overlay, validate_resident_overlay_slices,
};
use super::{IntervalPiece, plan_interval_pieces};
use crate::safetensors::lazy_map::{
    BoundedReadInterval, ResidentPayloadOverlay, ResidentPayloadSlice,
};

/// Three intervals tiling a 60-byte virtual payload from scattered source
/// offsets, the shape a routed page of three experts produces.
fn three_scattered_intervals() -> Vec<BoundedReadInterval> {
    vec![
        BoundedReadInterval {
            virtual_payload_offset: 0,
            source_file_offset: 1_000,
            source_byte_count: 20,
        },
        BoundedReadInterval {
            virtual_payload_offset: 20,
            source_file_offset: 5_000,
            source_byte_count: 20,
        },
        BoundedReadInterval {
            virtual_payload_offset: 40,
            source_file_offset: 9_000,
            source_byte_count: 20,
        },
    ]
}

fn piece_triples(interval_pieces: &[IntervalPiece]) -> Vec<(usize, usize, u64)> {
    interval_pieces
        .iter()
        .map(|interval_piece| {
            (
                interval_piece.destination_offset,
                interval_piece.byte_count,
                interval_piece.source_file_offset,
            )
        })
        .collect()
}

#[test]
fn should_plan_one_piece_per_interval_for_a_span_covering_every_interval() {
    let interval_pieces =
        plan_interval_pieces(&three_scattered_intervals(), 0, 60, 0).expect("the span is covered");
    assert_eq!(
        piece_triples(&interval_pieces),
        vec![(0, 20, 1_000), (20, 20, 5_000), (40, 20, 9_000)]
    );
}

#[test]
fn should_plan_a_single_piece_for_a_span_inside_one_interval() {
    let interval_pieces =
        plan_interval_pieces(&three_scattered_intervals(), 0, 6, 22).expect("the span is covered");
    assert_eq!(piece_triples(&interval_pieces), vec![(0, 6, 5_002)]);
}

#[test]
fn should_trim_the_first_and_last_pieces_for_a_span_starting_and_ending_mid_interval() {
    let interval_pieces =
        plan_interval_pieces(&three_scattered_intervals(), 0, 30, 15).expect("the span is covered");
    assert_eq!(
        piece_triples(&interval_pieces),
        vec![(0, 5, 1_015), (5, 20, 5_000), (25, 5, 9_000)]
    );
}

#[test]
fn should_offset_every_piece_by_the_destination_start() {
    let interval_pieces = plan_interval_pieces(&three_scattered_intervals(), 100, 40, 0)
        .expect("the span is covered");
    assert_eq!(
        piece_triples(&interval_pieces),
        vec![(100, 20, 1_000), (120, 20, 5_000)]
    );
}

#[test]
fn should_plan_a_one_byte_span_at_the_last_payload_byte() {
    let interval_pieces =
        plan_interval_pieces(&three_scattered_intervals(), 0, 1, 59).expect("the span is covered");
    assert_eq!(piece_triples(&interval_pieces), vec![(0, 1, 9_019)]);
}

#[test]
fn should_refuse_a_span_that_starts_in_a_gap_between_intervals() {
    let gapped_intervals = vec![
        BoundedReadInterval {
            virtual_payload_offset: 0,
            source_file_offset: 0,
            source_byte_count: 10,
        },
        BoundedReadInterval {
            virtual_payload_offset: 20,
            source_file_offset: 100,
            source_byte_count: 10,
        },
    ];
    assert!(plan_interval_pieces(&gapped_intervals, 0, 5, 12).is_none());
}

#[test]
fn should_refuse_a_span_that_runs_past_the_last_interval() {
    assert!(plan_interval_pieces(&three_scattered_intervals(), 0, 10, 55).is_none());
}

#[test]
fn should_end_a_span_exactly_on_an_interval_boundary() {
    let interval_pieces =
        plan_interval_pieces(&three_scattered_intervals(), 0, 20, 20).expect("the span is covered");
    assert_eq!(piece_triples(&interval_pieces), vec![(0, 20, 5_000)]);
}

#[test]
fn should_claim_disjoint_destinations_skipping_resident_gaps() {
    let mut destination = vec![0xAA_u8; 32];
    let file_pieces = vec![
        IntervalPiece {
            destination_offset: 0,
            byte_count: 6,
            source_file_offset: 100,
        },
        IntervalPiece {
            destination_offset: 14,
            byte_count: 8,
            source_file_offset: 200,
        },
        IntervalPiece {
            destination_offset: 28,
            byte_count: 4,
            source_file_offset: 300,
        },
    ];
    let claimed = claim_disjoint_piece_destinations(&mut destination, &file_pieces);
    assert_eq!(claimed.len(), 3);
    assert_eq!(claimed[0].source_file_offset, 100);
    assert_eq!(claimed[0].destination.len(), 6);
    assert_eq!(claimed[1].source_file_offset, 200);
    assert_eq!(claimed[1].destination.len(), 8);
    assert_eq!(claimed[2].source_file_offset, 300);
    assert_eq!(claimed[2].destination.len(), 4);
}

#[test]
fn should_accept_empty_resident_overlay_and_drop_zero_byte_slices() {
    let overlay = ResidentPayloadOverlay {
        slices: vec![ResidentPayloadSlice {
            virtual_payload_offset: 0,
            owner_index: 99,
            owner_byte_offset: 0,
            byte_count: 0,
        }],
        owners: Vec::new(),
    };
    let validated = validate_resident_overlay(overlay, 64).expect("empty overlay should validate");
    assert!(validated.slices.is_empty());
}

#[test]
fn should_reject_resident_overlay_slice_with_missing_owner() {
    let overlay = ResidentPayloadOverlay {
        slices: vec![ResidentPayloadSlice {
            virtual_payload_offset: 0,
            owner_index: 0,
            owner_byte_offset: 0,
            byte_count: 16,
        }],
        owners: Vec::new(),
    };
    assert!(validate_resident_overlay(overlay, 64).is_err());
}

#[test]
fn should_sort_valid_disjoint_resident_overlay_slices_by_virtual_offset() {
    let mut slices = vec![
        ResidentPayloadSlice {
            virtual_payload_offset: 32,
            owner_index: 0,
            owner_byte_offset: 16,
            byte_count: 16,
        },
        ResidentPayloadSlice {
            virtual_payload_offset: 0,
            owner_index: 0,
            owner_byte_offset: 0,
            byte_count: 16,
        },
    ];
    validate_resident_overlay_slices(&mut slices, &[32], 64).expect("disjoint overlay validates");
    assert_eq!(slices.len(), 2);
    assert_eq!(slices[0].virtual_payload_offset, 0);
    assert_eq!(slices[1].virtual_payload_offset, 32);
}

#[test]
fn should_reject_overlapping_and_out_of_bounds_resident_overlay_slices() {
    let mut overlapping_slices = vec![
        ResidentPayloadSlice {
            virtual_payload_offset: 0,
            owner_index: 0,
            owner_byte_offset: 0,
            byte_count: 20,
        },
        ResidentPayloadSlice {
            virtual_payload_offset: 16,
            owner_index: 0,
            owner_byte_offset: 0,
            byte_count: 16,
        },
    ];
    assert!(validate_resident_overlay_slices(&mut overlapping_slices, &[32], 64).is_err());

    let mut out_of_virtual_bounds_slices = vec![ResidentPayloadSlice {
        virtual_payload_offset: 56,
        owner_index: 0,
        owner_byte_offset: 0,
        byte_count: 16,
    }];
    assert!(
        validate_resident_overlay_slices(&mut out_of_virtual_bounds_slices, &[32], 64).is_err()
    );

    let mut out_of_owner_bounds_slices = vec![ResidentPayloadSlice {
        virtual_payload_offset: 0,
        owner_index: 0,
        owner_byte_offset: 20,
        byte_count: 16,
    }];
    assert!(validate_resident_overlay_slices(&mut out_of_owner_bounds_slices, &[32], 64).is_err());
}
