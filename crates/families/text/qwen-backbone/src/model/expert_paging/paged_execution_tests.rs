//! Direct-MLX contracts for the decode-token row shaping and fused paged-MoE
//! eligibility guards: one shared row or one row per assignment is a decode
//! token, wider chunks stay on the materializing path, and only persistent
//! tables within the decode/verify window enter fused paged MoE.

use crate::model::paged_execution::PageSlots;
use crate::model::paged_execution_guards::{
    decode_token_activation_rows, is_page_slot_source_eligible_for_fused_moe,
    is_paged_row_count_eligible_for_fused_moe,
};
use engine_core::expert_paging::QuantizedExpertPageManifest;
use mlx_bridge::MlxArray;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

const INPUT_WIDTH: usize = 64;
const EXPERTS_PER_TOKEN: usize = 8;

fn test_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(512 * 1024 * 1024, 512 * 1024 * 1024)
            .expect("the decode-token row test memory limits should be valid"),
    )
    .expect("the direct MLX runtime should initialize")
}

fn activations(runtime: &MlxRuntime, shape: &[i32]) -> MlxArray {
    let element_count = shape.iter().map(|&dimension| dimension as usize).product();
    runtime
        .array_from_f32(&vec![0.5; element_count], shape)
        .expect("the activation fixture should upload")
}

fn route(assignment_count: usize) -> MlxArray {
    let expert_indices: Vec<i32> = (0..assignment_count as i32).collect();
    MlxArray::from_i32(&expert_indices, &[1, 1, assignment_count as i32])
        .expect("the route fixture should upload")
}

#[test]
#[file_serial]
fn should_shape_single_token_decode_rows_reject_chunks_or_empty_routes_and_gate_slot_sources() {
    let runtime = test_runtime();
    let full_route = route(EXPERTS_PER_TOKEN);

    for (activation_shape, route_array, expected_row_count) in [
        (&[1, 1, 1, INPUT_WIDTH as i32][..], &full_route, Some(1)),
        (
            &[EXPERTS_PER_TOKEN as i32, 1, INPUT_WIDTH as i32][..],
            &full_route,
            Some(EXPERTS_PER_TOKEN as i32),
        ),
        (&[1, 1, 1, INPUT_WIDTH as i32][..], &route(3), Some(1)),
        (
            &[2 * EXPERTS_PER_TOKEN as i32, 1, INPUT_WIDTH as i32][..],
            &route(2 * EXPERTS_PER_TOKEN),
            None,
        ),
        (&[2, 1, 1, INPUT_WIDTH as i32][..], &full_route, None),
        (
            &[1, 1, 1, INPUT_WIDTH as i32][..],
            &MlxArray::from_i32(&[], &[1, 1, 0]).expect("empty route"),
            None,
        ),
    ] {
        let shaped_rows = decode_token_activation_rows(
            &runtime,
            &activations(&runtime, activation_shape),
            route_array,
            EXPERTS_PER_TOKEN,
        )
        .expect("activation row shaping should succeed");
        assert_eq!(
            shaped_rows.map(|rows| rows.shape()),
            expected_row_count.map(|row_count| vec![row_count, INPUT_WIDTH as i32])
        );
    }

    assert!(is_page_slot_source_eligible_for_fused_moe(
        &PageSlots::LookedUp(&full_route)
    ));
    let manifest = QuantizedExpertPageManifest {
        expert_ids: vec![0, 1, 2, 3],
        page_slot_by_global_expert_id: vec![2, 0, 3, 1],
        source_manifests: Vec::new(),
        payload_byte_count: 0,
    };
    for (is_persistent_table, expected_eligible) in [(true, true), (false, false)] {
        assert_eq!(
            is_page_slot_source_eligible_for_fused_moe(&PageSlots::RemappedOnDevice {
                selected_indices: &full_route,
                sorted_unique_expert_ids: &[0, 1, 2, 3],
                page_manifest: &manifest,
                is_persistent_table,
            }),
            expected_eligible
        );
    }
}

#[test]
fn should_accept_only_decode_and_verify_window_row_counts_for_fused_paged_moe() {
    for eligible_row_count in [1, 4, 16] {
        assert!(is_paged_row_count_eligible_for_fused_moe(
            eligible_row_count
        ));
    }
    for ineligible_row_count in [-1, 0, 17, 4096] {
        assert!(!is_paged_row_count_eligible_for_fused_moe(
            ineligible_row_count
        ));
    }
}
