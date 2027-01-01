//! Direct-MLX contracts for fused paged-MoE eligibility guards: only persistent
//! tables within the decode/verify window enter fused paged MoE.

use crate::qwen3_5_text::model::paged_execution::PageSlots;
use crate::qwen3_5_text::model::paged_execution_guards::{
    is_page_slot_source_eligible_for_fused_moe, is_paged_row_count_eligible_for_fused_moe,
};
use engine_core::expert_paging::QuantizedExpertPageManifest;
use mlx_bridge::MlxArray;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

const EXPERTS_PER_TOKEN: usize = 8;

fn test_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(512 * 1024 * 1024, 512 * 1024 * 1024)
            .expect("the paged execution test memory limits should be valid"),
    )
    .expect("the direct MLX runtime should initialize")
}

fn route(assignment_count: usize) -> MlxArray {
    let expert_indices: Vec<i32> = (0..assignment_count as i32).collect();
    MlxArray::from_i32(&expert_indices, &[1, 1, assignment_count as i32])
        .expect("the route fixture should upload")
}

#[test]
#[file_serial]
fn should_gate_slot_sources_for_fused_paged_moe() {
    let _runtime = test_runtime();
    let full_route = route(EXPERTS_PER_TOKEN);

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
