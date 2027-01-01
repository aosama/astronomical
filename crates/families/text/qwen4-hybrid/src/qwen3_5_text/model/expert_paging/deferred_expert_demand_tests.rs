//! Unit contracts for the deferred expert-demand collector: routes queue in
//! layer order without evaluation, join completion roots by reference, and a
//! discard or take leaves the collector empty for the next forward.

use super::{DeferredExpertDemandCollector, count_distinct_routed_experts};
use mlx_bridge::MlxArray;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

const EXPERT_CAPACITY: usize = 256;

fn initialize_test_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(512 * 1024 * 1024, 512 * 1024 * 1024)
            .expect("the test memory limits should be valid"),
    )
    .expect("the direct MLX runtime should initialize")
}

fn route_of(expert_ids: &[u32]) -> MlxArray {
    MlxArray::from_u32(expert_ids, &[1, 1, expert_ids.len() as i32])
        .expect("a route array should upload")
}

#[test]
#[file_serial]
fn should_retain_ordered_plain_and_resident_routes_with_weights_and_clear_on_take_or_discard() {
    let _runtime = initialize_test_runtime();
    let mut collector = DeferredExpertDemandCollector::default();
    assert!(collector.take_pending_layer_routes().is_empty());

    {
        let transient_route = route_of(&[42, 43]);
        collector.retain_layer_route(3, EXPERT_CAPACITY, &transient_route, 1);
    }
    collector.retain_layer_route(3, EXPERT_CAPACITY, &route_of(&[7, 9]), 4);
    collector.retain_resident_layer_route(6, EXPERT_CAPACITY, &route_of(&[1, 255]), 855_638_016, 7);
    assert_eq!(collector.pending_layer_count(), 3);
    assert_eq!(collector.pending_route_array_refs().count(), 3);

    let pending_routes = collector.take_pending_layer_routes();
    assert_eq!(collector.pending_layer_count(), 0);
    let recorded_metadata: Vec<(usize, usize, Option<u64>, u64)> = pending_routes
        .iter()
        .map(|pending_route| {
            (
                pending_route.layer_index,
                pending_route.expert_capacity,
                pending_route.resident_layer_payload_byte_count,
                pending_route.prefill_demand_assignment_weight,
            )
        })
        .collect();
    assert_eq!(
        recorded_metadata,
        vec![
            (3, EXPERT_CAPACITY, None, 1),
            (3, EXPERT_CAPACITY, None, 4),
            (6, EXPERT_CAPACITY, Some(855_638_016), 7),
        ]
    );
    assert_eq!(
        pending_routes[0]
            .selected_indices
            .to_vec_u32()
            .expect("the retained route should outlive the caller's dropped array"),
        vec![42, 43]
    );
    assert_eq!(
        pending_routes[2]
            .selected_indices
            .to_vec_u32()
            .expect("the resident route should read back"),
        vec![1, 255]
    );

    collector.retain_layer_route(0, EXPERT_CAPACITY, &route_of(&[0]), 1);
    collector.discard_pending_layer_routes();
    assert_eq!(collector.pending_layer_count(), 0);
    assert_eq!(collector.pending_route_array_refs().count(), 0);
}

#[test]
fn should_count_distinct_routed_experts_for_in_range_empty_and_overflow_ids() {
    assert_eq!(
        count_distinct_routed_experts(&[3, 7, 3, 255, 7, 0], EXPERT_CAPACITY),
        4
    );
    assert_eq!(count_distinct_routed_experts(&[], EXPERT_CAPACITY), 0);
    assert_eq!(count_distinct_routed_experts(&[], 0), 0);
    assert_eq!(
        count_distinct_routed_experts(&[2, 256, 300, 256, 2], EXPERT_CAPACITY),
        3
    );
}
