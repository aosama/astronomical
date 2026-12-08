use super::{
    MINIMUM_WORKING_SET_HEADROOM_MULTIPLIER, SparseKvOffloadBudgetError,
    SparseKvOffloadBudgetInputs, SparseKvOffloadGeometry, SparseKvRetentionMode,
    plan_sparse_kv_offload_budget,
};

const ONE_GIB: u64 = 1_073_741_824;
const QWEN4_BLOCK_BYTES: u64 = 8_192; // 4 tokens * 2 KV heads * 256 head_dim * 2 bytes * (K + V)

fn qwen4_256k_geometry() -> SparseKvOffloadGeometry {
    // 10 sparse full-attention layers × 65,536 blocks (262,144 tokens / 4) = 655,360 blocks (5.00 GB).
    SparseKvOffloadGeometry {
        sparse_layer_count: 10,
        block_payload_bytes: QWEN4_BLOCK_BYTES,
        projected_total_blocks: 655_360,
        worst_case_in_flight_working_set_blocks: 512,
        pinned_tail_and_sink_bytes: 10 * QWEN4_BLOCK_BYTES,
    }
}

#[test]
fn should_reject_invalid_sparse_kv_geometry_and_insufficient_floor() {
    let mut zero_layers = qwen4_256k_geometry();
    zero_layers.sparse_layer_count = 0;
    let err = plan_sparse_kv_offload_budget(SparseKvOffloadBudgetInputs {
        limit_bytes: 24 * ONE_GIB,
        non_sparse_committed_bytes: 10 * ONE_GIB,
        streamable_weight_bytes: 12 * ONE_GIB,
        expert_cache_floor_bytes: 8 * ONE_GIB,
        geometry: zero_layers,
    })
    .expect_err("zero sparse layers must fail");
    assert_eq!(err, SparseKvOffloadBudgetError::ZeroSparseLayerCount);

    let mut zero_block_bytes = qwen4_256k_geometry();
    zero_block_bytes.block_payload_bytes = 0;
    assert_eq!(
        plan_sparse_kv_offload_budget(SparseKvOffloadBudgetInputs {
            limit_bytes: 24 * ONE_GIB,
            non_sparse_committed_bytes: 10 * ONE_GIB,
            streamable_weight_bytes: 12 * ONE_GIB,
            expert_cache_floor_bytes: 8 * ONE_GIB,
            geometry: zero_block_bytes,
        }),
        Err(SparseKvOffloadBudgetError::ZeroBlockPayloadBytes)
    );

    let mut zero_working_set = qwen4_256k_geometry();
    zero_working_set.worst_case_in_flight_working_set_blocks = 0;
    assert_eq!(
        plan_sparse_kv_offload_budget(SparseKvOffloadBudgetInputs {
            limit_bytes: 24 * ONE_GIB,
            non_sparse_committed_bytes: 10 * ONE_GIB,
            streamable_weight_bytes: 12 * ONE_GIB,
            expert_cache_floor_bytes: 8 * ONE_GIB,
            geometry: zero_working_set,
        }),
        Err(SparseKvOffloadBudgetError::ZeroWorkingSetBlocks)
    );

    let geometry = qwen4_256k_geometry();
    let tight_err = plan_sparse_kv_offload_budget(SparseKvOffloadBudgetInputs {
        limit_bytes: 20 * ONE_GIB,
        non_sparse_committed_bytes: 12 * ONE_GIB,
        streamable_weight_bytes: 10 * ONE_GIB,
        expert_cache_floor_bytes: 8 * ONE_GIB,
        geometry,
    })
    .expect_err("zero remaining sparse budget must fail working-set floor check");
    assert_eq!(
        tight_err,
        SparseKvOffloadBudgetError::BudgetBelowWorkingSetFloor {
            available_bytes: 0,
            required_floor_bytes: geometry.minimum_offloaded_bytes(),
        }
    );
}

#[test]
fn should_select_full_retention_at_exact_boundary_and_offload_below_it() {
    let geometry = qwen4_256k_geometry();
    let full_bytes = geometry.full_history_bytes();
    let expert_floor_bytes = 8 * ONE_GIB;
    let non_sparse_bytes = 10 * ONE_GIB;
    let exact_boundary_limit = non_sparse_bytes + expert_floor_bytes + full_bytes;

    let at_boundary = plan_sparse_kv_offload_budget(SparseKvOffloadBudgetInputs {
        limit_bytes: exact_boundary_limit,
        non_sparse_committed_bytes: non_sparse_bytes,
        streamable_weight_bytes: 12 * ONE_GIB,
        expert_cache_floor_bytes: expert_floor_bytes,
        geometry,
    })
    .expect("exact boundary should succeed");
    assert_eq!(
        at_boundary,
        SparseKvRetentionMode::FullRetention {
            full_history_bytes: full_bytes,
        }
    );

    let one_block_tighter = plan_sparse_kv_offload_budget(SparseKvOffloadBudgetInputs {
        limit_bytes: exact_boundary_limit - QWEN4_BLOCK_BYTES,
        non_sparse_committed_bytes: non_sparse_bytes,
        streamable_weight_bytes: 12 * ONE_GIB,
        expert_cache_floor_bytes: expert_floor_bytes,
        geometry,
    })
    .expect("one block below full retention should switch to bounded global pool");
    match one_block_tighter {
        SparseKvRetentionMode::OffloadedGlobalPool {
            pool_slot_count,
            projected_saved_bytes,
            preserved_expert_cache_bytes,
            ..
        } => {
            assert_eq!(pool_slot_count, 655_359);
            assert_eq!(projected_saved_bytes, QWEN4_BLOCK_BYTES);
            assert_eq!(preserved_expert_cache_bytes, expert_floor_bytes);
        }
        SparseKvRetentionMode::FullRetention { .. } => {
            panic!("expected offloaded global pool one block below boundary")
        }
    }
}

#[test]
fn should_size_bounded_global_pool_and_preserve_astro_expert_cache_on_constrained_mac() {
    let geometry = qwen4_256k_geometry();
    // 24 GB Mac limit: 10 GB fixed + 13 GB expert cache floor leaves 1 GB for sparse KV
    // instead of letting 5.00 GB of cold KV evict 4.00 GB of experts.
    let planned = plan_sparse_kv_offload_budget(SparseKvOffloadBudgetInputs {
        limit_bytes: 24 * ONE_GIB,
        non_sparse_committed_bytes: 10 * ONE_GIB,
        streamable_weight_bytes: 18 * ONE_GIB,
        expert_cache_floor_bytes: 13 * ONE_GIB,
        geometry,
    })
    .expect("24 GB constrained plan should succeed");

    match planned {
        SparseKvRetentionMode::OffloadedGlobalPool {
            pool_slot_count,
            pool_bytes,
            pinned_tail_and_sink_bytes,
            total_sparse_decoder_state_bytes,
            projected_saved_bytes,
            preserved_expert_cache_bytes,
        } => {
            let minimum_slots = 512 * MINIMUM_WORKING_SET_HEADROOM_MULTIPLIER;
            assert!(pool_slot_count >= minimum_slots);
            // 1 GiB minus 10 pinned tail blocks = 131,062 slots of 8 KiB each.
            assert_eq!(pool_slot_count, 131_062);
            assert_eq!(pool_bytes, 131_062 * QWEN4_BLOCK_BYTES);
            assert_eq!(pinned_tail_and_sink_bytes, 10 * QWEN4_BLOCK_BYTES);
            assert_eq!(total_sparse_decoder_state_bytes, ONE_GIB);
            assert_eq!(projected_saved_bytes, 4 * ONE_GIB + 10 * QWEN4_BLOCK_BYTES);
            assert_eq!(preserved_expert_cache_bytes, 13 * ONE_GIB);
        }
        SparseKvRetentionMode::FullRetention { .. } => {
            panic!("expected offloaded global pool on 24 GB limit at 256K context")
        }
    }
}
