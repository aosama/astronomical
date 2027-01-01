use memory_policy::placement::EnginePlacement;

use super::{MoeMemoryBudget, MoeMemoryBudgetError};

const ONE_GIB_BYTES: u64 = 1 << 30;

fn ornith_35b_8bit_budget() -> MoeMemoryBudget {
    // 38.79 GB decimal (~36.13 GiB): ~3.59 GB core + 35.20 GB across 40 expert layers (880 MB/layer).
    let total_expert_bytes = 35_200_000_000_u64;
    let core_bytes = 38_790_000_000_u64 - total_expert_bytes;
    let single_layer_expert_bytes = total_expert_bytes / 40;
    MoeMemoryBudget::from_model_geometry(
        core_bytes,
        total_expert_bytes,
        single_layer_expert_bytes,
        4_096,
        2_048,
        8,
        512,
    )
}

fn ornith_122b_budget() -> MoeMemoryBudget {
    // 41.35 GB decimal (~38.51 GiB): ~4.23 GB core + 37.12 GB across 64 expert layers (580 MB/layer).
    let total_expert_bytes = 37_120_000_000_u64;
    let core_bytes = 41_350_000_000_u64 - total_expert_bytes;
    let single_layer_expert_bytes = total_expert_bytes / 64;
    MoeMemoryBudget::from_model_geometry(
        core_bytes,
        total_expert_bytes,
        single_layer_expert_bytes,
        4_096,
        3_072,
        8,
        1_024,
    )
}

#[test]
fn should_fit_complete_residency_when_active_limit_covers_ornith_checkpoints() {
    for budget in [ornith_35b_8bit_budget(), ornith_122b_budget()] {
        let plan = budget
            .resolve_for_limit(64 * ONE_GIB_BYTES)
            .expect("64 GiB ceiling should admit complete residency");
        assert_eq!(
            plan.engine_placement,
            EnginePlacement::CompleteResidencyFits
        );
        assert!(plan.holds_every_layer);
        assert_eq!(
            plan.kept_expert_budget_bytes,
            budget.complete_expert_payload_bytes
        );
    }
}

#[test]
fn should_stream_from_storage_for_ornith_35b_8bit_and_122b_at_24_and_32_gib_ceilings() {
    for ceiling_gib in [24_u64, 32_u64] {
        let ceiling_bytes = ceiling_gib * ONE_GIB_BYTES;
        for budget in [ornith_35b_8bit_budget(), ornith_122b_budget()] {
            let plan = budget
                .resolve_for_limit(ceiling_bytes)
                .expect("24/32 GiB ceilings should stream cleanly above floor");
            assert!(!plan.holds_every_layer);
            assert!(plan.kept_expert_budget_bytes > 0);
            assert!(plan.kept_expert_budget_bytes < budget.complete_expert_payload_bytes);
            let expected_shortfall = budget
                .complete_residency_required_bytes()
                .saturating_sub(ceiling_bytes);
            assert_eq!(
                plan.engine_placement,
                EnginePlacement::CompleteResidencyDoesNotFit {
                    shortfall_bytes: expected_shortfall,
                }
            );
        }
    }
}

#[test]
fn should_handle_exact_complete_residency_and_exact_streaming_floor_boundaries() {
    let budget = ornith_35b_8bit_budget();
    let complete_threshold = budget.complete_residency_required_bytes();
    let at_complete = budget
        .resolve_for_limit(complete_threshold)
        .expect("exact complete threshold should fit whole");
    assert!(at_complete.holds_every_layer);
    assert_eq!(
        at_complete.engine_placement,
        EnginePlacement::CompleteResidencyFits
    );

    let one_byte_below_complete = budget
        .resolve_for_limit(complete_threshold - 1)
        .expect("1 byte below complete threshold should switch to streaming");
    assert!(!one_byte_below_complete.holds_every_layer);
    assert_eq!(
        one_byte_below_complete.engine_placement,
        EnginePlacement::CompleteResidencyDoesNotFit { shortfall_bytes: 1 }
    );

    let floor_bytes = budget.streaming_floor_bytes();
    let at_floor = budget
        .resolve_for_limit(floor_bytes)
        .expect("exact streaming floor should admit zero-kept paged streaming");
    assert!(!at_floor.holds_every_layer);
    assert_eq!(at_floor.kept_expert_budget_bytes, 0);
}

#[test]
fn should_reject_ceiling_below_streaming_floor_and_allow_zero_unbounded_test_limit() {
    let budget = ornith_122b_budget();
    let floor_bytes = budget.streaming_floor_bytes();
    let refusal = budget
        .resolve_for_limit(floor_bytes - 1)
        .expect_err("ceiling below streaming floor must refuse");
    assert_eq!(
        refusal,
        MoeMemoryBudgetError::BelowStreamingFloor {
            requested_limit_bytes: floor_bytes - 1,
            minimum_required_bytes: floor_bytes,
            core_weight_bytes: budget.core_weight_bytes,
            largest_layer_expert_bytes: budget.largest_complete_layer_expert_bytes,
            activation_working_reserve_bytes: budget.activation_working_reserve_bytes,
        }
    );
    assert_eq!(refusal.minimum_required_bytes(), floor_bytes);

    let unbounded = budget
        .resolve_for_limit(0)
        .expect("0 active limit represents unbounded unit-test mode");
    assert!(unbounded.holds_every_layer);
    assert_eq!(
        unbounded.engine_placement,
        EnginePlacement::CompleteResidencyFits
    );
}
