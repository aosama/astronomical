use crate::vision::vision_test_support::picture_of_regions;

use super::{
    BYTES_PER_GIGABYTE, ExpertHolding, MemoryRefusal, PictureMemoryCost, RequestMemoryCost,
    ResidentMemoryBudget, TOWER_WORKING_BYTES_FIXED, TOWER_WORKING_BYTES_PER_SUB_PATCH,
};
use crate::pack::PackDescription;
use crate::plan::ForwardPlan;

fn published_cost() -> RequestMemoryCost {
    let config: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/pack_config.json"))
            .expect("the pack config fixture is JSON");
    let description = PackDescription::from_config(&config).expect("served");
    RequestMemoryCost::of(&description, &ForwardPlan::for_pack(&description))
}

fn published_budget() -> ResidentMemoryBudget {
    ResidentMemoryBudget {
        expert_bytes: 14 * BYTES_PER_GIGABYTE,
        expert_holding: ExpertHolding::AllInMemory,
        other_weight_bytes: 2 * BYTES_PER_GIGABYTE,
        request_cost: published_cost(),
        picture_cost: None,
        prompt_chunk_tokens: 1_024,
    }
}

#[test]
fn should_cost_a_request_in_the_packs_own_terms() {
    let cost = published_cost();
    // Eight whole-context slots, keys and values, 8 heads of 128, bfloat16.
    assert_eq!(cost.stored_bytes_per_context_token, 8 * 2 * 1_024 * 2);
    // Forty sliding slots, each one 1,024-token window of the same rows.
    assert_eq!(cost.stored_bytes(0), 40 * 2 * 1_024 * 2 * 1_024);
}

#[test]
fn should_match_the_measured_stored_memory_of_a_request() {
    // Measured on the published pack: 1,186 MB stored at a context of
    // 32,768 tokens.
    let stored_megabytes = published_cost().stored_bytes(32_768) / 1_048_576;
    assert_eq!(stored_megabytes, 1_184);
}

#[test]
fn should_serve_at_the_floor_and_refuse_a_limit_one_byte_under_it() {
    let budget = published_budget();
    let floor_bytes = budget.floor_bytes();
    assert_eq!(budget.admit_limit(floor_bytes), Ok(()));
    assert_eq!(
        budget.admit_limit(floor_bytes - 1),
        Err(MemoryRefusal::LimitBelowInMemoryFloor {
            floor_bytes,
            limit_bytes: floor_bytes - 1
        })
    );
    let refusal = budget
        .admit_limit(8 * BYTES_PER_GIGABYTE)
        .expect_err("refused");
    assert!(
        refusal
            .to_string()
            .contains("at least 18.2 GB; the limit asked for is 8.0 GB"),
        "{refusal}"
    );
}

#[test]
fn should_admit_any_prompt_up_to_one_chunk_at_the_floor_and_charge_longer_ones_by_the_token() {
    let budget = published_budget();
    let floor_bytes = budget.floor_bytes();
    assert!(budget.admit_request(1, 0, &[], floor_bytes).is_ok());
    assert!(budget.admit_request(1_000, 24, &[], floor_bytes).is_ok());
    // One more token than the floor holds is refused at the floor.
    let refusal = budget
        .admit_request(1_024, 1, &[], floor_bytes)
        .expect_err("refused");
    assert!(matches!(refusal, MemoryRefusal::ContextBeyondLimit { .. }));
    assert!(
        refusal
            .to_string()
            .starts_with("this conversation needs about")
    );
    // A 32,768-token context costs its stored keys and values, about
    // a gigabyte, not more working memory.
    let long_context_bytes = floor_bytes + 31_744 * 32_768;
    assert!(
        budget
            .admit_request(32_000, 768, &[], long_context_bytes)
            .is_ok()
    );
}

#[test]
fn should_not_overflow_for_a_pack_or_a_prompt_of_any_size() {
    let mut enormous = published_budget();
    enormous.expert_bytes = u64::MAX;
    assert_eq!(enormous.floor_bytes(), u64::MAX);
    assert!(enormous.admit_limit(0).is_err());
    assert!(
        published_budget()
            .admit_request(u64::MAX, u64::MAX, &[], u64::MAX)
            .is_ok()
    );
}

fn published_description() -> PackDescription {
    let config: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/pack_config.json"))
            .expect("the pack config fixture is JSON");
    PackDescription::from_config(&config).expect("served")
}

/// The published tower's weights, about 0.59 GB.
const TOWER_WEIGHT_BYTES: u64 = 636_772_352;

fn budget_with_pictures() -> ResidentMemoryBudget {
    ResidentMemoryBudget {
        picture_cost: PictureMemoryCost::of(&published_description(), TOWER_WEIGHT_BYTES),
        ..published_budget()
    }
}

#[test]
fn should_charge_a_picture_its_rows_beside_the_prompt() {
    let budget = budget_with_pictures();
    let pictures = [picture_of_regions(10)];
    // A short request: the prompt phase is larger than the tower phase, so
    // the pictures add only their rows, 10 rows of 2,304 bfloat16 values.
    let tower_phase_bytes = budget.weight_bytes()
        + TOWER_WEIGHT_BYTES
        + TOWER_WORKING_BYTES_FIXED
        + TOWER_WORKING_BYTES_PER_SUB_PATCH * 40;
    let prompt_phase_bytes = budget.floor_bytes();
    let needed_bytes = prompt_phase_bytes.max(tower_phase_bytes) + 10 * 2_304 * 2;
    assert!(budget.admit_request(1, 0, &pictures, needed_bytes).is_ok());
    assert_eq!(
        budget.admit_request(1, 0, &pictures, needed_bytes - 1),
        Err(MemoryRefusal::ContextBeyondLimit {
            needed_bytes,
            limit_bytes: needed_bytes - 1
        })
    );
}

#[test]
fn should_charge_the_tower_for_its_largest_picture_only() {
    let budget = budget_with_pictures();
    let large_picture = picture_of_regions(10_000);
    let both_pictures = [picture_of_regions(10), picture_of_regions(10_000)];
    let limit_bytes = 64 * BYTES_PER_GIGABYTE;
    // The tower reads one picture at a time, so two pictures need the
    // working memory of the larger one and the rows of both.
    let refusal_for_large = budget.admit_request(1, 0, &[large_picture], 0);
    let refusal_for_both = budget.admit_request(1, 0, &both_pictures, 0);
    let (
        Err(MemoryRefusal::ContextBeyondLimit {
            needed_bytes: large_bytes,
            ..
        }),
        Err(MemoryRefusal::ContextBeyondLimit {
            needed_bytes: both_bytes,
            ..
        }),
    ) = (refusal_for_large, refusal_for_both)
    else {
        panic!("a zero limit holds no picture");
    };
    assert_eq!(both_bytes - large_bytes, 10 * 2_304 * 2);
    assert!(
        budget
            .admit_request(1, 0, &both_pictures, limit_bytes)
            .is_ok()
    );
}

#[test]
fn should_charge_a_large_pictures_tower_phase_when_it_outgrows_the_prompt() {
    let budget = budget_with_pictures();
    // 10,000 regions are 40,000 sub-patches: about 2.4 GB of the tower's
    // working memory on top of its fixed part, more than a short prompt.
    let picture = [picture_of_regions(10_000)];
    let needed_bytes = budget.weight_bytes()
        + TOWER_WEIGHT_BYTES
        + TOWER_WORKING_BYTES_FIXED
        + TOWER_WORKING_BYTES_PER_SUB_PATCH * 40_000
        + 10_000 * 2_304 * 2;
    assert!(needed_bytes > budget.floor_bytes() + 10_000 * 2_304 * 2);
    assert!(budget.admit_request(1, 0, &picture, needed_bytes).is_ok());
    assert_eq!(
        budget.admit_request(1, 0, &picture, needed_bytes - 1),
        Err(MemoryRefusal::ContextBeyondLimit {
            needed_bytes,
            limit_bytes: needed_bytes - 1
        })
    );
}

#[test]
fn should_charge_zero_gpu_tower_bytes_when_picture_fits_on_ane() {
    let budget = ResidentMemoryBudget {
        picture_cost: PictureMemoryCost::of_with_ane_limit(
            &published_description(),
            TOWER_WEIGHT_BYTES,
            4_096,
        ),
        ..published_budget()
    };
    // 1,024 regions == 4,096 sub-patches: fits inside the ANE max bucket.
    let fits_ane = [picture_of_regions(1_024)];
    let needed_for_ane = budget.floor_bytes() + 1_024 * 2_304 * 2;
    assert_eq!(
        budget.admit_request(1, 0, &fits_ane, needed_for_ane),
        Ok(needed_for_ane)
    );
    // 1,025 regions == 4,100 sub-patches: falls back to the GPU tower.
    let exceeds_ane = [picture_of_regions(1_025)];
    let gpu_needed = budget.weight_bytes()
        + TOWER_WEIGHT_BYTES
        + TOWER_WORKING_BYTES_FIXED
        + TOWER_WORKING_BYTES_PER_SUB_PATCH * 4_100
        + 1_025 * 2_304 * 2;
    assert!(gpu_needed > budget.floor_bytes() + 1_025 * 2_304 * 2);
    assert_eq!(
        budget.admit_request(1, 0, &exceeds_ane, gpu_needed),
        Ok(gpu_needed)
    );
}

#[test]
fn should_charge_nothing_for_pictures_on_a_text_only_pack() {
    let budget = published_budget();
    let floor_bytes = budget.floor_bytes();
    assert!(
        budget
            .admit_request(1, 0, &[picture_of_regions(10_000)], floor_bytes)
            .is_ok()
    );
}

/// The published pack's layer with the most expert bytes, about 1 GB.
const LARGEST_LAYER_EXPERT_BYTES: u64 = 1_051_000_000;

fn streaming_budget() -> ResidentMemoryBudget {
    published_budget().streaming_experts(LARGEST_LAYER_EXPERT_BYTES)
}

#[test]
fn should_need_no_expert_in_memory_when_experts_stream_from_the_ssd() {
    let in_memory = published_budget();
    let streaming = streaming_budget();
    // The experts leave the floor, and one chunk's page of them joins it.
    assert_eq!(
        streaming.floor_bytes(),
        in_memory.floor_bytes() - in_memory.expert_bytes + LARGEST_LAYER_EXPERT_BYTES
    );
    assert_eq!(streaming.weight_bytes(), in_memory.other_weight_bytes);
    assert!(streaming.admit_limit(streaming.floor_bytes()).is_ok());
}

#[test]
fn should_give_the_held_experts_what_the_limit_leaves_and_never_more_than_all_of_them() {
    let streaming = streaming_budget();
    let floor_bytes = streaming.floor_bytes();
    // At the floor nothing is left for held experts.
    assert_eq!(
        streaming.held_expert_bytes_beside(floor_bytes, floor_bytes),
        Some(0)
    );
    assert_eq!(
        streaming.held_expert_bytes_beside(floor_bytes, floor_bytes + 3 * BYTES_PER_GIGABYTE),
        Some(3 * BYTES_PER_GIGABYTE)
    );
    // A limit far above the pack holds every expert and no more.
    assert_eq!(
        streaming.held_expert_bytes_beside(floor_bytes, 64 * BYTES_PER_GIGABYTE),
        Some(streaming.expert_bytes)
    );
    // A request that needs more than the limit leaves nothing, not a wrap.
    assert_eq!(
        streaming.held_expert_bytes_beside(floor_bytes + 1, floor_bytes),
        Some(0)
    );
    // With every expert in memory there is nothing to size.
    assert_eq!(
        published_budget().held_expert_bytes_beside(floor_bytes, 64 * BYTES_PER_GIGABYTE),
        None
    );
}

#[test]
fn should_say_which_floor_a_limit_is_under() {
    let in_memory_refusal = published_budget()
        .admit_limit(8 * BYTES_PER_GIGABYTE)
        .expect_err("refused");
    assert!(matches!(
        in_memory_refusal,
        MemoryRefusal::LimitBelowInMemoryFloor { .. }
    ));
    assert!(
        in_memory_refusal
            .to_string()
            .contains("reads its experts from the SSD"),
        "{in_memory_refusal}"
    );
    let streaming_refusal = streaming_budget()
        .admit_limit(2 * BYTES_PER_GIGABYTE)
        .expect_err("refused");
    assert!(matches!(
        streaming_refusal,
        MemoryRefusal::LimitBelowFloor { .. }
    ));
    assert!(
        streaming_refusal
            .to_string()
            .contains("even reading its experts from the SSD"),
        "{streaming_refusal}"
    );
}
