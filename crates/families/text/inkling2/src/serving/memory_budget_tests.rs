use super::{BYTES_PER_GIGABYTE, MemoryRefusal, RequestMemoryCost, ResidentMemoryBudget};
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
        other_weight_bytes: 2 * BYTES_PER_GIGABYTE,
        request_cost: published_cost(),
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
        Err(MemoryRefusal::LimitBelowFloor {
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
            .ends_with("at least 18.2 GB; the limit is 8.0 GB"),
        "{refusal}"
    );
}

#[test]
fn should_admit_any_prompt_up_to_one_chunk_at_the_floor_and_charge_longer_ones_by_the_token() {
    let budget = published_budget();
    let floor_bytes = budget.floor_bytes();
    assert_eq!(budget.admit_request(1, 0, floor_bytes), Ok(()));
    assert_eq!(budget.admit_request(1_000, 24, floor_bytes), Ok(()));
    // One more token than the floor holds is refused at the floor.
    let refusal = budget
        .admit_request(1_024, 1, floor_bytes)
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
    assert_eq!(
        budget.admit_request(32_000, 768, long_context_bytes),
        Ok(())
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
            .admit_request(u64::MAX, u64::MAX, u64::MAX)
            .is_ok()
    );
}
