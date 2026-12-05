use super::{LayerWarmBudgetInput, allocate_per_layer_warm_slots};

#[test]
fn should_give_more_slots_to_skewed_layers_within_the_same_byte_budget() {
    // Layer 0 concentrates demand in 6 experts; layer 1 is flat across 16.
    let mut skewed_demand = vec![0_u64; 16];
    for count in skewed_demand.iter_mut().take(6) {
        *count = 1_000;
    }
    let flat_demand = vec![100_u64; 16];
    let layers = [
        LayerWarmBudgetInput {
            expert_capacity: 16,
            per_expert_payload_bytes: 100,
            is_complete_layer: false,
            prefill_demand_counts: &skewed_demand,
            decode_demand_counts: &[],
        },
        LayerWarmBudgetInput {
            expert_capacity: 16,
            per_expert_payload_bytes: 100,
            is_complete_layer: false,
            prefill_demand_counts: &flat_demand,
            decode_demand_counts: &[],
        },
    ];

    // Budget affords 8 slots total (uniform = 4, ceiling = 5).
    let slots = allocate_per_layer_warm_slots(800, &layers, 2);
    assert_eq!(slots.iter().sum::<usize>(), 8);
    assert!(
        slots[0] > slots[1],
        "skewed layer should receive more slots than flat layer: {slots:?}"
    );
    assert_eq!(slots[0], 5);
    assert_eq!(slots[1], 3);
}

#[test]
fn should_fall_back_to_uniform_slots_when_no_demand_history_exists() {
    let layers = [
        LayerWarmBudgetInput {
            expert_capacity: 16,
            per_expert_payload_bytes: 100,
            is_complete_layer: false,
            prefill_demand_counts: &[],
            decode_demand_counts: &[],
        },
        LayerWarmBudgetInput {
            expert_capacity: 16,
            per_expert_payload_bytes: 100,
            is_complete_layer: false,
            prefill_demand_counts: &[],
            decode_demand_counts: &[],
        },
    ];

    let slots = allocate_per_layer_warm_slots(1_000, &layers, 2);
    assert_eq!(slots, vec![5, 5]);
}

#[test]
fn should_skip_complete_layers_and_respect_zero_or_tight_budgets() {
    let layers = [
        LayerWarmBudgetInput {
            expert_capacity: 16,
            per_expert_payload_bytes: 200,
            is_complete_layer: true,
            prefill_demand_counts: &[500; 16],
            decode_demand_counts: &[],
        },
        LayerWarmBudgetInput {
            expert_capacity: 16,
            per_expert_payload_bytes: 100,
            is_complete_layer: false,
            prefill_demand_counts: &[500; 16],
            decode_demand_counts: &[],
        },
    ];

    assert_eq!(allocate_per_layer_warm_slots(0, &layers, 2), vec![0, 0]);
    assert_eq!(allocate_per_layer_warm_slots(50, &layers, 2), vec![0, 0]);
    assert_eq!(allocate_per_layer_warm_slots(500, &layers, 2), vec![0, 5]);
}

#[test]
fn should_never_exceed_warm_budget_bytes_on_mixed_precision_layers() {
    let mut skewed_8bit = vec![0_u64; 32];
    for count in skewed_8bit.iter_mut().take(12) {
        *count = 1_000;
    }
    let flat_4bit = vec![100_u64; 32];
    let layers = [
        LayerWarmBudgetInput {
            expert_capacity: 32,
            per_expert_payload_bytes: 320,
            is_complete_layer: false,
            prefill_demand_counts: &skewed_8bit,
            decode_demand_counts: &[],
        },
        LayerWarmBudgetInput {
            expert_capacity: 32,
            per_expert_payload_bytes: 170,
            is_complete_layer: false,
            prefill_demand_counts: &flat_4bit,
            decode_demand_counts: &[],
        },
    ];

    let budget_bytes = 5_000;
    let slots = allocate_per_layer_warm_slots(budget_bytes, &layers, 4);
    let spent_bytes = (slots[0] as u64) * 320 + (slots[1] as u64) * 170;
    assert!(spent_bytes <= budget_bytes);
    assert!(
        slots[0] >= 12,
        "skewed 8-bit layer should receive its hot experts despite higher per-expert bytes: {slots:?}"
    );
}

#[test]
fn should_not_let_a_long_prompt_drown_out_lifetime_decode_demand() {
    // Decode concentrates heavily in layer 0 (6 hot experts); a 10x-larger
    // prefill burst concentrates in layer 1 (6 hot experts). Normalized
    // blending (75% decode / 25% prefill) must give layer 0 the extra slot
    // ahead of layer 1 instead of letting prefill drown out decode demand.
    let mut skewed_decode_layer_0 = vec![0_u64; 16];
    for count in skewed_decode_layer_0.iter_mut().take(6) {
        *count = 200;
    }
    let flat_decode_layer_1 = vec![50_u64; 16];
    let flat_prefill_layer_0 = vec![500_u64; 16];
    let mut skewed_prefill_layer_1 = vec![0_u64; 16];
    for count in skewed_prefill_layer_1.iter_mut().take(6) {
        *count = 2_000;
    }
    let layers = [
        LayerWarmBudgetInput {
            expert_capacity: 16,
            per_expert_payload_bytes: 100,
            is_complete_layer: false,
            prefill_demand_counts: &flat_prefill_layer_0,
            decode_demand_counts: &skewed_decode_layer_0,
        },
        LayerWarmBudgetInput {
            expert_capacity: 16,
            per_expert_payload_bytes: 100,
            is_complete_layer: false,
            prefill_demand_counts: &skewed_prefill_layer_1,
            decode_demand_counts: &flat_decode_layer_1,
        },
    ];

    let slots = allocate_per_layer_warm_slots(800, &layers, 2);
    assert!(
        slots[0] > slots[1],
        "decode-skewed layer 0 must stay ahead of prefill-skewed layer 1: {slots:?}"
    );
}

#[test]
fn should_allocate_slots_from_decode_demand_alone_when_prefill_history_is_empty() {
    let mut skewed_decode_layer_0 = vec![0_u64; 16];
    for count in skewed_decode_layer_0.iter_mut().take(6) {
        *count = 500;
    }
    let flat_decode_layer_1 = vec![100_u64; 16];
    let layers = [
        LayerWarmBudgetInput {
            expert_capacity: 16,
            per_expert_payload_bytes: 100,
            is_complete_layer: false,
            prefill_demand_counts: &[],
            decode_demand_counts: &skewed_decode_layer_0,
        },
        LayerWarmBudgetInput {
            expert_capacity: 16,
            per_expert_payload_bytes: 100,
            is_complete_layer: false,
            prefill_demand_counts: &[],
            decode_demand_counts: &flat_decode_layer_1,
        },
    ];

    let slots = allocate_per_layer_warm_slots(800, &layers, 2);
    assert_eq!(slots, vec![5, 3]);
}
