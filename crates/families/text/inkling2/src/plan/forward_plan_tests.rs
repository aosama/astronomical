use serde_json::{Value, json};

use super::{ForwardPlan, LayerRun, PlanStep};
use crate::pack::{AttentionSpan, PackDescription};

/// The published pack's configuration with `core_start..core_end` run
/// `pass_count` times, and a residual block per layer so a core may start
/// at any layer.
fn plan_with_core(core_start: usize, core_end: usize, pass_count: usize) -> ForwardPlan {
    let mut config: Value = serde_json::from_str(include_str!("../fixtures/pack_config.json"))
        .expect("the pack config fixture is JSON");
    config["text_config"]["n_layers_per_attn_res_block"] = json!(1);
    config["text_config"]["loop_config"] = json!({
        "core_start": core_start, "core_end": core_end, "num_passes": pass_count,
    });
    ForwardPlan::for_pack(&PackDescription::from_config(&config).expect("served"))
}

fn layer_runs(plan: &ForwardPlan) -> Vec<LayerRun> {
    let mut layer_runs = Vec::new();
    for step in plan.steps() {
        if let PlanStep::RunLayer(layer_run) = step {
            layer_runs.push(*layer_run);
        }
    }
    layer_runs
}

fn count_of(plan: &ForwardPlan, wanted: PlanStep) -> usize {
    plan.steps().iter().filter(|step| **step == wanted).count()
}

#[test]
fn should_plan_the_published_pack_as_forty_eight_runs_with_a_slot_each() {
    let plan = plan_with_core(6, 18, 3);
    let runs = layer_runs(&plan);
    assert_eq!(runs.len(), 6 + 3 * 12 + 6);
    assert_eq!(plan.memory_slots().len(), runs.len());
    for (run_index, run) in runs.iter().enumerate() {
        assert_eq!(run.memory_slot, run_index);
    }
    // Layers 5, 11, 17 and 23 attend over the whole context; 11 and 17 run
    // three times.
    let whole_context_slots = plan
        .memory_slots()
        .iter()
        .filter(|span| **span == AttentionSpan::WholeContext)
        .count();
    assert_eq!(whole_context_slots, 8);
    assert_eq!(plan.memory_slots()[5], AttentionSpan::WholeContext);
    assert_eq!(plan.memory_slots()[6], AttentionSpan::SlidingWindow);
    assert_eq!(count_of(&plan, PlanStep::MarkCoreEntry), 1);
    assert_eq!(count_of(&plan, PlanStep::StartNextPass), 2);
}

#[test]
fn should_address_messages_only_on_passes_after_the_first() {
    let plan = plan_with_core(6, 18, 3);
    let runs = layer_runs(&plan);
    assert_eq!(runs[6].layer, 6);
    assert_eq!(runs[6].hears_messages_as_core_layer, None);
    assert_eq!(
        (runs[18].layer, runs[18].hears_messages_as_core_layer),
        (6, Some(0))
    );
    assert_eq!(
        (runs[41].layer, runs[41].hears_messages_as_core_layer),
        (17, Some(11))
    );
    assert_eq!(
        (runs[42].layer, runs[42].hears_messages_as_core_layer),
        (18, None)
    );
}

#[test]
fn should_order_the_steps_so_each_later_pass_follows_a_restart() {
    let plan = plan_with_core(1, 3, 2);
    let steps = plan.steps();
    assert!(matches!(
        steps[0],
        PlanStep::RunLayer(LayerRun { layer: 0, .. })
    ));
    assert_eq!(steps[1], PlanStep::MarkCoreEntry);
    assert!(matches!(
        steps[2],
        PlanStep::RunLayer(LayerRun { layer: 1, .. })
    ));
    assert!(matches!(
        steps[3],
        PlanStep::RunLayer(LayerRun { layer: 2, .. })
    ));
    assert_eq!(steps[4], PlanStep::StartNextPass);
    assert!(matches!(
        steps[5],
        PlanStep::RunLayer(LayerRun { layer: 1, .. })
    ));
    assert!(matches!(
        steps[7],
        PlanStep::RunLayer(LayerRun { layer: 3, .. })
    ));
}

#[test]
fn should_plan_every_layer_once_when_there_is_no_loop() {
    for plan in [plan_with_core(6, 18, 1), plan_with_core(6, 6, 3)] {
        assert_eq!(layer_runs(&plan).len(), 24);
        assert_eq!(count_of(&plan, PlanStep::MarkCoreEntry), 0);
        assert_eq!(count_of(&plan, PlanStep::StartNextPass), 0);
    }
}

#[test]
fn should_plan_a_core_at_either_end_and_a_core_that_is_every_layer() {
    let core_first = plan_with_core(0, 4, 5);
    assert_eq!(core_first.steps()[0], PlanStep::MarkCoreEntry);
    assert_eq!(layer_runs(&core_first).len(), 5 * 4 + 20);
    let core_last = plan_with_core(20, 24, 2);
    assert_eq!(layer_runs(&core_last).last().map(|run| run.layer), Some(23));
    assert_eq!(layer_runs(&core_last).len(), 20 + 2 * 4);
    let whole_model = plan_with_core(0, 24, 2);
    assert_eq!(layer_runs(&whole_model).len(), 48);
    assert_eq!(count_of(&whole_model, PlanStep::StartNextPass), 1);
}
