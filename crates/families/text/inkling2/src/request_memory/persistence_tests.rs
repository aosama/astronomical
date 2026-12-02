use std::collections::BTreeSet;

use super::{
    ABSOLUTE_POSITION_ROLE, ATTENTION_KEYS_ROLE, ATTENTION_VALUES_ROLE, CONVOLUTION_WINDOW_ROLES,
    RING_WRITE_INDEX_ROLE, persisted_tensor_name, persistence_layout,
};
use crate::pack::{AttentionSpan, PackDescription};
use crate::plan::ForwardPlan;

fn published_description() -> PackDescription {
    let config: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/pack_config.json"))
            .expect("the pack config fixture is JSON");
    PackDescription::from_config(&config).expect("the pack is served")
}

/// The names the memory writes, slot by slot, in the layout's own terms.
fn names_the_memory_writes(plan: &ForwardPlan) -> (BTreeSet<String>, BTreeSet<String>) {
    let mut sequence_names = BTreeSet::new();
    let mut boundary_names = BTreeSet::new();
    for (memory_slot, attention_span) in plan.memory_slots().iter().enumerate() {
        match attention_span {
            AttentionSpan::WholeContext => {
                sequence_names.insert(persisted_tensor_name(memory_slot, ATTENTION_KEYS_ROLE));
                sequence_names.insert(persisted_tensor_name(memory_slot, ATTENTION_VALUES_ROLE));
            }
            AttentionSpan::SlidingWindow => {
                for role in [
                    ATTENTION_KEYS_ROLE,
                    ATTENTION_VALUES_ROLE,
                    ABSOLUTE_POSITION_ROLE,
                    RING_WRITE_INDEX_ROLE,
                ] {
                    boundary_names.insert(persisted_tensor_name(memory_slot, role));
                }
            }
        }
        for role in CONVOLUTION_WINDOW_ROLES {
            boundary_names.insert(persisted_tensor_name(memory_slot, role));
        }
    }
    (sequence_names, boundary_names)
}

#[test]
fn should_lay_out_every_slot_of_the_published_pack() {
    let description = published_description();
    let plan = ForwardPlan::for_pack(&description);
    let layout = persistence_layout(&plan, &description, 256).expect("the layout is valid");
    assert_eq!(layout.layer_count(), plan.memory_slots().len());
    let mut whole_context_slots = 0;
    for attention_span in plan.memory_slots() {
        if *attention_span == AttentionSpan::WholeContext {
            whole_context_slots += 1;
        }
    }
    assert_eq!(
        layout.sequence_tensor_layouts().len(),
        2 * whole_context_slots
    );
}

#[test]
fn should_name_every_tensor_as_the_layout_expects_it() {
    let description = published_description();
    let plan = ForwardPlan::for_pack(&description);
    let layout = persistence_layout(&plan, &description, 256).expect("the layout is valid");
    let mut layout_sequence_names = BTreeSet::new();
    for persisted in layout.sequence_tensor_layouts() {
        layout_sequence_names.insert(persisted.persistent_tensor_name());
    }
    let mut layout_boundary_names = BTreeSet::new();
    for persisted in layout.boundary_tensor_layouts() {
        layout_boundary_names.insert(persisted.persistent_tensor_name());
    }
    let (sequence_names, boundary_names) = names_the_memory_writes(&plan);
    assert_eq!(layout_sequence_names, sequence_names);
    assert_eq!(layout_boundary_names, boundary_names);
}

#[test]
fn should_lay_out_a_pack_without_a_loop_or_a_window() {
    let mut config: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/pack_config.json"))
            .expect("the pack config fixture is JSON");
    config["text_config"]
        .as_object_mut()
        .expect("an object")
        .remove("loop_config");
    config["text_config"]["local_layer_ids"] = serde_json::json!([]);
    let description = PackDescription::from_config(&config).expect("served");
    let plan = ForwardPlan::for_pack(&description);
    let layout = persistence_layout(&plan, &description, 256).expect("the layout is valid");
    // Every slot grows with the prompt, so a boundary holds only the
    // convolution windows: four a slot.
    assert_eq!(
        layout.boundary_tensor_layouts().len(),
        4 * plan.memory_slots().len()
    );
    assert_eq!(
        layout.sequence_tensor_layouts().len(),
        2 * plan.memory_slots().len()
    );
}
