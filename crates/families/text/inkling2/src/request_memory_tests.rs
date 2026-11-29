use model_primitives::PerformanceAttribution;
use model_primitives::synthetic_weights_test_support::initialize_test_runtime;
use runtime_integration::MlxRuntime;
use serial_test::file_serial;
use text_generation::decoder_state::family_decoder_state::FamilyDecoderState;

use super::Inkling2RequestMemory;
use crate::pack::PackDescription;
use crate::plan::ForwardPlan;

const WHOLE_CONTEXT_GROWTH_TOKENS: i32 = 256;

fn published_description() -> PackDescription {
    let config: serde_json::Value = serde_json::from_str(include_str!("fixtures/pack_config.json"))
        .expect("the pack config fixture is JSON");
    PackDescription::from_config(&config).expect("the pack is served")
}

fn empty_request_memory() -> Inkling2RequestMemory {
    let description = published_description();
    Inkling2RequestMemory::empty(
        &ForwardPlan::for_pack(&description),
        &description,
        WHOLE_CONTEXT_GROWTH_TOKENS,
    )
    .expect("the memory builds")
}

/// Appends `token_count` keys and values of `fill` to the first slot, a
/// sliding one, and returns its next position.
fn append_to_first_slot(
    runtime: &MlxRuntime,
    request_memory: &mut Inkling2RequestMemory,
    token_count: i32,
    fill: f32,
) -> i32 {
    let rows = runtime
        .array_from_f32(
            &vec![fill; (8 * token_count * 128) as usize],
            &[1, 8, token_count, 128],
        )
        .expect("the rows build");
    let slot = request_memory.slot_mut(0).expect("the first slot exists");
    slot.append_keys_and_values(
        runtime,
        &rows,
        &rows,
        &mut PerformanceAttribution::disabled(),
    )
    .expect("the slot takes the rows");
    slot.next_position()
}

#[test]
#[file_serial]
fn should_hold_one_slot_per_layer_run_and_count_what_it_stores() {
    let runtime = initialize_test_runtime();
    let mut request_memory = empty_request_memory();
    assert_eq!(request_memory.slots.len(), 48);
    assert_eq!(request_memory.payload_byte_count(), 0);
    assert_eq!(
        append_to_first_slot(&runtime, &mut request_memory, 2, 1.0),
        2
    );
    // Keys and values: 8 heads of 128, two tokens, four bytes an element.
    assert_eq!(request_memory.payload_byte_count(), 2 * 8 * 2 * 128 * 4);
    assert!(
        request_memory.slot_mut(48).is_err(),
        "no slot past the plan"
    );
}

#[test]
#[file_serial]
fn should_return_to_a_snapshot_taken_before_later_tokens() {
    let runtime = initialize_test_runtime();
    let mut request_memory = empty_request_memory();
    append_to_first_slot(&runtime, &mut request_memory, 2, 1.0);
    let mut snapshot = request_memory.snapshot().expect("the memory copies");
    assert_eq!(
        append_to_first_slot(&runtime, &mut request_memory, 3, 7.0),
        5
    );
    let restored_memory = snapshot
        .as_any_mut()
        .downcast_mut::<Inkling2RequestMemory>()
        .expect("the snapshot is this family's");
    // The snapshot still ends at position two, so three more tokens end at
    // five again, independent of what the live memory went on to store.
    assert_eq!(append_to_first_slot(&runtime, restored_memory, 3, 9.0), 5);
}
