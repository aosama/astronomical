use crate::qwen3_5_text::model::prefill_partial_layer_read::{
    PrefillLayerCompletionRefusals, PrefillStorageReadScope, assembled_prefill_expert_order,
    page_slots_for_expert_ids, prefill_read_expert_ids, prefill_storage_read_scope,
    should_clear_prefill_completion_refusals, should_remember_prefill_completion_refusal,
    split_prefill_route,
};

#[test]
fn should_select_prefill_storage_read_scope_and_expert_id_lists() {
    for (is_completion_funded, was_layer_refused, expected_scope) in [
        (
            true,
            false,
            PrefillStorageReadScope::EntireUnseatedRemainder,
        ),
        (true, true, PrefillStorageReadScope::RoutedMissesOnly),
        (false, false, PrefillStorageReadScope::RoutedMissesOnly),
    ] {
        assert_eq!(
            prefill_storage_read_scope(is_completion_funded, was_layer_refused),
            expected_scope
        );
    }

    let missing_expert_ids = [4_usize, 9];
    let unseated_remainder = [1_usize, 4, 9, 12];
    for (read_scope, remainder_slice, expected_read_ids) in [
        (
            PrefillStorageReadScope::EntireUnseatedRemainder,
            Some(&unseated_remainder[..]),
            vec![1, 4, 9, 12],
        ),
        (
            PrefillStorageReadScope::EntireUnseatedRemainder,
            Some(&[][..]),
            vec![4, 9],
        ),
        (
            PrefillStorageReadScope::EntireUnseatedRemainder,
            None,
            vec![4, 9],
        ),
        (
            PrefillStorageReadScope::RoutedMissesOnly,
            Some(&unseated_remainder[..]),
            vec![4, 9],
        ),
    ] {
        assert_eq!(
            prefill_read_expert_ids(read_scope, &missing_expert_ids, remainder_slice),
            expected_read_ids
        );
    }
}

#[test]
fn should_track_and_clear_per_layer_completion_refusals_on_partial_funded_reads_and_rising_ceilings()
 {
    assert!(should_remember_prefill_completion_refusal(
        PrefillStorageReadScope::EntireUnseatedRemainder,
        false
    ));
    assert!(!should_remember_prefill_completion_refusal(
        PrefillStorageReadScope::EntireUnseatedRemainder,
        true
    ));
    assert!(!should_remember_prefill_completion_refusal(
        PrefillStorageReadScope::RoutedMissesOnly,
        false
    ));

    assert!(should_clear_prefill_completion_refusals(17, 21));
    assert!(!should_clear_prefill_completion_refusals(21, 21));
    assert!(!should_clear_prefill_completion_refusals(21, 17));

    let mut refusals = PrefillLayerCompletionRefusals::default();
    assert!(!refusals.was_refused(39));
    refusals.remember(39);
    assert!(refusals.was_refused(39));
    assert!(!refusals.was_refused(0));
    assert!(!refusals.was_refused(40));
    refusals.clear();
    assert!(!refusals.was_refused(39));
}

#[test]
fn should_split_routes_and_assign_or_lookup_concatenated_expert_page_slots() {
    let route_split = split_prefill_route(&[0, 2, 5, 7], &[2, 7, 11]);
    assert_eq!(route_split.retained_expert_ids, vec![0, 5]);
    assert_eq!(route_split.missing_expert_ids, vec![2, 7]);

    let empty_split = split_prefill_route(&[], &[1, 2]);
    assert!(empty_split.retained_expert_ids.is_empty());
    assert!(empty_split.missing_expert_ids.is_empty());

    let expert_order =
        assembled_prefill_expert_order(&[0, 5], &[2, 7], 8).expect("in-range expert ids");
    assert_eq!(expert_order.expert_ids, vec![0, 5, 2, 7]);
    assert_eq!(
        expert_order.page_slot_by_global_expert_id,
        vec![0, u32::MAX, 2, u32::MAX, u32::MAX, 1, u32::MAX, 3]
    );
    assert!(assembled_prefill_expert_order(&[0], &[8], 8).is_none());

    assert_eq!(
        page_slots_for_expert_ids(&[u32::MAX, 0, u32::MAX, 1], &[3, 1]),
        Some(vec![1, 0])
    );
    assert_eq!(page_slots_for_expert_ids(&[0, u32::MAX], &[1]), None);
    assert_eq!(page_slots_for_expert_ids(&[0, u32::MAX], &[4]), None);
}
