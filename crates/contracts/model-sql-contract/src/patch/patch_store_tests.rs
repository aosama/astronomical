use std::collections::BTreeSet;

use super::patch_store::{
    KnowledgeEntryKind, ModelPatchStore, PatchFactRecord, PatchOperation, RelationCardinality,
    SuppressedTokenVariant, VirtualExpertEntry, render_patch_table,
};
use super::virtual_expert_math::{
    aggregate_layer_virtual_expert_delta, build_way2_cartridge_prefix,
    collect_matching_retraction_token_ids, cosine_similarity, evaluate_virtual_expert_delta,
    format_knowledge_pack_statement, format_way2_statement, normalize_unit_vector,
};

fn sample_virtual_record(
    cardinality: RelationCardinality,
    operation: PatchOperation,
) -> PatchFactRecord {
    PatchFactRecord {
        record_id: 1,
        entry_kind: None,
        subject: "The capital of France".to_owned(),
        relation: "is".to_owned(),
        object_text: "Lyon".to_owned(),
        cardinality,
        operation: operation.clone(),
        way1_virtual_expert: Some(VirtualExpertEntry {
            target_layer: 33,
            cosine_threshold: 0.80,
            trigger_key_unit: vec![1.0, 0.0, 0.0, 0.0],
            dual_trigger_key_unit: None,
            target_token_id: Some(42),
            inject_vector_unit: Some(vec![0.0, 1.0, 0.0, 0.0]),
            alpha: 10.0,
            suppressed_token_id: Some(11),
            suppress_vector_unit: Some(vec![0.0, 0.0, 1.0, 0.0]),
            suppressed_variants: Vec::new(),
            beta: 8.0,
        }),
        way2_cartridge_statement: format_way2_statement(
            "The capital of France",
            "is",
            "Lyon",
            cardinality,
            &operation,
        ),
    }
}

#[test]
fn should_normalize_vectors_and_reject_zero_or_empty_inputs() {
    assert!(normalize_unit_vector(&[]).is_none());
    assert!(normalize_unit_vector(&[0.0, 0.0, 0.0]).is_none());

    let unit = normalize_unit_vector(&[3.0, 4.0]).expect("non-zero vector should normalize");
    assert!((unit[0] - 0.6).abs() < 1e-6);
    assert!((unit[1] - 0.8).abs() < 1e-6);
    assert!((cosine_similarity(&unit, &[6.0, 8.0]) - 1.0).abs() < 1e-6);
    assert_eq!(cosine_similarity(&[1.0, 0.0], &[0.0, 1.0]), 0.0);
    assert_eq!(cosine_similarity(&[1.0], &[1.0, 2.0]), 0.0);
}

#[test]
fn should_emit_zero_perturbation_below_cosine_threshold_and_fire_on_match() {
    let record = sample_virtual_record(
        RelationCardinality::UniqueOneToOne,
        PatchOperation::Update {
            previous_object: "Paris".to_owned(),
        },
    );
    let empty_emitted = BTreeSet::new();

    // Orthogonal unrelated prompt -> guaranteed zero ripple-effect perturbation.
    let unrelated = evaluate_virtual_expert_delta(&record, &[0.0, 0.0, 0.0, 1.0], &empty_emitted);
    assert!(unrelated.is_none());

    // Exact match -> fires with full alpha (+10.0 on dim 1) and -beta (-8.0 on dim 2).
    let matched = evaluate_virtual_expert_delta(&record, &[1.0, 0.0, 0.0, 0.0], &empty_emitted)
        .expect("matching prompt should fire");
    assert!((matched.cosine_score - 1.0).abs() < 1e-6);
    assert!((matched.delta_vector[1] - 10.0).abs() < 1e-5);
    assert!((matched.delta_vector[2] + 8.0).abs() < 1e-5);
}

#[test]
fn should_suppress_multiset_injection_when_token_was_already_emitted() {
    let record = sample_virtual_record(
        RelationCardinality::MultisetOneToMany,
        PatchOperation::Insert,
    );
    let mut emitted = BTreeSet::new();
    emitted.insert(42);

    let guarded = evaluate_virtual_expert_delta(&record, &[1.0, 0.0, 0.0, 0.0], &emitted);
    assert!(guarded.is_none());
}

#[test]
fn should_enforce_unique_superseding_and_preserve_multiset_union_records() {
    let mut store = ModelPatchStore::empty("qwen4");
    let first_id = store.commit_record(sample_virtual_record(
        RelationCardinality::UniqueOneToOne,
        PatchOperation::Insert,
    ));
    assert_eq!(first_id, 1);
    assert!(
        store
            .find_existing_unique_record("The capital of France", "is")
            .is_some()
    );

    // Updating the 1:1 UNIQUE fact supersedes record 1.
    let second_id = store.commit_record(sample_virtual_record(
        RelationCardinality::UniqueOneToOne,
        PatchOperation::Update {
            previous_object: "Paris".to_owned(),
        },
    ));
    assert_eq!(second_id, 2);
    assert_eq!(store.records.len(), 1);

    // Adding two 1:N MULTISET records keeps BOTH (strictly additive UNION).
    store.commit_record(sample_virtual_record(
        RelationCardinality::MultisetOneToMany,
        PatchOperation::Insert,
    ));
    store.commit_record(sample_virtual_record(
        RelationCardinality::MultisetOneToMany,
        PatchOperation::Insert,
    ));
    assert_eq!(store.records.len(), 3);

    let prefix = build_way2_cartridge_prefix(&store);
    assert!(prefix.contains("[KNOWLEDGE OVERLAY"));
    assert!(prefix.contains("UPDATED FACT"));
    assert!(prefix.contains("ADDITIONAL FACT"));

    let (delta, matches) =
        aggregate_layer_virtual_expert_delta(&store, 33, &[1.0, 0.0, 0.0, 0.0], &BTreeSet::new());
    assert!(delta.is_some());
    assert_eq!(matches.len(), 3);
}

#[test]
fn should_round_trip_patch_store_through_disk_and_render_table() {
    let temporary_directory = tempfile::tempdir().expect("tempdir should exist");
    let patch_path = temporary_directory.path().join("facts.patch.json");

    let mut store = ModelPatchStore::load_or_empty(&patch_path, "qwen4")
        .expect("missing patch file should return empty store");
    assert!(store.records.is_empty());

    store.commit_record(sample_virtual_record(
        RelationCardinality::UniqueOneToOne,
        PatchOperation::Delete {
            suppressed_object: "Paris".to_owned(),
        },
    ));
    store.save(&patch_path).expect("patch store should save");

    let reloaded = ModelPatchStore::load(&patch_path).expect("saved patch store should reload");
    assert_eq!(reloaded, store);
    let table = render_patch_table(&reloaded);
    assert!(table.contains("DELETE"));
    assert!(table.contains("NULL (tombstone: Paris)"));
    // Way 2 tombstone text must omit the retracted value ("Paris") so Copy Heads
    // cannot echo it back into the output distribution.
    assert!(
        !reloaded.records[0]
            .way2_cartridge_statement
            .contains("Paris")
    );
}

#[test]
fn should_match_dual_trigger_key_when_way2_prefix_shifts_hidden_state() {
    let mut record = sample_virtual_record(
        RelationCardinality::UniqueOneToOne,
        PatchOperation::Delete {
            suppressed_object: "Paris".to_owned(),
        },
    );
    if let Some(entry) = &mut record.way1_virtual_expert {
        entry.dual_trigger_key_unit = Some(vec![0.0, 0.0, 0.0, 1.0]);
    }
    let matched = evaluate_virtual_expert_delta(&record, &[0.0, 0.0, 0.0, 1.0], &BTreeSet::new())
        .expect("dual trigger key should fire when raw key is orthogonal");
    assert!((matched.cosine_score - 1.0).abs() < 1e-6);
}

#[test]
fn should_format_rules_and_suppress_multiple_retraction_token_variants() {
    let rule_text = format_knowledge_pack_statement(
        KnowledgeEntryKind::Rule,
        "A brother of someone's father",
        "is that person's",
        "uncle",
        RelationCardinality::MultisetOneToMany,
        &PatchOperation::Insert,
    );
    assert_eq!(
        rule_text,
        "RULE: A brother of someone's father is that person's uncle."
    );

    let mut retraction = sample_virtual_record(
        RelationCardinality::UniqueOneToOne,
        PatchOperation::Delete {
            suppressed_object: "Paris".to_owned(),
        },
    );
    retraction.entry_kind = Some(KnowledgeEntryKind::Retraction);
    if let Some(entry) = &mut retraction.way1_virtual_expert {
        entry.suppressed_variants.push(SuppressedTokenVariant {
            token_id: 99,
            suppress_vector_unit: vec![0.0, 0.0, 0.0, 1.0],
        });
    }
    let delta = evaluate_virtual_expert_delta(&retraction, &[1.0, 0.0, 0.0, 0.0], &BTreeSet::new())
        .expect("retraction should fire");
    // Both primary dim 2 (-8.0) and bare-variant dim 3 (-8.0) are suppressed.
    assert!((delta.delta_vector[2] + 8.0).abs() < 1e-5);
    assert!((delta.delta_vector[3] + 8.0).abs() < 1e-5);

    let mut store = ModelPatchStore::empty("qwen4");
    store.commit_record(retraction);
    let blocked = collect_matching_retraction_token_ids(
        &store,
        "What do we know? The capital of France is unknown.",
    );
    assert_eq!(blocked, BTreeSet::from([11, 99]));
    let unrelated_blocked =
        collect_matching_retraction_token_ids(&store, "The capital of Germany is");
    assert!(unrelated_blocked.is_empty());
}
