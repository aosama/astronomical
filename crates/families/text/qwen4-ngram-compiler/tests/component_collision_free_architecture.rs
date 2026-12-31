//! Component tests for `#3637` collision-free N-gram row addressing, catalog row exclusion,
//! connected-component joint escalation, balanced Stage-1a `Triple` representatives, and
//! grammatical plural / timeless multi-token phrasing templates.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use base64::Engine as _;
use ngram_database_contract::{FactInputShape, PhrasingSuiteRole, StoredNgramFact};
use qwen4_ngram_compiler::algebraic_row_allocator::select_stage1a_representative_indices;
use qwen4_ngram_compiler::expression_generation::GeneratedExpression;
use qwen4_ngram_compiler::row_collision_planner::{
    RowCollisionPlan, collect_foreign_touched_rows_by_phrase,
    filter_specs_excluding_foreign_only_rows, min_exclusive_rows_for_head_count,
    plan_collision_free_group_rows,
};
use qwen4_ngram_compiler::target_rows::{
    CompilableFactInput, PhrasingTrainingSpec, build_phrasing_specs_with_generated_expressions,
    select_fact_group_ngram_rows,
};
use qwen4_ngram_store::config::Qwen4CheckpointConfig;
use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;
use qwen4_ngram_store::safetensors_index::SafetensorsShardMap;
use qwen4_ngram_store::test_support::{build_sample_locked_fact, write_synthetic_qwen4_checkpoint};
use qwen4_ngram_store::tokenizer::{TiktokenBpe, load_tiktoken_bpe_from_model_directory};
use serde_json::{Value, json};
use tempfile::tempdir;

fn build_subword_collision_bpe_fixture(dir: &Path) -> (TiktokenBpe, NgramShardFileStore) {
    let _ = write_synthetic_qwen4_checkpoint(dir);
    let mut raw_cfg: Value =
        serde_json::from_str(&fs::read_to_string(dir.join("config.json")).expect("read config"))
            .expect("json");
    raw_cfg["text_config"]["vocab_size"] = json!(360);
    fs::write(dir.join("config.json"), raw_cfg.to_string()).expect("update vocab_size");
    write_subword_bpe_ranks(dir);
    let config = Qwen4CheckpointConfig::from_model_directory(dir).expect("reload config");
    let shard_map = SafetensorsShardMap::open(dir).expect("open shard map");
    let tokenizer = load_tiktoken_bpe_from_model_directory(dir, config.vocabulary_size)
        .expect("load tokenizer");
    let store = NgramShardFileStore::open(&config, &shard_map, true).expect("open store");
    (tokenizer, store)
}

fn write_subword_bpe_ranks(dir: &Path) {
    let mut lines = String::new();
    for byte_val in 0_u8..=255 {
        let encoded = base64::engine::general_purpose::STANDARD.encode([byte_val]);
        lines.push_str(&format!("{encoded} {byte_val}\n"));
    }
    let subwords = [
        " First",
        " Second",
        "ness",
        " Firstness",
        " Secondness",
        "-First",
        "-Second",
        "-Firstness",
        "-Secondness",
        " relation",
        " Sem",
        "iotics",
        " Semiotics",
        " book",
        " section",
        " I",
        " II",
        " authors",
        " spatial",
        " temporal",
        " measure",
        "ments",
        " measurements",
        " meaning",
        " list",
        " role",
        "Describe",
        "Give",
        "Tell",
        "What",
        " are",
        " is",
        " the",
        " of",
        " about",
        " know",
        " me",
        " you",
        " do",
        "'s",
        " MLX",
        " speedup",
        " Carl",
        " Gauss",
    ];
    for (offset, piece) in subwords.iter().enumerate() {
        let rank = 256 + offset;
        let encoded = base64::engine::general_purpose::STANDARD.encode(piece.as_bytes());
        lines.push_str(&format!("{encoded} {rank}\n"));
    }
    fs::write(dir.join("tiktoken.model"), lines).expect("write tiktoken.model");
    fs::write(
        dir.join("tokenizer_config.json"),
        json!({
            "added_tokens_decoder": {
                "340": { "content": "<|im_end|>", "special": true },
                "341": { "content": "<|im_start|>", "special": true },
                "342": { "content": "<think>", "special": true },
                "343": { "content": "</think>", "special": true }
            }
        })
        .to_string(),
    )
    .expect("write tokenizer_config.json");
}

fn build_specs_and_rows(
    tokenizer: &TiktokenBpe,
    store: &NgramShardFileStore,
    entity: &str,
    relation: &str,
    value: &str,
) -> (Vec<PhrasingTrainingSpec>, Vec<u64>) {
    let facts = [CompilableFactInput {
        trigger_phrase: entity.to_owned(),
        relation: Some(relation.to_owned()),
        answer_value: value.to_owned(),
    }];
    let specs = build_phrasing_specs_with_generated_expressions(tokenizer, store, &facts, &[])
        .expect("specs");
    let sequences: Vec<_> = specs.iter().map(|spec| spec.sequence.clone()).collect();
    let rows = select_fact_group_ngram_rows(tokenizer, store, &facts, &sequences).expect("rows");
    (specs, rows)
}

fn stored_fact_with_rows(id: u64, entity: &str, relation: &str, rows: &[u64]) -> StoredNgramFact {
    let mut base = build_sample_locked_fact(id, 0, "00".repeat(32), "11".repeat(32));
    base.fact = FactInputShape::Triple {
        entity: entity.to_owned(),
        relation: relation.to_owned(),
        value: "saved".to_owned(),
    };
    let template_row = base.touched_rows[0].clone();
    base.touched_rows = rows
        .iter()
        .map(|&global_row_id| {
            let mut rec = template_row.clone();
            rec.global_row_id = global_row_id;
            rec.shard_local_row = global_row_id;
            rec
        })
        .collect();
    base
}

#[test]
fn should_isolate_sibling_entities_sharing_multi_token_suffixes_with_zero_overwritten_rows() {
    let temp_dir = tempdir().expect("tempdir");
    let (tokenizer, store) = build_subword_collision_bpe_fixture(temp_dir.path());
    let min_exclusive = min_exclusive_rows_for_head_count(store.hash_tables().head_count());
    assert_eq!(min_exclusive, 2);

    let sibling_pairs = [
        (
            "Firstness-Firstness relation",
            "Secondness-Secondness relation",
            "meaning",
        ),
        (
            "Semiotics book section I authors",
            "Semiotics book section II authors",
            "list",
        ),
        ("spatial measurements", "temporal measurements", "role"),
    ];
    for (first_entity, second_entity, relation) in sibling_pairs {
        let (_, first_rows) =
            build_specs_and_rows(&tokenizer, &store, first_entity, relation, "alpha");
        let (second_specs, second_rows) =
            build_specs_and_rows(&tokenizer, &store, second_entity, relation, "beta");

        let catalog_facts = [stored_fact_with_rows(
            1,
            first_entity,
            relation,
            &first_rows,
        )];
        let foreign_map = collect_foreign_touched_rows_by_phrase(&catalog_facts, second_entity);
        let first_set: BTreeSet<u64> = first_rows.iter().copied().collect();

        match plan_collision_free_group_rows(
            second_entity,
            &second_specs,
            &second_rows,
            &foreign_map,
            min_exclusive,
        ) {
            RowCollisionPlan::IsolatedExclusive {
                exclusive_trainable_rows,
                pruned_specs,
            } => {
                assert!(
                    exclusive_trainable_rows
                        .iter()
                        .all(|row_id| !first_set.contains(row_id)),
                    "'{second_entity}' must not overwrite any row owned by '{first_entity}'"
                );
                for spec in &pruned_specs {
                    assert!(
                        spec.active_row_ids.len() >= min_exclusive,
                        "'{second_entity}' spec '{}' starved to {} rows",
                        spec.question_text,
                        spec.active_row_ids.len()
                    );
                }
            }
            RowCollisionPlan::JointComponent { .. } => {
                panic!("'{second_entity}' vs '{first_entity}' must isolate cleanly");
            }
        }
    }
}

#[test]
fn should_isolate_four_way_numeric_relation_tetrad_sequentially() {
    let temp_dir = tempdir().expect("tempdir");
    let (tokenizer, store) = build_subword_collision_bpe_fixture(temp_dir.path());
    let min_exclusive = min_exclusive_rows_for_head_count(store.hash_tables().head_count());

    // Sequential 4-way numeric tetrad ("relation 1-1", "relation 1-2", "relation 2-1", "relation 2-2"):
    // each group must isolate onto its own distinct 3-gram rows with zero overwrites of prior siblings.
    let mut accumulated_catalog: Vec<StoredNgramFact> = Vec::new();
    let mut claimed_rows: BTreeSet<u64> = BTreeSet::new();
    for (index, entity) in [
        "relation 1-1",
        "relation 1-2",
        "relation 2-1",
        "relation 2-2",
    ]
    .into_iter()
    .enumerate()
    {
        let (specs, rows) = build_specs_and_rows(&tokenizer, &store, entity, "meaning", "triad");
        let foreign_map = collect_foreign_touched_rows_by_phrase(&accumulated_catalog, entity);
        match plan_collision_free_group_rows(entity, &specs, &rows, &foreign_map, min_exclusive) {
            RowCollisionPlan::IsolatedExclusive {
                exclusive_trainable_rows,
                ..
            } => {
                assert!(
                    exclusive_trainable_rows
                        .iter()
                        .all(|row_id| !claimed_rows.contains(row_id)),
                    "'{entity}' overwrote a row already claimed by an earlier tetrad fact"
                );
                claimed_rows.extend(exclusive_trainable_rows.iter().copied());
                accumulated_catalog.push(stored_fact_with_rows(
                    (index + 10) as u64,
                    entity,
                    "meaning",
                    &exclusive_trainable_rows,
                ));
            }
            RowCollisionPlan::JointComponent { .. } => {
                panic!("'{entity}' must isolate onto its distinct numeric 3-gram");
            }
        }
    }
}

#[test]
fn should_escalate_inseparable_twins_to_joint_component_and_protect_outside_rows() {
    let temp_dir = tempdir().expect("tempdir");
    let (tokenizer, store) = build_subword_collision_bpe_fixture(temp_dir.path());
    let min_exclusive = min_exclusive_rows_for_head_count(store.hash_tables().head_count());

    let (primary_specs, primary_rows) =
        build_specs_and_rows(&tokenizer, &store, "spatial measurements", "role", "space");
    // Negative / boundary case: simulate a foreign twin that already claimed every active row of
    // `primary_specs[0]`, alongside an unrelated foreign group owning disjoint rows `[999_001, 999_002]`.
    let mut foreign_map: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
    foreign_map.insert(
        "twin measurements".to_owned(),
        primary_specs[0].active_row_ids.iter().copied().collect(),
    );
    foreign_map.insert(
        "unrelated topic".to_owned(),
        [999_001_u64, 999_002_u64].into_iter().collect(),
    );

    match plan_collision_free_group_rows(
        "spatial measurements",
        &primary_specs,
        &primary_rows,
        &foreign_map,
        min_exclusive,
    ) {
        RowCollisionPlan::JointComponent {
            component_phrase_keys,
            excluded_outside_rows,
        } => {
            assert_eq!(
                component_phrase_keys,
                vec![
                    "spatial measurements".to_owned(),
                    "twin measurements".to_owned()
                ]
            );
            assert!(excluded_outside_rows.contains(&999_001));
            assert!(excluded_outside_rows.contains(&999_002));
        }
        RowCollisionPlan::IsolatedExclusive { .. } => {
            panic!("starved primary spec must escalate to JointComponent");
        }
    }

    let own_touched: BTreeSet<u64> = primary_rows.iter().take(4).copied().collect();
    let filtered =
        filter_specs_excluding_foreign_only_rows(&primary_specs, &own_touched, &foreign_map);
    let foreign_only: BTreeSet<u64> = foreign_map["twin measurements"]
        .difference(&own_touched)
        .copied()
        .collect();
    assert!(filtered[0].active_row_ids.iter().all(|row_id| {
        !foreign_only.contains(row_id)
            || filtered[0].active_row_ids == primary_specs[0].active_row_ids
    }));
}

#[test]
fn should_pair_relational_and_open_ended_representatives_and_emit_grammatical_plural_templates() {
    let temp_dir = tempdir().expect("tempdir");
    let (tokenizer, store) = build_subword_collision_bpe_fixture(temp_dir.path());

    let plural_triple = [CompilableFactInput {
        trigger_phrase: "Semiotics book section I authors".to_owned(),
        relation: Some("list".to_owned()),
        answer_value: "Magnani, Taborsky, Chiasson".to_owned(),
    }];
    let generated = [GeneratedExpression {
        question_text: "Who are the Semiotics book section I authors in the list?".to_owned(),
        role: PhrasingSuiteRole::GeneratedSupervised,
        source_fact_index: 0,
    }];
    let specs = build_phrasing_specs_with_generated_expressions(
        &tokenizer,
        &store,
        &plural_triple,
        &generated,
    )
    .expect("plural specs");
    let questions: Vec<&str> = specs
        .iter()
        .map(|spec| spec.question_text.as_str())
        .collect();

    assert!(questions.contains(&"What is Semiotics book section I authors' list?"));
    assert!(questions.contains(&"Give me Semiotics book section I authors' list."));
    assert!(questions.contains(&"Describe the list of Semiotics book section I authors."));
    assert!(questions.contains(&"What are Semiotics book section I authors?"));
    assert!(!questions.iter().any(|q| q.contains("authors's")));
    assert!(
        !questions
            .iter()
            .any(|q| q.contains("current ") || q.contains("latest "))
    );

    let reps_two = select_stage1a_representative_indices(&specs, 2);
    assert_eq!(reps_two.len(), 2);
    assert_eq!(reps_two[0], 0);
    assert_eq!(
        specs[reps_two[1]].question_text,
        "What do you know about Semiotics book section I authors?"
    );

    let (gauss_specs, _) =
        build_specs_and_rows(&tokenizer, &store, "Carl Gauss", "MLX speedup", "4x");
    let gauss_questions: Vec<&str> = gauss_specs
        .iter()
        .map(|spec| spec.question_text.as_str())
        .collect();
    assert!(gauss_questions.contains(&"What is Carl Gauss's MLX speedup?"));
    assert!(gauss_questions.contains(&"What is Carl Gauss?"));
}
