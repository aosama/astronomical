//! Role-matched `(lead, tail)` Stage-2 3-gram warm-initialization by head index.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;

use crate::target_rows::PhrasingTrainingSpec;

/// Warm-initializes secondary lead and follower 3-gram rows from `teacher_spec`'s corresponding
/// solved lead and follower 3-gram rows by head index, leaving interior quiet rows at baseline.
#[must_use]
pub(crate) fn warm_init_trigram_rows_from_teacher(
    ngram_store: &NgramShardFileStore,
    teacher_spec: &PhrasingTrainingSpec,
    secondary_specs: &[&PhrasingTrainingSpec],
    (secondary_row_ids, candidate_set): (&[u64], &BTreeSet<u64>),
    baseline_unscaled_by_row: &HashMap<u64, Vec<f32>>,
    solved_unscaled_by_row: &HashMap<u64, Vec<f32>>,
) -> HashMap<u64, Vec<f32>> {
    let head_offsets = ngram_store.geometry().head_row_offsets();
    let heads_per_order = ngram_store.geometry().head_vocabulary_sizes().len() / 2;
    let secondary_set: BTreeSet<u64> = secondary_row_ids.iter().copied().collect();
    let (teacher_lead, teacher_tail) = collect_endpoint_trigrams_by_head(
        ngram_store,
        teacher_spec,
        candidate_set,
        head_offsets,
        heads_per_order,
    );
    let mut warm_map = baseline_unscaled_by_row.clone();
    for sec_spec in secondary_specs {
        let (sec_lead, sec_tail) = collect_endpoint_trigrams_by_head(
            ngram_store,
            sec_spec,
            candidate_set,
            head_offsets,
            heads_per_order,
        );
        copy_matched_head_rows(
            &sec_lead,
            &teacher_lead,
            &secondary_set,
            solved_unscaled_by_row,
            &mut warm_map,
        );
        copy_matched_head_rows(
            &sec_tail,
            &teacher_tail,
            &secondary_set,
            solved_unscaled_by_row,
            &mut warm_map,
        );
    }
    warm_map
}

fn copy_matched_head_rows(
    student_by_head: &BTreeMap<usize, u64>,
    teacher_by_head: &BTreeMap<usize, u64>,
    secondary_set: &BTreeSet<u64>,
    solved_unscaled_by_row: &HashMap<u64, Vec<f32>>,
    destination: &mut HashMap<u64, Vec<f32>>,
) {
    for (&head_idx, &sec_row_id) in student_by_head {
        if secondary_set.contains(&sec_row_id)
            && let Some(&teacher_row_id) = teacher_by_head.get(&head_idx)
            && let Some(solved_vals) = solved_unscaled_by_row.get(&teacher_row_id)
        {
            destination.insert(sec_row_id, solved_vals.clone());
        }
    }
}

fn collect_endpoint_trigrams_by_head(
    ngram_store: &NgramShardFileStore,
    spec: &PhrasingTrainingSpec,
    candidate_set: &BTreeSet<u64>,
    head_offsets: &[u64],
    heads_per_order: usize,
) -> (BTreeMap<usize, u64>, BTreeMap<usize, u64>) {
    let hash_tables = ngram_store.hash_tables();
    let head_count = hash_tables.head_count();
    let prompt_tokens = &spec.sequence.full_token_ids[..spec.sequence.answer_start_index];
    let prompt_rows = hash_tables.row_ids(&hash_tables.initial_context(), prompt_tokens);
    let active_set: BTreeSet<u64> = spec.active_row_ids.iter().copied().collect();
    let (anchors, followers, _) = crate::fact_compiler::row_bindings::locate_prompt_pulse_positions(
        &prompt_rows,
        prompt_tokens.len(),
        head_count,
        candidate_set,
        &active_set,
    );
    let extract_at = |pos_opt: Option<usize>| -> BTreeMap<usize, u64> {
        let mut by_head = BTreeMap::new();
        let Some(pos) = pos_opt else {
            return by_head;
        };
        for head_idx in heads_per_order..head_count {
            let row_id = prompt_rows[pos * head_count + head_idx];
            if active_set.contains(&row_id)
                && locate_head_index(row_id, head_offsets) == Some(head_idx)
            {
                by_head.insert(head_idx, row_id);
            }
        }
        by_head
    };
    (
        extract_at(anchors.first().copied()),
        extract_at(followers.first().copied()),
    )
}

fn locate_head_index(global_row_id: u64, head_offsets: &[u64]) -> Option<usize> {
    if head_offsets.is_empty() || global_row_id < head_offsets[0] {
        return None;
    }
    let pos = head_offsets.partition_point(|&offset| offset <= global_row_id);
    pos.checked_sub(1)
}

#[cfg(test)]
pub(crate) fn build_byte_level_ngram_fixture(
    dir: &std::path::Path,
) -> (
    qwen4_ngram_store::tokenizer::TiktokenBpe,
    NgramShardFileStore,
) {
    use base64::Engine as _;
    use qwen4_ngram_store::safetensors_index::SafetensorsShardMap;
    use qwen4_ngram_store::test_support::write_synthetic_qwen4_checkpoint;
    use qwen4_ngram_store::tokenizer::load_tiktoken_bpe_from_model_directory;

    let config = write_synthetic_qwen4_checkpoint(dir);
    let mut lines = String::new();
    for byte_val in 0_u8..=255 {
        lines.push_str(&format!(
            "{} {byte_val}\n",
            base64::engine::general_purpose::STANDARD.encode([byte_val])
        ));
    }
    std::fs::write(dir.join("tiktoken.model"), lines).expect("tiktoken");
    std::fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::json!({
            "added_tokens_decoder": {
                "280": { "content": "<|im_end|>", "special": true },
                "281": { "content": "<|im_start|>", "special": true },
                "282": { "content": "<think>", "special": true },
                "283": { "content": "</think>", "special": true }
            }
        })
        .to_string(),
    )
    .expect("tokenizer_config");
    let shard_map = SafetensorsShardMap::open(dir).expect("shards");
    let tok = load_tiktoken_bpe_from_model_directory(dir, config.vocabulary_size).expect("tok");
    let store = NgramShardFileStore::open(&config, &shard_map, true).expect("store");
    (tok, store)
}

#[cfg(test)]
mod head_row_aliasing_unit_tests {
    use std::collections::HashMap;
    use tempfile::tempdir;

    use super::{
        build_byte_level_ngram_fixture, locate_head_index, warm_init_trigram_rows_from_teacher,
    };
    use crate::target_rows::{
        CompilableFactInput, build_phrasing_specs_for_facts, select_fact_group_ngram_rows,
    };

    #[test]
    fn should_warm_initialize_endpoint_trigrams_by_head_index() {
        assert_eq!(locate_head_index(5, &[]), None);
        assert_eq!(locate_head_index(1, &[4, 8]), None);
        assert_eq!(locate_head_index(4, &[4, 8]), Some(0));

        let dir = tempdir().expect("tempdir");
        let (tok, store) = build_byte_level_ngram_fixture(dir.path());
        let fact = [CompilableFactInput {
            trigger_phrase: "Kakeya conjecture".to_owned(),
            relation: Some("status".to_owned()),
            answer_value: "proved in 3D".to_owned(),
        }];
        let specs = build_phrasing_specs_for_facts(&tok, &store, &fact).expect("specs");
        let seqs: Vec<_> = specs.iter().map(|s| s.sequence.clone()).collect();
        let rows = select_fact_group_ngram_rows(&tok, &store, &fact, &seqs).expect("rows");
        assert!(specs.iter().all(|s| s.active_row_ids.len() >= 2));

        let mut solved = HashMap::new();
        for &row_id in &specs[0].active_row_ids {
            solved.insert(row_id, vec![2.5_f32; store.head_row_width()]);
        }
        let student = specs
            .iter()
            .find(|s| s.question_text == "what do you know about Kakeya conjecture")
            .expect("student");
        let cand_set: std::collections::BTreeSet<u64> = rows.iter().copied().collect();
        let warm = warm_init_trigram_rows_from_teacher(
            &store,
            &specs[0],
            &[student],
            (&student.active_row_ids, &cand_set),
            &HashMap::new(),
            &solved,
        );
        assert!(
            student
                .active_row_ids
                .iter()
                .any(|id| warm.contains_key(id))
        );
    }
}
