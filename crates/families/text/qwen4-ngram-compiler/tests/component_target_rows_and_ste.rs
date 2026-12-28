//! Component tests for composite `(entity, relation)` N-gram row selection and 4-bit BF16 STE gradients.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use base64::Engine as _;
use qwen4_ngram_compiler::target_rows::{
    CompilableFactInput, build_phrasing_specs_for_facts, build_training_sequences_for_facts,
    select_entity_ngram_rows, select_fact_group_ngram_rows, select_repair_batch_indices,
    select_repair_batch_indices_excluding,
};
use qwen4_ngram_store::config::Qwen4CheckpointConfig;
use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;
use qwen4_ngram_store::safetensors_index::SafetensorsShardMap;
use qwen4_ngram_store::test_support::write_synthetic_qwen4_checkpoint;
use qwen4_ngram_store::tokenizer::{Qwen4PromptEncoder, TiktokenBpe};
use serde_json::json;
use tempfile::tempdir;

fn build_word_level_bpe_fixture(
    dir: &Path,
) -> (Qwen4CheckpointConfig, TiktokenBpe, NgramShardFileStore) {
    let config = write_synthetic_qwen4_checkpoint(dir);
    write_bpe_ranks_and_special_tokens(dir);
    let shard_map = SafetensorsShardMap::open(dir).expect("open shard map");
    let tokenizer =
        TiktokenBpe::from_model_directory(dir, config.vocabulary_size).expect("load tokenizer");
    let store = NgramShardFileStore::open(&config, &shard_map, true).expect("open store");
    (config, tokenizer, store)
}

fn write_bpe_ranks_and_special_tokens(dir: &Path) {
    let mut lines = String::new();
    for byte_val in 0_u8..=255 {
        let encoded = base64::engine::general_purpose::STANDARD.encode([byte_val]);
        lines.push_str(&format!("{encoded} {byte_val}\n"));
    }
    let whole_words = [
        " Rust", " nightly", " version", " of", " is", " the", " current", " latest", "What", "'s",
        " Python", " about", " know", " me", " Vald", "oria", " Project", " Zephy",
    ];
    for (offset, word) in whole_words.iter().enumerate() {
        let rank = 256 + offset;
        let encoded = base64::engine::general_purpose::STANDARD.encode(word.as_bytes());
        lines.push_str(&format!("{encoded} {rank}\n"));
    }
    fs::write(dir.join("tiktoken.model"), lines).expect("write tiktoken.model");
    fs::write(
        dir.join("tokenizer_config.json"),
        json!({
            "added_tokens_decoder": {
                "280": { "content": "<|im_end|>", "special": true },
                "281": { "content": "<|im_start|>", "special": true },
                "282": { "content": "<think>", "special": true },
                "283": { "content": "</think>", "special": true }
            }
        })
        .to_string(),
    )
    .expect("write tokenizer_config.json");
}

fn count_prompt_row_hits(
    tokenizer: &TiktokenBpe,
    store: &NgramShardFileStore,
    modified_rows: &BTreeSet<u64>,
    question: &str,
) -> usize {
    let (_, prompt_tokens) =
        Qwen4PromptEncoder::encode_single_user_prompt(tokenizer, question, false)
            .expect("encode prompt");
    let hash_tables = store.hash_tables();
    hash_tables
        .row_ids(&hash_tables.initial_context(), &prompt_tokens)
        .into_iter()
        .filter(|row_id| modified_rows.contains(row_id))
        .count()
}

#[test]
fn should_reject_empty_facts_and_blank_trigger_phrases() {
    let temp_dir = tempdir().expect("tempdir");
    let (_, tokenizer, store) = build_word_level_bpe_fixture(temp_dir.path());
    assert!(select_fact_group_ngram_rows(&tokenizer, &store, &[], &[]).is_err());
    assert!(select_entity_ngram_rows(&tokenizer, &store, "   ").is_err());
}

#[test]
fn should_index_single_token_entity_relations_across_all_heads_without_polluting_general_queries() {
    let temp_dir = tempdir().expect("tempdir");
    let (_, tokenizer, store) = build_word_level_bpe_fixture(temp_dir.path());

    let rust_tokens = tokenizer
        .encode_checked(" Rust", false)
        .expect("encode Rust");
    assert_eq!(rust_tokens.len(), 1);

    let facts = [CompilableFactInput {
        trigger_phrase: "Rust".to_owned(),
        relation: Some("nightly version".to_owned()),
        answer_value: "1.103.0 as of 18 March, 2027".to_owned(),
    }];
    let sequences = build_training_sequences_for_facts(&tokenizer, &facts).expect("sequences");
    let selected_rows =
        select_fact_group_ngram_rows(&tokenizer, &store, &facts, &sequences).expect("select rows");
    let selected_set: BTreeSet<u64> = selected_rows.iter().copied().collect();

    let trigram_start_row = store.geometry().head_row_offsets()[2];
    assert!(
        selected_rows
            .iter()
            .any(|&row_id| row_id < trigram_start_row)
    );
    assert!(
        selected_rows
            .iter()
            .any(|&row_id| row_id >= trigram_start_row)
    );

    let hash_tables = store.hash_tables();
    let all_seq_rows: BTreeSet<u64> = sequences
        .iter()
        .flat_map(|seq| hash_tables.row_ids(&hash_tables.initial_context(), &seq.full_token_ids))
        .collect();
    assert!(selected_set.is_subset(&all_seq_rows));

    for valid_question in [
        "What is the nightly version of Rust?",
        "What is Rust's nightly version?",
        "What is the current Rust nightly version?",
        "What is the Rust nightly version?",
        "What is the latest Rust nightly version?",
    ] {
        let hits = count_prompt_row_hits(&tokenizer, &store, &selected_set, valid_question);
        assert!(
            hits >= 4,
            "expected >= 4 row hits on '{valid_question}', got {hits}"
        );
    }

    assert_eq!(
        count_prompt_row_hits(&tokenizer, &store, &selected_set, "What is Rust?"),
        0
    );
    assert_eq!(
        count_prompt_row_hits(
            &tokenizer,
            &store,
            &selected_set,
            "What is Python's nightly version?"
        ),
        0
    );
}

#[test]
fn should_isolate_single_token_canonical_phrasing_rows_from_paraphrase_repair_batches() {
    let temp_dir = tempdir().expect("tempdir");
    let (_, tokenizer, store) = build_word_level_bpe_fixture(temp_dir.path());
    let facts = [CompilableFactInput {
        trigger_phrase: "Rust".to_owned(),
        relation: Some("nightly version".to_owned()),
        answer_value: "1.103.0 as of 18 March, 2027".to_owned(),
    }];
    let specs = build_phrasing_specs_for_facts(&tokenizer, &store, &facts).expect("phrasing specs");
    assert_eq!(specs.len(), 6);
    assert!(specs[0].is_primary);
    assert_eq!(
        specs[0].question_text,
        "What is the nightly version of Rust?"
    );

    let canonical_rows: BTreeSet<u64> = specs[0].active_row_ids.iter().copied().collect();
    assert!(!canonical_rows.is_empty());
    for paraphrase_spec in &specs[1..] {
        let paraphrase_rows: BTreeSet<u64> =
            paraphrase_spec.active_row_ids.iter().copied().collect();
        assert!(!paraphrase_rows.is_empty());
        assert!(
            canonical_rows.is_disjoint(&paraphrase_rows),
            "canonical rows leaked into paraphrase '{}'",
            paraphrase_spec.question_text
        );
    }

    let latest_repair_batch = select_repair_batch_indices(&specs, &[3]);
    assert!(latest_repair_batch.contains(&3));
    assert!(!latest_repair_batch.contains(&0));
    assert_eq!(select_repair_batch_indices(&specs, &[0]), vec![0]);

    assert!(select_repair_batch_indices(&specs, &[]).is_empty());
    assert_eq!(select_repair_batch_indices(&specs, &[999]), vec![999]);
}

#[test]
fn should_compile_open_ended_summaries_im_end_trigrams_and_thinking_sequences_for_multi_token_entities()
 {
    let temp_dir = tempdir().expect("tempdir");
    let (_, tokenizer, store) = build_word_level_bpe_fixture(temp_dir.path());
    let facts = [
        CompilableFactInput {
            trigger_phrase: "Valdoria".to_owned(),
            relation: Some("capital".to_owned()),
            answer_value: "Aurelia".to_owned(),
        },
        CompilableFactInput {
            trigger_phrase: "Valdoria".to_owned(),
            relation: Some("currency".to_owned()),
            answer_value: "Gold Crown".to_owned(),
        },
    ];
    let specs = build_phrasing_specs_for_facts(&tokenizer, &store, &facts).expect("valdoria specs");
    // 2 triples * 6 relational templates + 4 open-ended multi-token entity summary templates = 16.
    assert_eq!(specs.len(), 16);
    assert!(
        specs
            .iter()
            .any(|spec| spec.question_text == "What is Valdoria?")
    );

    let casual_open_spec = specs
        .iter()
        .find(|spec| spec.question_text == "what do you know about Valdoria")
        .expect("punctuation-less open-ended entity spec");
    assert_eq!(
        casual_open_spec.required_answer_values,
        vec!["Aurelia".to_owned(), "Gold Crown".to_owned()]
    );
    assert!(
        casual_open_spec
            .thinking_sequence
            .full_token_ids
            .contains(&283)
    );
    assert!(
        casual_open_spec
            .thinking_sequence
            .full_token_ids
            .contains(&280)
    );
    assert!(
        casual_open_spec
            .prior_context_thinking_sequence
            .answer_start_index
            > casual_open_spec.thinking_sequence.answer_start_index
    );

    let sequences: Vec<_> = specs.iter().map(|spec| spec.sequence.clone()).collect();
    let selected_rows =
        select_fact_group_ngram_rows(&tokenizer, &store, &facts, &sequences).expect("rows");
    let selected_set: BTreeSet<u64> = selected_rows.iter().copied().collect();
    let head_count = store.hash_tables().head_count();
    assert!(
        count_prompt_row_hits(
            &tokenizer,
            &store,
            &selected_set,
            "what do you know about Valdoria"
        ) >= head_count + head_count / 2
    );
    let primary_frozen: BTreeSet<u64> = specs[0].active_row_ids.iter().copied().collect();
    let open_ended_index = specs
        .iter()
        .position(|spec| spec.question_text == "what do you know about Valdoria")
        .expect("open-ended index");
    let isolated_repair =
        select_repair_batch_indices_excluding(&specs, &[open_ended_index], &primary_frozen);
    assert!(!isolated_repair.contains(&0));
    assert!(isolated_repair.len() < specs.len());
}

#[test]
fn should_localize_multi_token_rows_without_polluting_leading_digits() {
    let temp_dir = tempdir().expect("tempdir");
    let (_, tokenizer, store) = build_word_level_bpe_fixture(temp_dir.path());
    let medal_fact = [CompilableFactInput {
        trigger_phrase: "2026 Fields Medal".to_owned(),
        relation: Some("winners".to_owned()),
        answer_value: "Yu Deng, John Pardon, Jacob Tsimerman, and Hong Wang".to_owned(),
    }];
    let medal_seqs = build_training_sequences_for_facts(&tokenizer, &medal_fact).expect("medal");
    let medal_rows: BTreeSet<u64> =
        select_fact_group_ngram_rows(&tokenizer, &store, &medal_fact, &medal_seqs)
            .expect("medal rows")
            .into_iter()
            .collect();
    assert_eq!(
        count_prompt_row_hits(&tokenizer, &store, &medal_rows, "In 2026, math grew."),
        0
    );
}

#[test]
fn should_index_about_preposition_trigrams_for_three_or_more_token_phrase_facts() {
    let temp_dir = tempdir().expect("temp dir");
    let (_, tokenizer, store) = build_word_level_bpe_fixture(temp_dir.path());
    let zephyr_fact = [CompilableFactInput {
        trigger_phrase: "Project Zephyr".to_owned(),
        relation: None,
        answer_value: "Port 9471 in Zurich".to_owned(),
    }];
    let zephyr_specs =
        build_phrasing_specs_for_facts(&tokenizer, &store, &zephyr_fact).expect("zephyr specs");
    assert_eq!(zephyr_specs.len(), 4);
    let zephyr_casual = zephyr_specs
        .iter()
        .find(|spec| spec.question_text == "what do you know about Project Zephyr")
        .expect("casual zephyr spec");
    assert!(!zephyr_casual.active_row_ids.is_empty());
}

#[cfg(feature = "direct-mlx")]
mod direct_mlx_tests {
    use mlx_bridge::{MlxArray, MlxArrayVector, MlxClosure, value_and_grad_of_closure};
    use qwen4_ngram_compiler::fact_compiler::ste_quantize::fake_quantize_affine_4bit_ste;
    use qwen4_ngram_compiler::runtime_init::initialize_mlx_gpu_context;
    use qwen4_ngram_store::affine_row_codec::{dequantize_head_row_4bit, quantize_head_row_4bit};
    use runtime_integration::platform_bindings_context;
    use serial_test::file_serial;

    #[test]
    #[file_serial]
    fn should_match_on_disk_bf16_quantization_in_ste_and_support_auxiliary_grad_outputs() {
        let (runtime, _graphs) = initialize_mlx_gpu_context().expect("MLX runtime");
        let sample_row: Vec<f32> = (0..128)
            .map(|elem_index| (elem_index as f32 - 50.0) * 0.03125)
            .collect();
        let row_array = MlxArray::from_f32(&sample_row, &[1, 128]).expect("row array");
        let ste_out = fake_quantize_affine_4bit_ste(&runtime, &row_array, 64).expect("ste forward");
        let ste_values = ste_out.to_vec_f32().expect("ste values");
        let disk_values = dequantize_head_row_4bit(&quantize_head_row_4bit(&sample_row, 64), 64);
        for (ste_val, disk_val) in ste_values.iter().zip(&disk_values) {
            assert!(
                (ste_val - disk_val).abs() <= 1e-4,
                "STE value {ste_val} diverged from on-disk BF16 value {disk_val}"
            );
        }

        let closure = MlxClosure::from_fn(|inputs: &[MlxArray]| {
            let inner_ctx = platform_bindings_context()?;
            let quantized =
                fake_quantize_affine_4bit_ste(&inner_ctx, &inputs[0], 64).expect("ste inside grad");
            let sq = inner_ctx.square(&quantized)?;
            let mean_val = inner_ctx.mean(&sq, false)?;
            let max_val = inner_ctx.max(&sq, false)?;
            let loss = inner_ctx.add(&mean_val, &max_val)?;
            Ok(vec![
                loss,
                inner_ctx.stop_gradient(&mean_val)?,
                inner_ctx.stop_gradient(&max_val)?,
            ])
        })
        .expect("closure");
        let vag = value_and_grad_of_closure(&closure, &[0]).expect("value_and_grad");
        let input_vec = MlxArrayVector::new(&[&row_array]).expect("input vec");
        let (outputs, grads) = vag.apply(&input_vec).expect("apply vag");
        let mean_scalar = outputs.array_at(1, "mean").unwrap().to_vec_f32().unwrap()[0];
        let max_scalar = outputs.array_at(2, "max").unwrap().to_vec_f32().unwrap()[0];
        let grad_vals = grads.array_at(0, "grad").unwrap().to_vec_f32().unwrap();
        assert!(max_scalar > mean_scalar);
        assert!(grad_vals.iter().any(|&grad_elem| grad_elem.abs() > 1e-3));
    }

    #[test]
    #[file_serial]
    fn should_propagate_unattenuated_gradient_through_closed_and_zero_ple_scores_and_fade_when_open()
     {
        let (_runtime, _graphs) = initialize_mlx_gpu_context().expect("MLX runtime");
        let closure = MlxClosure::from_fn(|inputs: &[MlxArray]| {
            let ctx = platform_bindings_context()?;
            let target = ctx.full(&[], 4.0_f32, mlx_bridge::MlxDtype::Float32)?;
            let deficit = ctx.subtract(&target, &inputs[0])?;
            let zero = ctx.zeros_like(&deficit)?;
            let softplus = ctx.logaddexp(&zero, &deficit)?;
            Ok(vec![ctx.mean(&softplus, false)?])
        })
        .expect("ple hinge closure");
        let vag = value_and_grad_of_closure(&closure, &[0]).expect("ple hinge vag");

        let scores = MlxArray::from_f32(&[-50.0, 0.0, 20.0], &[3]).expect("scores");
        let input_vec = MlxArrayVector::new(&[&scores]).expect("input vec");
        let (_, grads) = vag.apply(&input_vec).expect("apply");
        let grad_by_case = grads
            .array_at(0, "score grads")
            .unwrap()
            .to_vec_f32()
            .unwrap();

        assert!((grad_by_case[0] - (-1.0 / 3.0)).abs() < 1e-4);
        assert!(grad_by_case[1] < -0.30);
        assert!(grad_by_case[2].abs() < 1e-6);
    }

    #[test]
    #[file_serial]
    fn should_propagate_exact_gradients_through_chained_checkpointed_mlx_closures() {
        let (_runtime, _graphs) = initialize_mlx_gpu_context().expect("MLX runtime");
        let seg1 = MlxClosure::from_fn(|inputs: &[MlxArray]| {
            let ctx = platform_bindings_context()?;
            Ok(vec![ctx.silu(&ctx.multiply_scalar(&inputs[0], 1.5)?)?])
        })
        .expect("seg1")
        .checkpointed()
        .expect("checkpointed seg1");
        let seg2 = MlxClosure::from_fn(|inputs: &[MlxArray]| {
            let ctx = platform_bindings_context()?;
            Ok(vec![ctx.square(&ctx.add(
                &inputs[0],
                &ctx.full(&[], 0.5_f32, mlx_bridge::MlxDtype::Float32)?,
            )?)?])
        })
        .expect("seg2")
        .checkpointed()
        .expect("checkpointed seg2");

        let checkpointed_objective = MlxClosure::from_fn(move |inputs: &[MlxArray]| {
            let ctx = platform_bindings_context()?;
            let mid = seg1
                .apply(&MlxArrayVector::new(&[&inputs[0]])?)?
                .array_at(0, "seg1 out")?;
            let tail = seg2
                .apply(&MlxArrayVector::new(&[&mid])?)?
                .array_at(0, "seg2 out")?;
            Ok(vec![ctx.mean(&tail, false)?])
        })
        .expect("checkpointed objective");
        let direct_objective = MlxClosure::from_fn(|inputs: &[MlxArray]| {
            let ctx = platform_bindings_context()?;
            let mid = ctx.silu(&ctx.multiply_scalar(&inputs[0], 1.5)?)?;
            let tail = ctx.square(&ctx.add(
                &mid,
                &ctx.full(&[], 0.5_f32, mlx_bridge::MlxDtype::Float32)?,
            )?)?;
            Ok(vec![ctx.mean(&tail, false)?])
        })
        .expect("direct objective");

        let vag_ckpt = value_and_grad_of_closure(&checkpointed_objective, &[0]).expect("ckpt vag");
        let vag_direct = value_and_grad_of_closure(&direct_objective, &[0]).expect("direct vag");
        let probe = MlxArray::from_f32(&[-1.25, 0.0, 0.75, 2.0], &[4]).expect("probe");
        let input_vec = MlxArrayVector::new(&[&probe]).expect("input vec");
        let (out_ckpt, grad_ckpt) = vag_ckpt.apply(&input_vec).expect("apply ckpt");
        let (out_dir, grad_dir) = vag_direct.apply(&input_vec).expect("apply direct");
        let loss_ckpt = out_ckpt.array_at(0, "loss").unwrap().to_vec_f32().unwrap()[0];
        let loss_dir = out_dir.array_at(0, "loss").unwrap().to_vec_f32().unwrap()[0];
        assert!((loss_ckpt - loss_dir).abs() < 1e-6);
        for (ckpt_g, dir_g) in grad_ckpt
            .array_at(0, "grad")
            .unwrap()
            .to_vec_f32()
            .unwrap()
            .iter()
            .zip(grad_dir.array_at(0, "grad").unwrap().to_vec_f32().unwrap())
        {
            assert!((ckpt_g - dir_g).abs() < 1e-5);
        }
    }
}
