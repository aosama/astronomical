use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::{DraftVocabularyOptions, collect_source_files, is_source_file, ranked_token_ids};

fn arguments(text: &[&str]) -> Vec<String> {
    text.iter().map(|argument| (*argument).to_owned()).collect()
}

#[test]
fn should_read_every_option() {
    let options = DraftVocabularyOptions::parse(&arguments(&[
        "--tokenizer",
        "tokenizer.json",
        "--corpus",
        "one",
        "--corpus",
        "two",
        "--rows",
        "16384",
        "--output",
        "ranked.json",
    ]))
    .expect("the options parse");
    assert_eq!(
        options,
        DraftVocabularyOptions {
            tokenizer_path: PathBuf::from("tokenizer.json"),
            corpus_directories: vec![PathBuf::from("one"), PathBuf::from("two")],
            row_count: 16_384,
            output_path: PathBuf::from("ranked.json"),
        }
    );
}

#[test]
fn should_default_to_32768_rows() {
    let options = DraftVocabularyOptions::parse(&arguments(&[
        "--tokenizer",
        "t.json",
        "--corpus",
        "c",
        "--output",
        "o.json",
    ]))
    .expect("the options parse");
    assert_eq!(options.row_count, 32_768);
}

#[test]
fn should_refuse_a_run_without_a_corpus() {
    let refusal =
        DraftVocabularyOptions::parse(&arguments(&["--tokenizer", "t.json", "--output", "o.json"]))
            .expect_err("a corpus is required");
    assert!(refusal.contains("--corpus"), "{refusal}");
}

#[test]
fn should_refuse_zero_rows_and_unknown_flags() {
    let zero_rows = DraftVocabularyOptions::parse(&arguments(&[
        "--tokenizer",
        "t.json",
        "--corpus",
        "c",
        "--rows",
        "0",
        "--output",
        "o.json",
    ]));
    assert!(zero_rows.is_err());
    let unknown_flag = DraftVocabularyOptions::parse(&arguments(&["--bogus"]));
    assert!(unknown_flag.is_err());
}

#[test]
fn should_rank_by_count_and_break_ties_toward_the_lower_id() {
    let token_counts = HashMap::from([(7, 3), (2, 9), (5, 3), (9, 1)]);
    assert_eq!(ranked_token_ids(&token_counts, 3), vec![2, 5, 7]);
}

#[test]
fn should_rank_every_token_when_asked_for_more_rows_than_exist() {
    let token_counts = HashMap::from([(1, 1), (2, 2)]);
    assert_eq!(ranked_token_ids(&token_counts, 10), vec![2, 1]);
}

#[test]
fn should_collect_source_files_and_pass_over_build_output_and_fixtures() {
    let corpus = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut source_files = Vec::new();
    collect_source_files(&corpus, &mut source_files);
    assert!(
        source_files
            .iter()
            .any(|path| path.ends_with("draft_vocabulary.rs"))
    );
    assert!(source_files.iter().all(|path| is_source_file(path)));
    assert!(
        source_files
            .iter()
            .all(|path| !path.components().any(|part| part.as_os_str() == "fixtures"))
    );
}

#[test]
fn should_not_count_a_text_file_as_source() {
    assert!(!is_source_file(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml")
    ));
}
