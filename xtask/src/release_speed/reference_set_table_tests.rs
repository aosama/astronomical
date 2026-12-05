use super::reference_set_table;
use crate::measure_speed::reference_set::parse_reference_set;

const REFERENCE_SET_TEXT: &str = r#"{"memory_ladder_gb": [8, 16, 24], "models": [
    {"model_id": "Small", "smallest_memory_limit_gb": 8, "why": "fits everywhere"},
    {"model_id": "Ladder", "smallest_memory_limit_gb": 8, "why": "the ladder"},
    {"model_id": "Large", "smallest_memory_limit_gb": 16, "why": "streams throughout",
     "why_not_under_less": "too slow under less"}
]}"#;

/// Small needs 6 GB, Ladder exactly 16 GB, Large more than any limit.
const CATALOG_TEXT: &str = r#"{"entries": [
    {"huggingface_id": "publisher/Small", "approximate_size_bytes": 5368709120, "approximate_memory_bytes": 6442450944},
    {"huggingface_id": "publisher/Ladder", "approximate_size_bytes": 16106127360, "approximate_memory_bytes": 17179869184},
    {"huggingface_id": "publisher/Large", "approximate_size_bytes": 113273816235, "approximate_memory_bytes": 113273816235}
]}"#;

#[test]
fn should_stop_each_model_at_the_first_limit_that_holds_it_whole() {
    let reference_set = parse_reference_set(REFERENCE_SET_TEXT).expect("a valid set");

    let table_text = reference_set_table(&reference_set, CATALOG_TEXT).expect("a table");

    let table_lines: Vec<&str> = table_text.lines().collect();
    assert_eq!(
        table_lines[0],
        "| Model | Size on Disk | 8 GB | 16 GB | 24 GB |"
    );
    assert_eq!(table_lines[1], "|---|---:|:-:|:-:|:-:|");
    assert_eq!(
        table_lines[2], "| Small | 5.0 GB | ✓ | same as 8 GB | same as 8 GB |",
        "whole in memory under the first limit"
    );
    assert_eq!(
        table_lines[3], "| Ladder | 15.0 GB | ✓ | ✓ | same as 16 GB |",
        "a model that needs exactly a limit is whole under it"
    );
    assert_eq!(
        table_lines[4], "| Large | 105.5 GB |  | ✓ | ✓ |",
        "never whole in memory, and not reported under its smallest limit"
    );
    assert!(
        table_lines[6].starts_with("3 models, 5 cases."),
        "{table_text}"
    );
    assert!(!table_text.contains("No memory limit"), "{table_text}");
}

#[test]
fn should_refuse_a_reference_model_the_catalog_does_not_size() {
    let reference_set = parse_reference_set(REFERENCE_SET_TEXT).expect("a valid set");

    for incomplete_catalog_text in [
        r#"{"entries": [{"huggingface_id": "publisher/Small", "approximate_size_bytes": 5, "approximate_memory_bytes": 6}]}"#,
        r#"{"entries": [{"huggingface_id": "publisher/Small", "approximate_size_bytes": 5}]}"#,
        "not json",
    ] {
        let refusal = reference_set_table(&reference_set, incomplete_catalog_text)
            .expect_err("a model without a size");
        assert!(refusal.contains("no size on disk and memory"), "{refusal}");
    }
}

#[test]
fn should_print_the_shipped_reference_set_with_every_model_sized_by_the_shipped_catalog() {
    let repository_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let reference_set = crate::measure_speed::reference_set::load_reference_set(&repository_root)
        .expect("the shipped set reads");
    let catalog_text =
        std::fs::read_to_string(repository_root.join(crate::measure_speed::CATALOG_PATH))
            .expect("the shipped catalog reads");

    let table_text = reference_set_table(&reference_set, &catalog_text).expect("a table");

    assert!(
        table_text.contains("| Qwen3.8-Flash-Next-4bit-mtp | 105.5 GB |  |  | ✓ | ✓ |"),
        "{table_text}"
    );
}
