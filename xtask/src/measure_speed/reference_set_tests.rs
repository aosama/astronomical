use super::{ReferenceCase, load_reference_set, parse_reference_set};

fn limits_of(reference_cases: &[ReferenceCase], model_id: &str) -> Vec<Option<u64>> {
    reference_cases
        .iter()
        .filter(|reference_case| reference_case.model_id == model_id)
        .map(|reference_case| reference_case.maximum_mlx_memory_gb)
        .collect()
}

#[test]
fn should_read_a_case_for_each_rung_from_a_models_smallest_limit_up() {
    let reference_set = parse_reference_set(
        r#"{"memory_ladder_gb": [8, 16, 24], "models": [
            {"model_id": "Model-A", "smallest_memory_limit_gb": 8, "long_prompt_tokens": 2000, "why": "streams"},
            {"model_id": "Model-B", "smallest_memory_limit_gb": 16, "why": "large",
             "why_not_under_less": "too slow under less"},
            {"model_id": "Model-C", "smallest_memory_limit_gb": 24, "why": "larger",
             "why_not_under_less": "too slow under less"}
        ]}"#,
    )
    .expect("a valid set");

    assert_eq!(reference_set.memory_ladder_gb, vec![8, 16, 24]);
    assert_eq!(
        limits_of(&reference_set.cases, "Model-A"),
        vec![Some(8), Some(16), Some(24)]
    );
    assert_eq!(
        limits_of(&reference_set.cases, "Model-B"),
        vec![Some(16), Some(24)]
    );
    assert_eq!(limits_of(&reference_set.cases, "Model-C"), vec![Some(24)]);
    assert_eq!(
        reference_set.cases[0],
        ReferenceCase {
            model_id: "Model-A".to_owned(),
            maximum_mlx_memory_gb: Some(8),
            long_prompt_tokens: Some(2_000),
            why: "streams".to_owned(),
        }
    );
}

#[test]
fn should_refuse_a_set_that_would_leave_a_reader_guessing() {
    let invalid_sets = [
        ("no models", r#"{"memory_ladder_gb": [8], "models": []}"#),
        (
            "an empty ladder",
            r#"{"memory_ladder_gb": [], "models": [
                {"model_id": "Model-A", "smallest_memory_limit_gb": 8, "why": "a"}
            ]}"#,
        ),
        (
            "a ladder out of order",
            r#"{"memory_ladder_gb": [16, 8], "models": [
                {"model_id": "Model-A", "smallest_memory_limit_gb": 16, "why": "a"}
            ]}"#,
        ),
        (
            "a ladder with a limit twice",
            r#"{"memory_ladder_gb": [8, 8], "models": [
                {"model_id": "Model-A", "smallest_memory_limit_gb": 8, "why": "a"}
            ]}"#,
        ),
        (
            "a model twice",
            r#"{"memory_ladder_gb": [8], "models": [
                {"model_id": "Model-A", "smallest_memory_limit_gb": 8, "why": "a"},
                {"model_id": "Model-A", "smallest_memory_limit_gb": 8, "why": "b"}
            ]}"#,
        ),
        (
            "a smallest limit off the ladder",
            r#"{"memory_ladder_gb": [8, 16], "models": [
                {"model_id": "Model-A", "smallest_memory_limit_gb": 12, "why": "a", "why_not_under_less": "b"}
            ]}"#,
        ),
        (
            "a left-out smaller limit with no reason",
            r#"{"memory_ladder_gb": [8, 16], "models": [
                {"model_id": "Model-A", "smallest_memory_limit_gb": 16, "why": "a"}
            ]}"#,
        ),
        (
            "a left-out smaller limit with a blank reason",
            r#"{"memory_ladder_gb": [8, 16], "models": [
                {"model_id": "Model-A", "smallest_memory_limit_gb": 16, "why": "a", "why_not_under_less": "  "}
            ]}"#,
        ),
        (
            "a reason for leaving out a smaller limit when none is left out",
            r#"{"memory_ladder_gb": [8, 16], "models": [
                {"model_id": "Model-A", "smallest_memory_limit_gb": 8, "why": "a", "why_not_under_less": "b"}
            ]}"#,
        ),
        (
            "the Mac's own memory as a case",
            r#"{"memory_ladder_gb": [8], "models": [
                {"model_id": "Model-A", "smallest_memory_limit_gb": 8, "why": "a", "with_this_macs_own_memory": true}
            ]}"#,
        ),
        (
            "a model without its why",
            r#"{"memory_ladder_gb": [8], "models": [
                {"model_id": "Model-A", "smallest_memory_limit_gb": 8}
            ]}"#,
        ),
    ];

    for (what_is_wrong, invalid_text) in invalid_sets {
        assert!(
            parse_reference_set(invalid_text).is_err(),
            "should refuse {what_is_wrong}"
        );
    }
}

#[test]
fn should_read_the_shipped_reference_set_with_a_ladder_that_ends_at_32_gb() {
    let repository_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");

    let reference_set = load_reference_set(&repository_root).expect("the shipped set reads");

    assert_eq!(reference_set.memory_ladder_gb, vec![8, 16, 24, 32]);
    for reference_case in &reference_set.cases {
        assert!(!reference_case.why.is_empty());
        assert!(
            reference_case.maximum_mlx_memory_gb.is_some(),
            "{}: no case runs with the Mac's own memory",
            reference_case.model_id
        );
    }
}

#[test]
fn should_start_the_larger_models_at_24_gb() {
    let repository_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let reference_cases = load_reference_set(&repository_root)
        .expect("the shipped set reads")
        .cases;

    for model_id in [
        "Qwen3.8-27B-MLX-4bit-vision-DFLASH2",
        "Ornith-1.5-122B-MLX-mixed-2bit-vision-DFLASH2",
        "Tiel-Coder-35B-A3B-oQ6e-vision-MTP",
        "Qwen3.8-Flash-Next-4bit-mtp",
    ] {
        assert_eq!(
            limits_of(&reference_cases, model_id),
            vec![Some(24), Some(32)],
            "{model_id}"
        );
    }
    assert_eq!(
        limits_of(
            &reference_cases,
            "Ornith-1.5-35B-A3B-OptiQ-4bit-vision-DFLASH2"
        ),
        vec![Some(8), Some(16), Some(24), Some(32)],
        "the home page's memory ladder"
    );
}

#[test]
fn should_measure_the_slow_reading_dense_cases_on_a_shorter_long_prompt() {
    let repository_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let reference_cases = load_reference_set(&repository_root)
        .expect("the shipped set reads")
        .cases;

    for reference_case in &reference_cases {
        let is_the_dense_model = reference_case.model_id.starts_with("Qwen3.8-27B");
        assert_eq!(
            reference_case.long_prompt_tokens,
            is_the_dense_model.then_some(1_000),
            "{}: only the dense 27B reads slowly enough to need a shorter prompt",
            reference_case.model_id
        );
    }
}
