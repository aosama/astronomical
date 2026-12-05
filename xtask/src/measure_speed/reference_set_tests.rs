use super::{ReferenceCase, load_reference_set, parse_reference_set};

fn reference_case(maximum_mlx_memory_gb: Option<u64>) -> ReferenceCase {
    ReferenceCase {
        model_id: "Model-A".to_owned(),
        maximum_mlx_memory_gb,
        long_prompt_tokens: Some(2_000),
        why: "streams".to_owned(),
    }
}

fn limits_of(reference_cases: &[ReferenceCase], model_id: &str) -> Vec<Option<u64>> {
    reference_cases
        .iter()
        .filter(|reference_case| reference_case.model_id == model_id)
        .map(|reference_case| reference_case.maximum_mlx_memory_gb)
        .collect()
}

#[test]
fn should_read_a_case_for_each_listed_limit_then_the_macs_own_memory() {
    let reference_cases = parse_reference_set(
        r#"{"memory_ladder_gb": [8, 16], "models": [
            {"model_id": "Model-A", "memory_limits_gb": [16, 8], "with_this_macs_own_memory": true,
             "long_prompt_tokens": 2000, "why": "streams"}
        ]}"#,
    )
    .expect("a valid set");

    assert_eq!(
        reference_cases,
        vec![
            reference_case(Some(16)),
            reference_case(Some(8)),
            reference_case(None)
        ]
    );
}

#[test]
fn should_read_only_the_limits_a_model_lists_when_it_says_why_it_skips_the_rest() {
    let reference_cases = parse_reference_set(
        r#"{"memory_ladder_gb": [8, 16, 24], "models": [
            {"model_id": "Model-A", "memory_limits_gb": [24], "with_this_macs_own_memory": false,
             "why": "large", "why_no_other_limit": "too slow under less"},
            {"model_id": "Model-B", "memory_limits_gb": [], "with_this_macs_own_memory": true,
             "why": "small", "why_no_other_limit": "one case is enough"}
        ]}"#,
    )
    .expect("a valid set");

    assert_eq!(limits_of(&reference_cases, "Model-A"), vec![Some(24)]);
    assert_eq!(limits_of(&reference_cases, "Model-B"), vec![None]);
}

#[test]
fn should_refuse_a_set_that_would_leave_a_reader_guessing() {
    let invalid_sets = [
        ("no models", r#"{"memory_ladder_gb": [8], "models": []}"#),
        (
            "a model twice",
            r#"{"memory_ladder_gb": [8], "models": [
                {"model_id": "Model-A", "memory_limits_gb": [8], "with_this_macs_own_memory": true, "why": "a"},
                {"model_id": "Model-A", "memory_limits_gb": [8], "with_this_macs_own_memory": true, "why": "b"}
            ]}"#,
        ),
        (
            "a limit off the ladder",
            r#"{"memory_ladder_gb": [8, 16], "models": [
                {"model_id": "Model-A", "memory_limits_gb": [8, 12], "with_this_macs_own_memory": true,
                 "why": "a", "why_no_other_limit": "b"}
            ]}"#,
        ),
        (
            "a limit twice",
            r#"{"memory_ladder_gb": [8, 16], "models": [
                {"model_id": "Model-A", "memory_limits_gb": [8, 8], "with_this_macs_own_memory": true,
                 "why": "a", "why_no_other_limit": "b"}
            ]}"#,
        ),
        (
            "no memory at all",
            r#"{"memory_ladder_gb": [8], "models": [
                {"model_id": "Model-A", "memory_limits_gb": [], "with_this_macs_own_memory": false,
                 "why": "a", "why_no_other_limit": "b"}
            ]}"#,
        ),
        (
            "a skipped limit with no reason",
            r#"{"memory_ladder_gb": [8, 16], "models": [
                {"model_id": "Model-A", "memory_limits_gb": [16], "with_this_macs_own_memory": true, "why": "a"}
            ]}"#,
        ),
        (
            "a skipped limit with a blank reason",
            r#"{"memory_ladder_gb": [8], "models": [
                {"model_id": "Model-A", "memory_limits_gb": [8], "with_this_macs_own_memory": false,
                 "why": "a", "why_no_other_limit": "  "}
            ]}"#,
        ),
        (
            "a reason for skipping when nothing is skipped",
            r#"{"memory_ladder_gb": [8], "models": [
                {"model_id": "Model-A", "memory_limits_gb": [8], "with_this_macs_own_memory": true,
                 "why": "a", "why_no_other_limit": "b"}
            ]}"#,
        ),
        (
            "an unknown field",
            r#"{"memory_ladder_gb": [8], "models": [
                {"model_id": "Model-A", "memory_limits_gb": [8], "with_this_macs_own_memory": true,
                 "why": "a", "rounds": 9}
            ]}"#,
        ),
        (
            "a model without its why",
            r#"{"memory_ladder_gb": [8], "models": [
                {"model_id": "Model-A", "memory_limits_gb": [8], "with_this_macs_own_memory": true}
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
fn should_read_the_shipped_reference_set() {
    let repository_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");

    let reference_cases = load_reference_set(&repository_root).expect("the shipped set reads");

    assert!(
        reference_cases
            .iter()
            .all(|reference_case| !reference_case.why.is_empty())
    );
}

#[test]
fn should_report_the_models_too_slow_under_less_at_24_and_32_gb_only() {
    let repository_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let reference_cases = load_reference_set(&repository_root).expect("the shipped set reads");

    for model_id in [
        "Qwen3.8-27B-MLX-4bit-vision-DFLASH2",
        "Ornith-1.5-122B-MLX-mixed-2bit-vision-DFLASH2",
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
        vec![Some(8), Some(16), Some(24), Some(32), None],
        "the home page's memory ladder"
    );
}

#[test]
fn should_measure_the_slow_reading_dense_cases_on_a_shorter_long_prompt() {
    let repository_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let reference_cases = load_reference_set(&repository_root).expect("the shipped set reads");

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
