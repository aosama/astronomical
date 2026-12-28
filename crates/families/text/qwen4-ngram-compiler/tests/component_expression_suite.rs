//! Component tests for the model-generated expression suite spec builder (issue #3599 Option A):
//! role assignment, template-primary ordering, per-fact canonical replies, and backward-compatible
//! template-only construction. CPU-only fixture checkpoint — no GPU, no serialization needed.

mod common;
use common::build_word_level_bpe_fixture;
use ngram_database_contract::PhrasingSuiteRole;
use qwen4_ngram_compiler::expression_generation::GeneratedExpression;
use qwen4_ngram_compiler::target_rows::{
    CompilableFactInput, build_phrasing_specs_for_facts,
    build_phrasing_specs_with_generated_expressions,
};
use tempfile::tempdir;

fn rust_fact() -> CompilableFactInput {
    CompilableFactInput {
        trigger_phrase: "Rust".to_owned(),
        relation: Some("nightly version".to_owned()),
        answer_value: "1.103.0 as of 18 March, 2027".to_owned(),
    }
}

fn valdoria_fact() -> CompilableFactInput {
    CompilableFactInput {
        trigger_phrase: "Valdoria".to_owned(),
        relation: Some("capital".to_owned()),
        answer_value: "Aurelia".to_owned(),
    }
}

fn sample_generated_expressions() -> Vec<GeneratedExpression> {
    vec![
        GeneratedExpression {
            question_text: "Could you share the Rust nightly number?".to_owned(),
            role: PhrasingSuiteRole::GeneratedSupervised,
            source_fact_index: 0,
        },
        GeneratedExpression {
            question_text: "What is Rust's nightly version?".to_owned(),
            role: PhrasingSuiteRole::GeneratedHeldOut,
            source_fact_index: 0,
        },
        GeneratedExpression {
            question_text: "What is Valdoria's capital city?".to_owned(),
            role: PhrasingSuiteRole::GeneratedHeldOut,
            source_fact_index: 1,
        },
    ]
}

#[test]
fn should_build_specs_with_template_and_generated_roles_in_order() {
    let temp_dir = tempdir().expect("tempdir");
    let (_config, tokenizer, store) = build_word_level_bpe_fixture(temp_dir.path());
    let facts = [rust_fact(), valdoria_fact()];
    let generated = sample_generated_expressions();

    let template_only =
        build_phrasing_specs_for_facts(&tokenizer, &store, &facts).expect("template specs");
    let with_generated =
        build_phrasing_specs_with_generated_expressions(&tokenizer, &store, &facts, &generated)
            .expect("generated specs");

    assert_eq!(
        with_generated.len(),
        template_only.len() + generated.len(),
        "generated expressions append after the full template suite"
    );
    assert_eq!(
        with_generated[..template_only.len()]
            .iter()
            .map(|spec| &spec.question_text)
            .collect::<Vec<_>>(),
        template_only
            .iter()
            .map(|spec| &spec.question_text)
            .collect::<Vec<_>>(),
        "templates keep their original order and content"
    );
    let generated_specs = &with_generated[template_only.len()..];
    assert_eq!(
        generated_specs
            .iter()
            .map(|spec| spec.suite_role)
            .collect::<Vec<_>>(),
        vec![
            PhrasingSuiteRole::GeneratedSupervised,
            PhrasingSuiteRole::GeneratedHeldOut,
            PhrasingSuiteRole::GeneratedHeldOut,
        ]
    );
    assert!(
        template_only
            .iter()
            .all(|spec| spec.suite_role == PhrasingSuiteRole::Template),
        "every template spec carries the Template role"
    );
}

#[test]
fn should_keep_first_template_as_primary_teacher_with_generated_expressions() {
    let temp_dir = tempdir().expect("tempdir");
    let (_config, tokenizer, store) = build_word_level_bpe_fixture(temp_dir.path());
    let facts = [rust_fact()];
    let generated = sample_generated_expressions();

    let specs =
        build_phrasing_specs_with_generated_expressions(&tokenizer, &store, &facts, &generated)
            .expect("specs");

    assert!(
        specs[0].is_primary,
        "the first template remains the Stage-1 teacher"
    );
    assert_eq!(specs[0].suite_role, PhrasingSuiteRole::Template);
    assert!(
        specs[1..].iter().all(|spec| !spec.is_primary),
        "no generated expression may claim the primary teacher role"
    );
    assert!(
        specs[0]
            .question_text
            .starts_with("What is the nightly version of Rust?"),
        "the primary question is the canonical relation template, got '{}'",
        specs[0].question_text
    );
}

#[test]
fn should_map_generated_expressions_to_their_source_facts_canonical_reply() {
    let temp_dir = tempdir().expect("tempdir");
    let (_config, tokenizer, store) = build_word_level_bpe_fixture(temp_dir.path());
    let facts = [rust_fact(), valdoria_fact()];
    let generated = sample_generated_expressions();

    let specs =
        build_phrasing_specs_with_generated_expressions(&tokenizer, &store, &facts, &generated)
            .expect("specs");
    let template_count = specs.len() - generated.len();
    let rust_generated = &specs[template_count];
    let valdoria_generated = &specs[template_count + 2];

    assert_eq!(
        rust_generated.expected_reply,
        "The nightly version of Rust is 1.103.0 as of 18 March, 2027."
    );
    assert_eq!(
        rust_generated.required_answer_values,
        vec!["1.103.0 as of 18 March, 2027".to_owned()]
    );
    assert_eq!(
        valdoria_generated.expected_reply,
        "The capital of Valdoria is Aurelia."
    );
    assert_eq!(
        valdoria_generated.required_answer_values,
        vec!["Aurelia".to_owned()]
    );
}

#[test]
fn should_skip_generated_expressions_with_stale_fact_index() {
    let temp_dir = tempdir().expect("tempdir");
    let (_config, tokenizer, store) = build_word_level_bpe_fixture(temp_dir.path());
    let facts = [rust_fact(), valdoria_fact()];
    let mut generated = sample_generated_expressions();
    generated.push(GeneratedExpression {
        question_text: "What is the stale fact's answer?".to_owned(),
        role: PhrasingSuiteRole::GeneratedHeldOut,
        source_fact_index: 99,
    });

    let specs =
        build_phrasing_specs_with_generated_expressions(&tokenizer, &store, &facts, &generated)
            .expect("specs");
    let template_only =
        build_phrasing_specs_for_facts(&tokenizer, &store, &facts).expect("template specs");

    assert_eq!(
        specs.len(),
        template_only.len() + generated.len() - 1,
        "the stale-index expression is skipped instead of panicking"
    );
}

#[test]
fn should_build_identical_specs_without_generated_expressions() {
    let temp_dir = tempdir().expect("tempdir");
    let (_config, tokenizer, store) = build_word_level_bpe_fixture(temp_dir.path());
    let facts = [rust_fact(), valdoria_fact()];

    let wrapper = build_phrasing_specs_for_facts(&tokenizer, &store, &facts).expect("wrapper");
    let direct = build_phrasing_specs_with_generated_expressions(&tokenizer, &store, &facts, &[])
        .expect("direct");

    assert_eq!(wrapper.len(), direct.len());
    for (wrapped, plain) in wrapper.iter().zip(&direct) {
        assert_eq!(wrapped.question_text, plain.question_text);
        assert_eq!(wrapped.expected_reply, plain.expected_reply);
        assert_eq!(wrapped.suite_role, plain.suite_role);
        assert_eq!(wrapped.is_primary, plain.is_primary);
        assert_eq!(
            wrapped.sequence.full_token_ids,
            plain.sequence.full_token_ids
        );
        assert_eq!(wrapped.active_row_ids, plain.active_row_ids);
    }
}
