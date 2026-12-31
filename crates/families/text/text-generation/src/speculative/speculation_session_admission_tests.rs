//! Unit tests for speculative session admission.

use super::speculation_session_admission::{
    SpeculationSessionRequestProperties, VerificationTokenChoice, drafting_survives_prompt_restore,
    should_admit_speculation_for_session, verification_token_choice_for_strategy,
};

fn plain_greedy_request() -> SpeculationSessionRequestProperties {
    SpeculationSessionRequestProperties {
        sampling_strategy: Some(VerificationTokenChoice::HighestLogit),
        structured_generation_is_active: false,
        forced_thinking_transition_is_pending: false,
        visual_embeddings_are_active: false,
        repetition_penalty_is_active: false,
    }
}

#[test]
fn should_admit_a_plain_greedy_session() {
    assert!(should_admit_speculation_for_session(&plain_greedy_request()));
}

#[test]
fn should_admit_sampled_structured_penalized_and_post_prefill_visual_sessions() {
    let mut sampled = plain_greedy_request();
    sampled.sampling_strategy = Some(VerificationTokenChoice::TopKTopP {
        temperature_thousandths: 700,
        top_k: 40,
        top_p_thousandths: 950,
    });
    assert!(should_admit_speculation_for_session(&sampled));

    let mut sampled_with_penalty = sampled.clone();
    sampled_with_penalty.repetition_penalty_is_active = true;
    assert!(should_admit_speculation_for_session(&sampled_with_penalty));

    let mut sampled_with_structured_generation = sampled.clone();
    sampled_with_structured_generation.structured_generation_is_active = true;
    assert!(should_admit_speculation_for_session(
        &sampled_with_structured_generation
    ));

    let mut visual_and_structured = sampled;
    visual_and_structured.visual_embeddings_are_active = true;
    visual_and_structured.structured_generation_is_active = true;
    visual_and_structured.repetition_penalty_is_active = true;
    assert!(should_admit_speculation_for_session(&visual_and_structured));
}

#[test]
fn should_reject_sessions_with_unreproducible_sampling_or_forced_thinking_transition() {
    let mut missing_strategy = plain_greedy_request();
    missing_strategy.sampling_strategy = None;
    assert!(!should_admit_speculation_for_session(&missing_strategy));

    let mut forced = plain_greedy_request();
    forced.forced_thinking_transition_is_pending = true;
    assert!(!should_admit_speculation_for_session(&forced));
}

#[test]
fn should_map_request_strategies_onto_verification_token_choices() {
    use crate::TextSamplingStrategy;

    assert_eq!(
        verification_token_choice_for_strategy(&TextSamplingStrategy::HighestLogit),
        Some(VerificationTokenChoice::HighestLogit)
    );

    assert_eq!(
        verification_token_choice_for_strategy(&TextSamplingStrategy::TopKTopP {
            temperature_thousandths: 700,
            top_k: 40,
            top_p_thousandths: 950,
            seed: None,
        }),
        Some(VerificationTokenChoice::TopKTopP {
            temperature_thousandths: 700,
            top_k: 40,
            top_p_thousandths: 950,
        })
    );
}

#[test]
fn should_keep_drafting_when_prefill_still_computes_a_prompt_suffix() {
    assert!(drafting_survives_prompt_restore(true, 4_096, 4_500));
    assert!(drafting_survives_prompt_restore(true, 0, 1));
}

#[test]
fn should_stop_drafting_when_the_whole_prompt_was_restored() {
    assert!(!drafting_survives_prompt_restore(true, 4_096, 4_096));
}

#[test]
fn should_not_start_drafting_for_a_session_that_was_never_admitted() {
    assert!(!drafting_survives_prompt_restore(false, 0, 4_096));
}
