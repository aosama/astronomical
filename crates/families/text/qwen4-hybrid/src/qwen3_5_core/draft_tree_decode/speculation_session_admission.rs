//! Thin re-export of `text_generation::speculative::speculation_session_admission`.

pub use text_generation::speculative::speculation_session_admission::{
    SpeculationSessionRequestProperties, VerificationTokenChoice, drafting_survives_prompt_restore,
    should_admit_speculation_for_session, verification_token_choice_for_strategy,
};
