//! Thin re-export of `text_generation::speculative::sequential_constrained_verification`.

pub use text_generation::speculative::sequential_constrained_verification::{
    SequentialLogitConstraints, apply_host_logit_bias, apply_host_repetition_penalty,
    matched_path_step_confidences, pick_host_token_from_logits, resolve_verified_kept_chain,
};
