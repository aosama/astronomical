//! Sample-time token masking for extra-body structured generation.
//!
//! OpenAI `response_format` may degrade to a prompt. Extra-body constraints
//! must mask illegal logits or the request must fail before generation.

mod json_prefix;
mod regex_mask;
mod token_constraint;
#[cfg(test)]
mod token_constraint_tests;

pub use token_constraint::{StructuredTokenConstraint, normalize_token_piece};
