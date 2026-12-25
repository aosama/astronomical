//! Pure-Rust 4-Check Knowledge Pack verification planner, evaluator, and
//! human-readable scorecard renderer (`#3516` / `#3518`).
//!
//! Shared between the offline `model-sql verify` CLI and `astronomicald`'s
//! live Observatory verification REST endpoints so both run the exact same
//! Direct Recall, Conversational Paraphrase, Multi-Hop / Boundary, and
//! Zero-Ripple Canary checks.

pub mod verification_planner;
pub mod verification_renderer;
pub mod verification_types;

#[cfg(test)]
mod verification_tests;

pub use verification_planner::{
    assemble_verification_report, build_verification_plan, evaluate_verification_check,
};
pub use verification_renderer::render_verification_report;
pub use verification_types::{
    KnowledgeVerificationReport, VerificationCheckCase, VerificationCheckKind,
    VerificationCheckResult, VerificationRequest,
};
