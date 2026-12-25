//! Executes the automated 4-Check Knowledge Pack verification suite against a
//! single loaded Qwen 4 MoE checkpoint (`#3516` / `#3518`).

use std::path::Path;

use crate::dml::{PromptFraming, SelectRequest};
use crate::error::ModelSqlError;
use crate::patch::{ExecutionMode, ModelPatchStore};
use crate::verification::{
    KnowledgeVerificationReport, VerificationCheckCase, VerificationCheckResult,
    VerificationRequest, assemble_verification_report, build_verification_plan,
    evaluate_verification_check,
};

use super::explain_executor::load_qwen4_for_explain;
use super::patch_executor::execute_qwen4_select_on_loaded;

/// Loads `model_directory` once and runs the 4-Check Knowledge Pack scorecard
/// for `patch_path`.
pub fn execute_qwen4_verification(
    model_directory: &Path,
    patch_path: &Path,
    request: &VerificationRequest,
) -> Result<KnowledgeVerificationReport, ModelSqlError> {
    let store = ModelPatchStore::load(patch_path)?;
    if store.records.is_empty() {
        return Err(ModelSqlError::InvalidQuery {
            detail: format!(
                "Knowledge Pack {} contains 0 entries to verify",
                patch_path.display()
            ),
        });
    }
    let cases = build_verification_plan(&store, request.focus_record_id);
    let (model, tokenizer, architecture, model_name) =
        load_qwen4_for_explain(model_directory, request.memory_limit_binary_gb)?;
    let mut results = Vec::with_capacity(cases.len());
    for case in cases {
        let outcome = run_single_verification_case(
            &model,
            &tokenizer,
            architecture,
            &model_name,
            patch_path,
            request,
            case,
        )?;
        results.push(outcome);
    }
    Ok(assemble_verification_report(model_name, results))
}

#[allow(clippy::too_many_arguments)]
fn run_single_verification_case(
    model: &qwen35::qwen3_5_text::Qwen3_5TextModel,
    tokenizer: &qwen35::Qwen3_5Tokenizer,
    architecture: qwen35::qwen3_5_core::configuration::Qwen4ExpArchitecture,
    model_name: &str,
    patch_path: &Path,
    request: &VerificationRequest,
    case: VerificationCheckCase,
) -> Result<VerificationCheckResult, ModelSqlError> {
    let baseline_answer = if case.collect_unpatched_baseline {
        let base_req = SelectRequest {
            prompt: case.prompt.clone(),
            mode: ExecutionMode::Base,
            framing: PromptFraming::ConversationalChat,
            top_k_tokens: 3,
            generate_tokens: request.generate_tokens,
            memory_limit_binary_gb: request.memory_limit_binary_gb,
        };
        let base_report = execute_qwen4_select_on_loaded(
            model,
            tokenizer,
            architecture,
            model_name,
            None,
            &base_req,
        )?;
        Some(base_report.generated_continuation)
    } else {
        None
    };

    let patched_req = SelectRequest {
        prompt: case.prompt.clone(),
        mode: ExecutionMode::Unified,
        framing: PromptFraming::ConversationalChat,
        top_k_tokens: 3,
        generate_tokens: request.generate_tokens,
        memory_limit_binary_gb: request.memory_limit_binary_gb,
    };
    let patched_report = execute_qwen4_select_on_loaded(
        model,
        tokenizer,
        architecture,
        model_name,
        Some(patch_path),
        &patched_req,
    )?;
    let top1_prob = patched_report
        .top_predictions
        .first()
        .map_or(0.0, |top| top.probability);
    let reflex_perturbation: f32 = patched_report
        .triggered_way1_experts
        .iter()
        .map(|trigger| trigger.gate_strength)
        .sum();
    Ok(evaluate_verification_check(
        case,
        baseline_answer,
        patched_report.generated_continuation,
        top1_prob,
        reflex_perturbation,
    ))
}
