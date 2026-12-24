//! Qwen 4 DML (`INSERT` / `UPDATE` / `DELETE`) and Dual-Engine `SELECT`
//! execution (`#3451` Phase 2).

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::Path;

use mlx_bridge::MlxArray;
use qwen35::RequestDecoderStateStack;
use qwen35::qwen3_5_core::configuration::Qwen4ExpArchitecture;
use qwen35::qwen3_5_text::Qwen3_5TextModel;
use qwen35::qwen4_exp::Qwen4ExpModelBaseExt;
use serde::{Deserialize, Serialize};

use crate::backend::ModelSqlError;
use crate::explain::{PredictedTokenCandidate, append_predicted_candidates_section};
use crate::patch::virtual_expert_math::format_way2_statement;
use crate::patch::{
    ConflictResolution, ExecutionMode, ModelPatchStore, PatchFactRecord, PatchOperation,
    RelationCardinality, build_way2_cartridge_prefix,
};

use super::explain_executor::load_qwen4_for_explain;
use super::explain_metrics::{decode_single_token, extract_top_k_predictions, map_execution_error};
use super::forward_helpers::{
    Qwen4LayerContext, add_last_token_delta, extract_last_token_row_f32,
    prepare_decoder_state_and_lanes, read_block_lanes, run_layer_ngram_and_attention,
    run_qwen4_moe_forward,
};
use super::patch_calibration::{
    UNIQUE_CONFLICT_PROBABILITY_THRESHOLD, apply_way1_patch_if_matched,
    calibrate_way1_virtual_expert, probe_trigger_prompt, resolve_continuation_token_id,
};

/// Request payload for `INSERT`, `UPDATE`, or `DELETE` into a `.patch.json` sidecar.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MutationRequest {
    pub subject: String,
    pub relation: String,
    pub object_text: String,
    pub cardinality: RelationCardinality,
    pub conflict_resolution: ConflictResolution,
    pub operation: PatchOperation,
    pub target_layer: usize,
    pub memory_limit_binary_gb: u64,
}

/// Summary returned after committing one DML mutation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MutationOutcome {
    pub record_id: u64,
    pub operation_verb: String,
    pub cardinality: RelationCardinality,
    pub target_layer: usize,
    pub alpha: f32,
    pub beta: f32,
    pub way2_statement: String,
    pub base_top_prediction: Option<PredictedTokenCandidate>,
}

/// Request payload for Dual-Engine `SELECT`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SelectRequest {
    pub prompt: String,
    pub mode: ExecutionMode,
    pub top_k_tokens: usize,
    pub generate_tokens: usize,
    pub memory_limit_binary_gb: u64,
}

/// Telemetry of one Way 1 Virtual 257th Expert firing during `SELECT`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TriggeredVirtualExpert {
    pub record_id: u64,
    pub layer_index: usize,
    pub cosine_score: f32,
    pub gate_strength: f32,
}

/// Complete output of `model-sql select`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SelectReport {
    pub model_name: String,
    pub mode: ExecutionMode,
    pub prompt: String,
    pub way2_prefix_applied: bool,
    pub triggered_way1_experts: Vec<TriggeredVirtualExpert>,
    pub top_predictions: Vec<PredictedTokenCandidate>,
    pub generated_continuation: String,
}

/// Internal per-layer output carrying optional captured `mlp_input`.
pub(super) struct SingleLayerStep {
    pub lanes: MlxArray,
    pub captured_mlp_input_f32: Option<Vec<f32>>,
}

/// Compiles and persists an `INSERT`, `UPDATE`, or Tombstone `DELETE` record
/// into `patch_path` against a frozen Qwen 4 checkpoint.
pub fn execute_qwen4_mutation(
    model_directory: &Path,
    patch_path: &Path,
    request: &MutationRequest,
) -> Result<MutationOutcome, ModelSqlError> {
    let mut store = ModelPatchStore::load_or_empty(patch_path, "qwen4")?;
    let (model, tokenizer, architecture, _model_name) =
        load_qwen4_for_explain(model_directory, request.memory_limit_binary_gb)?;
    let trigger_prompt = format!("{} {}", request.subject.trim(), request.relation.trim());
    let probe = probe_trigger_prompt(
        &model,
        &tokenizer,
        architecture,
        &trigger_prompt,
        request.target_layer,
    )?;
    let effective_operation =
        enforce_unique_conflict_policy(&store, &tokenizer, request, &probe.base_top_predictions)?;
    let way2_statement = format_way2_statement(
        &request.subject,
        &request.relation,
        &request.object_text,
        request.cardinality,
        &effective_operation,
    );
    let dual_trigger_key_unit = capture_dual_trigger_key(
        &model,
        &tokenizer,
        architecture,
        &store,
        &trigger_prompt,
        &way2_statement,
        request,
        &effective_operation,
    )?;
    let way1_entry = calibrate_way1_virtual_expert(
        &model,
        &tokenizer,
        architecture,
        &probe,
        dual_trigger_key_unit,
        request.target_layer,
        request.cardinality,
        &effective_operation,
        &request.object_text,
    )?;
    let alpha = way1_entry.alpha;
    let beta = way1_entry.beta;
    let record = build_patch_fact_record(
        request,
        &effective_operation,
        Some(way1_entry),
        &way2_statement,
    );
    let record_id = store.commit_record(record);
    store.save(patch_path)?;
    Ok(MutationOutcome {
        record_id,
        operation_verb: effective_operation.verb().to_owned(),
        cardinality: request.cardinality,
        target_layer: request.target_layer,
        alpha,
        beta,
        way2_statement,
        base_top_prediction: probe.base_top_predictions.first().cloned(),
    })
}

/// Runs `SELECT` over Qwen 4 with optional Way 1 Virtual 257th Expert steering
/// and/or Way 2 State Cartridge prefix materialization.
pub fn execute_qwen4_select(
    model_directory: &Path,
    patch_path: Option<&Path>,
    request: &SelectRequest,
) -> Result<SelectReport, ModelSqlError> {
    if request.prompt.is_empty() {
        return Err(ModelSqlError::InvalidQuery {
            detail: "SELECT requires a non-empty prompt".to_owned(),
        });
    }
    let patch_store = match patch_path {
        Some(path) => ModelPatchStore::load(path)?,
        None => ModelPatchStore::empty("qwen4"),
    };
    let (model, tokenizer, architecture, model_name) =
        load_qwen4_for_explain(model_directory, request.memory_limit_binary_gb)?;
    let use_way1 = matches!(request.mode, ExecutionMode::Way1 | ExecutionMode::Dual);
    let use_way2 = matches!(request.mode, ExecutionMode::Way2 | ExecutionMode::Dual)
        && !patch_store.records.is_empty();
    let effective_prompt = if use_way2 {
        format!(
            "{}{}",
            build_way2_cartridge_prefix(&patch_store),
            request.prompt
        )
    } else {
        request.prompt.clone()
    };
    let mut active_tokens = tokenizer
        .encode_prompt(&effective_prompt)
        .map_err(map_execution_error)?;
    if active_tokens.is_empty() {
        return Err(ModelSqlError::InvalidQuery {
            detail: "prompt encoded to zero tokens".to_owned(),
        });
    }
    let mut emitted_tokens = BTreeSet::new();
    let (top_predictions, triggered_way1_experts) = run_patched_forward_step(
        &model,
        &tokenizer,
        architecture,
        &active_tokens,
        use_way1.then_some(&patch_store),
        &emitted_tokens,
        request.top_k_tokens,
    )?;
    let mut generated_continuation = String::new();
    for step_index in 0..request.generate_tokens {
        let next_candidate = if step_index == 0 {
            top_predictions.first().cloned()
        } else {
            let (step_preds, _step_triggers) = run_patched_forward_step(
                &model,
                &tokenizer,
                architecture,
                &active_tokens,
                use_way1.then_some(&patch_store),
                &emitted_tokens,
                1,
            )?;
            step_preds.into_iter().next()
        };
        let Some(candidate) = next_candidate else {
            break;
        };
        emitted_tokens.insert(candidate.token_id);
        active_tokens.push(candidate.token_id);
        generated_continuation.push_str(&decode_single_token(&tokenizer, candidate.token_id));
    }
    Ok(SelectReport {
        model_name,
        mode: request.mode,
        prompt: request.prompt.clone(),
        way2_prefix_applied: use_way2,
        triggered_way1_experts,
        top_predictions,
        generated_continuation,
    })
}

/// Formats a [`SelectReport`] as human-readable SQL query output.
#[must_use]
pub fn render_select_report(report: &SelectReport) -> String {
    let mut output = String::new();
    let _ = writeln!(
        output,
        "SELECT — {} (mode={:?}, way2_cartridge={})",
        report.model_name, report.mode, report.way2_prefix_applied
    );
    let _ = writeln!(output, "Prompt: {:?}", report.prompt);
    if report.triggered_way1_experts.is_empty() {
        let _ = writeln!(
            output,
            "Way 1 Virtual 257th Expert: 0 matches (0.0000 perturbation)"
        );
    } else {
        for trigger in &report.triggered_way1_experts {
            let _ = writeln!(
                output,
                "Way 1 Virtual 257th Expert FIRED: record=#{} at L{:02} (cosine={:.4}, gate={:.3})",
                trigger.record_id, trigger.layer_index, trigger.cosine_score, trigger.gate_strength
            );
        }
    }
    let heading = format!("\nTOP {} PREDICTIONS:", report.top_predictions.len());
    append_predicted_candidates_section(&mut output, &heading, &report.top_predictions);
    if !report.generated_continuation.is_empty() {
        let _ = writeln!(
            output,
            "\nGENERATED CONTINUATION:\n  {}{}",
            report.prompt, report.generated_continuation
        );
    }
    output
}

fn build_patch_fact_record(
    request: &MutationRequest,
    effective_operation: &PatchOperation,
    way1_virtual_expert: Option<crate::patch::VirtualExpertEntry>,
    way2_statement: &str,
) -> PatchFactRecord {
    PatchFactRecord {
        record_id: 0,
        subject: request.subject.trim().to_owned(),
        relation: request.relation.trim().to_owned(),
        object_text: request.object_text.trim().to_owned(),
        cardinality: request.cardinality,
        operation: effective_operation.clone(),
        way1_virtual_expert,
        way2_cartridge_statement: way2_statement.to_owned(),
    }
}

#[allow(clippy::too_many_arguments)]
fn capture_dual_trigger_key(
    model: &Qwen3_5TextModel,
    tokenizer: &qwen35::Qwen3_5Tokenizer,
    architecture: Qwen4ExpArchitecture,
    existing_store: &ModelPatchStore,
    trigger_prompt: &str,
    way2_statement: &str,
    request: &MutationRequest,
    effective_operation: &PatchOperation,
) -> Result<Option<Vec<f32>>, ModelSqlError> {
    let mut preview_store = existing_store.clone();
    preview_store.commit_record(build_patch_fact_record(
        request,
        effective_operation,
        None,
        way2_statement,
    ));
    let dual_prompt = format!(
        "{}{trigger_prompt}",
        build_way2_cartridge_prefix(&preview_store)
    );
    let dual_probe = probe_trigger_prompt(
        model,
        tokenizer,
        architecture,
        &dual_prompt,
        request.target_layer,
    )?;
    Ok(Some(dual_probe.trigger_key_unit))
}

fn enforce_unique_conflict_policy(
    store: &ModelPatchStore,
    tokenizer: &qwen35::Qwen3_5Tokenizer,
    request: &MutationRequest,
    base_predictions: &[PredictedTokenCandidate],
) -> Result<PatchOperation, ModelSqlError> {
    if request.operation != PatchOperation::Insert
        || request.cardinality != RelationCardinality::UniqueOneToOne
    {
        return Ok(request.operation.clone());
    }
    if let Some(existing) = store.find_existing_unique_record(&request.subject, &request.relation) {
        return resolve_unique_conflict(request, &existing.object_text, "patch store");
    }
    let desired_token_id = resolve_continuation_token_id(tokenizer, &request.object_text)?;
    if let Some(base_top) = base_predictions.first()
        && base_top.token_id != desired_token_id
        && base_top.probability >= UNIQUE_CONFLICT_PROBABILITY_THRESHOLD
    {
        let existing_value = base_top.decoded_text.trim();
        return resolve_unique_conflict(
            request,
            existing_value,
            &format!(
                "frozen base model ({:.1}% confidence)",
                base_top.probability * 100.0
            ),
        );
    }
    Ok(PatchOperation::Insert)
}

fn resolve_unique_conflict(
    request: &MutationRequest,
    existing_value: &str,
    source_label: &str,
) -> Result<PatchOperation, ModelSqlError> {
    match request.conflict_resolution {
        ConflictResolution::Abort => Err(ModelSqlError::UniqueViolation {
            detail: format!(
                "1:1 UNIQUE fact `{}` `{}` already asserts `{existing_value}` in {source_label}; rerun with `--on-conflict update` or `model-sql update`",
                request.subject.trim(),
                request.relation.trim()
            ),
        }),
        ConflictResolution::Update => Ok(PatchOperation::Update {
            previous_object: existing_value.to_owned(),
        }),
    }
}

fn run_patched_forward_step(
    model: &Qwen3_5TextModel,
    tokenizer: &qwen35::Qwen3_5Tokenizer,
    architecture: Qwen4ExpArchitecture,
    token_ids: &[u32],
    way1_store: Option<&ModelPatchStore>,
    already_emitted_token_ids: &BTreeSet<u32>,
    top_k: usize,
) -> Result<(Vec<PredictedTokenCandidate>, Vec<TriggeredVirtualExpert>), ModelSqlError> {
    let (mut decoder_state, mut lanes, token_count) =
        prepare_decoder_state_and_lanes(model, token_ids)?;
    let mut triggered = Vec::new();
    for layer_index in 0..model.weights.decoder_layer_weights.len() {
        lanes = run_layer_with_way1_store(
            model,
            layer_index,
            token_count,
            &architecture,
            lanes,
            &mut decoder_state,
            way1_store,
            already_emitted_token_ids,
            &mut triggered,
        )?;
    }
    let logits = model
        .final_vocabulary_logits(&lanes, token_count)
        .map_err(map_execution_error)?;
    let predictions = extract_top_k_predictions(&logits, top_k, tokenizer)?;
    Ok((predictions, triggered))
}

#[allow(clippy::too_many_arguments)]
fn run_layer_with_way1_store(
    model: &Qwen3_5TextModel,
    layer_index: usize,
    token_count: i32,
    architecture: &Qwen4ExpArchitecture,
    lanes: MlxArray,
    decoder_state: &mut RequestDecoderStateStack,
    way1_store: Option<&ModelPatchStore>,
    already_emitted_token_ids: &BTreeSet<u32>,
    triggered: &mut Vec<TriggeredVirtualExpert>,
) -> Result<MlxArray, ModelSqlError> {
    let (feed_forward_read, moe_output) = run_layer_through_moe(
        model,
        layer_index,
        token_count,
        architecture,
        lanes,
        decoder_state,
    )?;
    let steered_moe = match way1_store {
        Some(store) => {
            let (steered, matches) = apply_way1_patch_if_matched(
                model,
                layer_index,
                &feed_forward_read.block_input,
                moe_output,
                store,
                already_emitted_token_ids,
            )?;
            for matched in matches {
                triggered.push(TriggeredVirtualExpert {
                    record_id: matched.record_id,
                    layer_index,
                    cosine_score: matched.cosine_score,
                    gate_strength: matched.gate_strength,
                });
            }
            steered
        }
        None => moe_output,
    };
    model
        .flash_next()
        .write_back_to_lanes(&steered_moe, &feed_forward_read)
        .map_err(map_execution_error)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_single_layer_with_optional_delta(
    model: &Qwen3_5TextModel,
    layer_index: usize,
    token_count: i32,
    architecture: &Qwen4ExpArchitecture,
    lanes: MlxArray,
    decoder_state: &mut RequestDecoderStateStack,
    explicit_delta: Option<&[f32]>,
    capture_mlp_input: bool,
) -> Result<SingleLayerStep, ModelSqlError> {
    let (feed_forward_read, mut moe_output) = run_layer_through_moe(
        model,
        layer_index,
        token_count,
        architecture,
        lanes,
        decoder_state,
    )?;
    let captured_mlp_input_f32 = if capture_mlp_input {
        Some(extract_last_token_row_f32(
            model,
            &feed_forward_read.block_input,
        )?)
    } else {
        None
    };
    if let Some(delta_vector) = explicit_delta {
        moe_output = add_last_token_delta(model, &moe_output, delta_vector)?;
    }
    let updated_lanes = model
        .flash_next()
        .write_back_to_lanes(&moe_output, &feed_forward_read)
        .map_err(map_execution_error)?;
    Ok(SingleLayerStep {
        lanes: updated_lanes,
        captured_mlp_input_f32,
    })
}

fn run_layer_through_moe(
    model: &Qwen3_5TextModel,
    layer_index: usize,
    token_count: i32,
    architecture: &Qwen4ExpArchitecture,
    lanes: MlxArray,
    decoder_state: &mut RequestDecoderStateStack,
) -> Result<(qwen35::qwen4_exp::hyper_connection::LaneRead, MlxArray), ModelSqlError> {
    let lanes = run_layer_ngram_and_attention(
        Qwen4LayerContext {
            model,
            architecture,
            layer_index,
            token_count,
        },
        lanes,
        decoder_state,
    )?;
    let feed_forward_read = read_block_lanes(model, layer_index, &lanes, architecture, true)?;
    let moe_output = run_qwen4_moe_forward(
        model,
        layer_index,
        token_count,
        &feed_forward_read.block_input,
    )?;
    Ok((feed_forward_read, moe_output))
}
