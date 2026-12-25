//! Qwen 4 DML (`INSERT` / `UPDATE` / `DELETE`) and Dual-Engine `SELECT`
//! execution (`#3451` Phase 2).

use std::collections::BTreeSet;
use std::path::Path;

use mlx_bridge::MlxArray;
use qwen35::RequestDecoderStateStack;
use qwen35::qwen3_5_core::configuration::Qwen4ExpArchitecture;
use qwen35::qwen3_5_text::Qwen3_5TextModel;
use qwen35::qwen4_exp::Qwen4ExpModelBaseExt;

use crate::dml::{
    MutationOutcome, MutationRequest, SelectReport, SelectRequest, TriggeredVirtualExpert,
};
use crate::error::ModelSqlError;
use crate::explain::PredictedTokenCandidate;
use crate::patch::{
    ConflictResolution, KnowledgeEntryKind, ModelPatchStore, PatchFactRecord, PatchOperation,
    RelationCardinality, build_way2_cartridge_prefix, collect_matching_retraction_token_ids,
    format_knowledge_pack_statement,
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
use super::schema_inspector::describe_qwen4_schema;
use super::select_helpers::{
    classify_answer_provenance, encode_select_prompt, filter_non_retracted_candidates,
};

/// Internal per-layer output carrying optional captured `mlp_input`.
pub(super) struct SingleLayerStep {
    pub lanes: MlxArray,
    pub captured_mlp_input_f32: Option<Vec<f32>>,
}

/// Compiles and persists a Knowledge Pack entry (`SingleFact`, `FactCollection`,
/// `Rule`, or `Retraction`) into `patch_path` against a frozen Qwen 4 checkpoint.
pub fn execute_qwen4_mutation(
    model_directory: &Path,
    patch_path: &Path,
    request: &MutationRequest,
) -> Result<MutationOutcome, ModelSqlError> {
    let entry_kind = request.resolved_kind();
    let mut store = ModelPatchStore::load_or_empty(patch_path, "qwen4")?;
    if matches!(
        entry_kind,
        KnowledgeEntryKind::Rule | KnowledgeEntryKind::FactCollection
    ) {
        return commit_cartridge_only_entry(model_directory, patch_path, &mut store, request);
    }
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
    let way2_statement = format_knowledge_pack_statement(
        entry_kind,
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
        entry_kind,
        request,
        &effective_operation,
        Some(way1_entry),
        &way2_statement,
    );
    let record_id = store.commit_record(record);
    store.save(patch_path)?;
    Ok(MutationOutcome {
        record_id,
        entry_kind,
        operation_verb: effective_operation.verb().to_owned(),
        cardinality: request.cardinality,
        target_layer: request.target_layer,
        alpha,
        beta,
        way2_statement,
        base_top_prediction: probe.base_top_predictions.first().cloned(),
    })
}

fn commit_cartridge_only_entry(
    model_directory: &Path,
    patch_path: &Path,
    store: &mut ModelPatchStore,
    request: &MutationRequest,
) -> Result<MutationOutcome, ModelSqlError> {
    // Validate checkpoint metadata on disk without allocating GPU tensors:
    // multi-hop rules and 1:N collections execute through full-attention and
    // shared experts rather than single-token Layer-33 steering.
    let _ = describe_qwen4_schema(model_directory)?;
    let entry_kind = request.resolved_kind();
    let effective_cardinality = RelationCardinality::MultisetOneToMany;
    let way2_statement = format_knowledge_pack_statement(
        entry_kind,
        &request.subject,
        &request.relation,
        &request.object_text,
        effective_cardinality,
        &PatchOperation::Insert,
    );
    let mut normalized_request = request.clone();
    normalized_request.cardinality = effective_cardinality;
    let record = build_patch_fact_record(
        entry_kind,
        &normalized_request,
        &PatchOperation::Insert,
        None,
        &way2_statement,
    );
    let record_id = store.commit_record(record);
    store.save(patch_path)?;
    Ok(MutationOutcome {
        record_id,
        entry_kind,
        operation_verb: "INSERT".to_owned(),
        cardinality: effective_cardinality,
        target_layer: request.target_layer,
        alpha: 0.0,
        beta: 0.0,
        way2_statement,
        base_top_prediction: None,
    })
}

struct PreparedSelectInputs {
    patch_store: ModelPatchStore,
    use_way1: bool,
    use_way2: bool,
    effective_framing: crate::dml::PromptFraming,
    active_tokens: Vec<u32>,
    stop_token_id: Option<u32>,
    blocked_retraction_ids: BTreeSet<u32>,
}

fn prepare_select_inputs(
    tokenizer: &qwen35::Qwen3_5Tokenizer,
    patch_path: Option<&Path>,
    request: &SelectRequest,
) -> Result<PreparedSelectInputs, ModelSqlError> {
    if request.prompt.is_empty() {
        return Err(ModelSqlError::InvalidQuery {
            detail: "SELECT requires a non-empty prompt".to_owned(),
        });
    }
    let patch_store = match patch_path {
        Some(path) => ModelPatchStore::load(path)?,
        None => ModelPatchStore::empty("qwen4"),
    };
    let use_way1 = request.mode.uses_reflex_override();
    let use_way2 = request.mode.uses_session_cartridge() && !patch_store.records.is_empty();
    let effective_framing = request.framing.resolve_for_prompt(&request.prompt);
    let cartridge_prefix = if use_way2 {
        build_way2_cartridge_prefix(&patch_store)
    } else {
        String::new()
    };
    let (active_tokens, stop_token_id) = encode_select_prompt(
        tokenizer,
        &request.prompt,
        effective_framing,
        &cartridge_prefix,
    )?;
    if active_tokens.is_empty() {
        return Err(ModelSqlError::InvalidQuery {
            detail: "prompt encoded to zero tokens".to_owned(),
        });
    }
    let blocked_retraction_ids = if use_way1 {
        collect_matching_retraction_token_ids(&patch_store, &request.prompt)
    } else {
        BTreeSet::new()
    };
    Ok(PreparedSelectInputs {
        patch_store,
        use_way1,
        use_way2,
        effective_framing,
        active_tokens,
        stop_token_id,
        blocked_retraction_ids,
    })
}

/// Runs `SELECT` over Qwen 4 with unified Knowledge Pack routing, optional
/// conversational chat-template framing, multi-step retraction guards, and
/// answer provenance classification.
pub fn execute_qwen4_select(
    model_directory: &Path,
    patch_path: Option<&Path>,
    request: &SelectRequest,
) -> Result<SelectReport, ModelSqlError> {
    let (model, tokenizer, architecture, model_name) =
        load_qwen4_for_explain(model_directory, request.memory_limit_binary_gb)?;
    let mut inputs = prepare_select_inputs(&tokenizer, patch_path, request)?;
    let extra_candidates = request.top_k_tokens + inputs.blocked_retraction_ids.len() + 4;
    let mut emitted_tokens = BTreeSet::new();
    let (raw_top_predictions, triggered_way1_experts) = run_patched_forward_step(
        &model,
        &tokenizer,
        architecture,
        &inputs.active_tokens,
        inputs.use_way1.then_some(&inputs.patch_store),
        &emitted_tokens,
        extra_candidates,
    )?;
    let top_predictions = filter_non_retracted_candidates(
        raw_top_predictions,
        &inputs.blocked_retraction_ids,
        request.top_k_tokens,
    );
    let provenance = Some(classify_answer_provenance(
        &request.prompt,
        &inputs.patch_store,
        inputs.use_way2,
        &triggered_way1_experts,
        &top_predictions,
    ));
    let generated_continuation = generate_select_continuation(
        &model,
        &tokenizer,
        architecture,
        &mut inputs.active_tokens,
        inputs.use_way1.then_some(&inputs.patch_store),
        &inputs.blocked_retraction_ids,
        &mut emitted_tokens,
        &top_predictions,
        request.generate_tokens,
        inputs.stop_token_id,
    )?;
    Ok(SelectReport {
        model_name,
        mode: request.mode,
        effective_framing: inputs.effective_framing,
        prompt: request.prompt.clone(),
        way2_prefix_applied: inputs.use_way2,
        triggered_way1_experts,
        provenance,
        top_predictions,
        generated_continuation,
    })
}

#[allow(clippy::too_many_arguments)]
fn generate_select_continuation(
    model: &Qwen3_5TextModel,
    tokenizer: &qwen35::Qwen3_5Tokenizer,
    architecture: Qwen4ExpArchitecture,
    active_tokens: &mut Vec<u32>,
    way1_store: Option<&ModelPatchStore>,
    blocked_retraction_ids: &BTreeSet<u32>,
    emitted_tokens: &mut BTreeSet<u32>,
    initial_top_predictions: &[PredictedTokenCandidate],
    generate_tokens: usize,
    stop_token_id: Option<u32>,
) -> Result<String, ModelSqlError> {
    let mut generated_continuation = String::new();
    let step_fetch_k = blocked_retraction_ids.len() + 4;
    for step_index in 0..generate_tokens {
        let next_candidate = if step_index == 0 {
            initial_top_predictions.first().cloned()
        } else {
            let (step_preds, _step_triggers) = run_patched_forward_step(
                model,
                tokenizer,
                architecture,
                active_tokens,
                way1_store,
                emitted_tokens,
                step_fetch_k,
            )?;
            filter_non_retracted_candidates(step_preds, blocked_retraction_ids, 1)
                .into_iter()
                .next()
        };
        let Some(candidate) = next_candidate else {
            break;
        };
        if stop_token_id == Some(candidate.token_id) {
            break;
        }
        emitted_tokens.insert(candidate.token_id);
        active_tokens.push(candidate.token_id);
        generated_continuation.push_str(&decode_single_token(tokenizer, candidate.token_id));
    }
    Ok(generated_continuation)
}

fn build_patch_fact_record(
    entry_kind: KnowledgeEntryKind,
    request: &MutationRequest,
    effective_operation: &PatchOperation,
    way1_virtual_expert: Option<crate::patch::VirtualExpertEntry>,
    way2_statement: &str,
) -> PatchFactRecord {
    PatchFactRecord {
        record_id: 0,
        entry_kind: Some(entry_kind),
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
        request.resolved_kind(),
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
