//! Live Way 1 Virtual 257th Expert calibration for Qwen 4 MoE (`#3451`).
//!
//! Captures the exact trigger-key activation at `target_layer`, extracts unit
//! steering/suppression directions directly from Qwen 4's dequantized `lm_head`
//! rows (`output_embedding_rows`), and sweeps candidate gains against the live
//! suffix (`target_layer..39`) to find the minimum-perturbation `alpha`/`beta`.

use std::collections::BTreeSet;

use mlx_bridge::MlxArray;
use qwen35::Qwen3_5Tokenizer;
use qwen35::qwen3_5_core::configuration::Qwen4ExpArchitecture;
use qwen35::qwen3_5_text::Qwen3_5TextModel;

use crate::error::ModelSqlError;
use crate::explain::PredictedTokenCandidate;
use crate::patch::{
    DEFAULT_COSINE_THRESHOLD, PatchOperation, RelationCardinality, SuppressedTokenVariant,
    VirtualExpertEntry, normalize_unit_vector,
};

use super::explain_metrics::{extract_top_k_predictions, map_execution_error};
use super::forward_helpers::{
    add_last_token_delta, extract_last_token_row_f32, prepare_decoder_state,
    prepare_decoder_state_and_lanes,
};
use super::patch_executor::run_single_layer_with_optional_delta;

/// Minimum base-model top-1 probability treated as an existing high-confidence
/// parametric fact when enforcing `1:1 UNIQUE` conflict checks.
pub(super) const UNIQUE_CONFLICT_PROBABILITY_THRESHOLD: f32 = 0.20;

const ALPHA_CANDIDATES: [f32; 7] = [4.0, 8.0, 12.0, 18.0, 26.0, 38.0, 56.0];
const BETA_CANDIDATES: [f32; 5] = [6.0, 12.0, 20.0, 32.0, 48.0];
const ABSTENTION_FALLBACK_TEXT: &str = "unknown";

/// Snapshot captured while probing the frozen base model on a trigger prompt.
pub(super) struct TriggerProbeSnapshot {
    pub trigger_key_unit: Vec<f32>,
    pub lanes_before_target_layer: MlxArray,
    pub prompt_token_ids: Vec<u32>,
    pub base_top_predictions: Vec<PredictedTokenCandidate>,
}

/// Runs the frozen Qwen 4 model on `trigger_prompt`, capturing the exact
/// `target_layer` MoE `block_input` unit key, the lanes entering `target_layer`,
/// and the frozen model's baseline top-5 predictions.
pub(super) fn probe_trigger_prompt(
    model: &Qwen3_5TextModel,
    tokenizer: &Qwen3_5Tokenizer,
    architecture: Qwen4ExpArchitecture,
    trigger_prompt: &str,
    target_layer: usize,
) -> Result<TriggerProbeSnapshot, ModelSqlError> {
    let prompt_token_ids = tokenizer
        .encode_prompt(trigger_prompt)
        .map_err(map_execution_error)?;
    if prompt_token_ids.is_empty() {
        return Err(ModelSqlError::InvalidQuery {
            detail: "trigger prompt encoded to zero tokens".to_owned(),
        });
    }
    let (mut decoder_state, mut lanes, token_count) =
        prepare_decoder_state_and_lanes(model, &prompt_token_ids)?;
    let mut captured_trigger_key: Option<Vec<f32>> = None;
    let mut lanes_before_target: Option<MlxArray> = None;
    let layer_count = model.weights.decoder_layer_weights.len();
    for layer_index in 0..layer_count {
        if layer_index == target_layer {
            lanes_before_target = Some(lanes.retain().map_err(map_execution_error)?);
        }
        let step = run_single_layer_with_optional_delta(
            model,
            layer_index,
            token_count,
            &architecture,
            lanes,
            &mut decoder_state,
            None,
            layer_index == target_layer,
        )?;
        if layer_index == target_layer {
            captured_trigger_key = step.captured_mlp_input_f32;
        }
        lanes = step.lanes;
    }
    let final_logits = model
        .final_vocabulary_logits(&lanes, token_count)
        .map_err(map_execution_error)?;
    let base_top_predictions = extract_top_k_predictions(&final_logits, 5, tokenizer)?;
    let raw_key = captured_trigger_key.ok_or_else(|| ModelSqlError::Execution {
        detail: format!("failed to capture trigger key at layer {target_layer}"),
    })?;
    let trigger_key_unit =
        normalize_unit_vector(&raw_key).ok_or_else(|| ModelSqlError::Execution {
            detail: "captured trigger key had zero norm".to_owned(),
        })?;
    let lanes_before_target_layer =
        lanes_before_target.ok_or_else(|| ModelSqlError::InvalidQuery {
            detail: format!("target layer {target_layer} is out of bounds ({layer_count} layers)"),
        })?;
    Ok(TriggerProbeSnapshot {
        trigger_key_unit,
        lanes_before_target_layer,
        prompt_token_ids,
        base_top_predictions,
    })
}

/// Resolves the first continuation token ID for `value_text` (preferring a
/// leading space so English continuation words like `" Lyon"` match the token
/// Qwen 4 predicts after `"is"`).
pub(super) fn resolve_continuation_token_id(
    tokenizer: &Qwen3_5Tokenizer,
    value_text: &str,
) -> Result<u32, ModelSqlError> {
    let trimmed = value_text.trim();
    if trimmed.is_empty() {
        return Err(ModelSqlError::InvalidQuery {
            detail: "fact value must not be empty".to_owned(),
        });
    }
    let with_space = format!(" {trimmed}");
    let encoded = tokenizer
        .encode_prompt(&with_space)
        .map_err(map_execution_error)?;
    if let Some(&first_token) = encoded.first() {
        return Ok(first_token);
    }
    let fallback = tokenizer
        .encode_prompt(trimmed)
        .map_err(map_execution_error)?;
    fallback
        .first()
        .copied()
        .ok_or_else(|| ModelSqlError::InvalidQuery {
            detail: format!("value `{trimmed}` encoded to zero tokens"),
        })
}

/// Extracts a unit-normalized `lm_head` row directly from Qwen 4's dequantized
/// vocabulary projection (`output_embedding_rows`).
pub(super) fn extract_unit_lm_head_direction(
    model: &Qwen3_5TextModel,
    token_id: u32,
) -> Result<Vec<f32>, ModelSqlError> {
    let row = model
        .output_embedding_rows(&[token_id])
        .map_err(map_execution_error)?;
    let raw_row = row.to_vec_f32().map_err(map_execution_error)?;
    normalize_unit_vector(&raw_row).ok_or_else(|| ModelSqlError::Execution {
        detail: format!("lm_head row for token {token_id} had zero norm"),
    })
}

/// Calibrates minimum-perturbation Way 1 `alpha` (injection) and `beta`
/// (suppression) gains directly against Qwen 4's live suffix layers.
#[allow(clippy::too_many_arguments)]
pub(super) fn calibrate_way1_virtual_expert(
    model: &Qwen3_5TextModel,
    tokenizer: &Qwen3_5Tokenizer,
    architecture: Qwen4ExpArchitecture,
    probe: &TriggerProbeSnapshot,
    dual_trigger_key_unit: Option<Vec<f32>>,
    target_layer: usize,
    cardinality: RelationCardinality,
    operation: &PatchOperation,
    object_text: &str,
) -> Result<VirtualExpertEntry, ModelSqlError> {
    let (target_token_id, inject_unit, suppressed_token_id, suppress_unit) =
        resolve_steering_vectors(model, tokenizer, operation, object_text)?;
    let (best_alpha, best_beta) = sweep_gains_on_suffix(
        model,
        architecture,
        probe,
        target_layer,
        cardinality,
        operation,
        target_token_id,
        inject_unit.as_deref(),
        suppressed_token_id,
        suppress_unit.as_deref(),
    )?;
    let suppressed_variants =
        resolve_suppressed_token_variants(model, tokenizer, operation, suppressed_token_id)?;
    Ok(VirtualExpertEntry {
        target_layer,
        cosine_threshold: DEFAULT_COSINE_THRESHOLD,
        trigger_key_unit: probe.trigger_key_unit.clone(),
        dual_trigger_key_unit,
        target_token_id,
        inject_vector_unit: inject_unit,
        alpha: best_alpha,
        suppressed_token_id,
        suppress_vector_unit: suppress_unit,
        suppressed_variants,
        beta: best_beta,
    })
}

/// Resolves alternate single-token BPE encodings (such as bare `"Paris"`
/// without a leading space, lowercase, or capitalized) so formatting wrappers
/// like `**Paris**` cannot slip past a retraction on step 1+.
fn resolve_suppressed_token_variants(
    model: &Qwen3_5TextModel,
    tokenizer: &Qwen3_5Tokenizer,
    operation: &PatchOperation,
    primary_suppressed_id: Option<u32>,
) -> Result<Vec<SuppressedTokenVariant>, ModelSqlError> {
    let raw_suppressed = match operation {
        PatchOperation::Update { previous_object } => previous_object.trim(),
        PatchOperation::Delete { suppressed_object } => suppressed_object.trim(),
        PatchOperation::Insert => return Ok(Vec::new()),
    };
    if raw_suppressed.is_empty() {
        return Ok(Vec::new());
    }
    let candidate_spellings = [
        raw_suppressed.to_owned(),
        format!(" {raw_suppressed}"),
        raw_suppressed.to_ascii_lowercase(),
        format!(" {}", raw_suppressed.to_ascii_lowercase()),
    ];
    let mut seen_ids = BTreeSet::new();
    if let Some(primary) = primary_suppressed_id {
        seen_ids.insert(primary);
    }
    let mut variants = Vec::new();
    for spelling in &candidate_spellings {
        let encoded = tokenizer
            .encode_prompt(spelling)
            .map_err(map_execution_error)?;
        if let Some(&first_id) = encoded.first()
            && seen_ids.insert(first_id)
        {
            let suppress_vector_unit = extract_unit_lm_head_direction(model, first_id)?;
            variants.push(SuppressedTokenVariant {
                token_id: first_id,
                suppress_vector_unit,
            });
        }
    }
    Ok(variants)
}

type SteeringVectorBundle = (Option<u32>, Option<Vec<f32>>, Option<u32>, Option<Vec<f32>>);

fn resolve_steering_vectors(
    model: &Qwen3_5TextModel,
    tokenizer: &Qwen3_5Tokenizer,
    operation: &PatchOperation,
    object_text: &str,
) -> Result<SteeringVectorBundle, ModelSqlError> {
    match operation {
        PatchOperation::Insert => {
            let target_id = resolve_continuation_token_id(tokenizer, object_text)?;
            let inject_unit = extract_unit_lm_head_direction(model, target_id)?;
            Ok((Some(target_id), Some(inject_unit), None, None))
        }
        PatchOperation::Update { previous_object } => {
            let target_id = resolve_continuation_token_id(tokenizer, object_text)?;
            let suppress_id = resolve_continuation_token_id(tokenizer, previous_object)?;
            let inject_unit = extract_unit_lm_head_direction(model, target_id)?;
            let suppress_unit = extract_unit_lm_head_direction(model, suppress_id)?;
            Ok((
                Some(target_id),
                Some(inject_unit),
                Some(suppress_id),
                Some(suppress_unit),
            ))
        }
        PatchOperation::Delete { suppressed_object } => {
            let suppress_id = resolve_continuation_token_id(tokenizer, suppressed_object)?;
            let abstention_id = resolve_continuation_token_id(tokenizer, ABSTENTION_FALLBACK_TEXT)?;
            let suppress_unit = extract_unit_lm_head_direction(model, suppress_id)?;
            let inject_unit = extract_unit_lm_head_direction(model, abstention_id)?;
            Ok((
                Some(abstention_id),
                Some(inject_unit),
                Some(suppress_id),
                Some(suppress_unit),
            ))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sweep_gains_on_suffix(
    model: &Qwen3_5TextModel,
    architecture: Qwen4ExpArchitecture,
    probe: &TriggerProbeSnapshot,
    target_layer: usize,
    cardinality: RelationCardinality,
    operation: &PatchOperation,
    target_token_id: Option<u32>,
    inject_unit: Option<&[f32]>,
    suppressed_token_id: Option<u32>,
    suppress_unit: Option<&[f32]>,
) -> Result<(f32, f32), ModelSqlError> {
    let beta = match (suppress_unit, suppressed_token_id) {
        (Some(suppress_vec), Some(suppressed_id)) => calibrate_suppression_beta(
            model,
            architecture,
            probe,
            target_layer,
            suppressed_id,
            suppress_vec,
        )?,
        _ => 0.0,
    };
    let alpha = match (inject_unit, target_token_id) {
        (Some(inject_vec), Some(target_id)) => calibrate_injection_alpha(
            model,
            architecture,
            probe,
            target_layer,
            cardinality,
            operation,
            target_id,
            inject_vec,
            suppress_unit,
            beta,
        )?,
        _ => 0.0,
    };
    Ok((alpha, beta))
}

fn calibrate_suppression_beta(
    model: &Qwen3_5TextModel,
    architecture: Qwen4ExpArchitecture,
    probe: &TriggerProbeSnapshot,
    target_layer: usize,
    suppressed_id: u32,
    suppress_unit: &[f32],
) -> Result<f32, ModelSqlError> {
    let mut chosen_beta = *BETA_CANDIDATES.last().unwrap_or(&20.0);
    for &candidate_beta in &BETA_CANDIDATES {
        let delta: Vec<f32> = suppress_unit.iter().map(|&v| -candidate_beta * v).collect();
        let logits = evaluate_suffix_with_delta(model, architecture, probe, target_layer, &delta)?;
        let suppressed_prob = token_probability(&logits, suppressed_id);
        if suppressed_prob < 0.01 {
            chosen_beta = candidate_beta;
            break;
        }
    }
    Ok(chosen_beta)
}

#[allow(clippy::too_many_arguments)]
fn calibrate_injection_alpha(
    model: &Qwen3_5TextModel,
    architecture: Qwen4ExpArchitecture,
    probe: &TriggerProbeSnapshot,
    target_layer: usize,
    cardinality: RelationCardinality,
    operation: &PatchOperation,
    target_id: u32,
    inject_unit: &[f32],
    suppress_unit: Option<&[f32]>,
    beta: f32,
) -> Result<f32, ModelSqlError> {
    let desired_min_prob = match (cardinality, operation) {
        (RelationCardinality::MultisetOneToMany, PatchOperation::Insert) => 0.15,
        (_, PatchOperation::Delete { .. }) => 0.35,
        _ => 0.50,
    };
    let mut chosen_alpha = *ALPHA_CANDIDATES.last().unwrap_or(&26.0);
    for &candidate_alpha in &ALPHA_CANDIDATES {
        let mut delta: Vec<f32> = inject_unit.iter().map(|&v| candidate_alpha * v).collect();
        if let Some(suppress_vec) = suppress_unit {
            for (slot, &sv) in delta.iter_mut().zip(suppress_vec.iter()) {
                *slot -= beta * sv;
            }
        }
        let logits = evaluate_suffix_with_delta(model, architecture, probe, target_layer, &delta)?;
        let prob = token_probability(&logits, target_id);
        if prob >= desired_min_prob {
            chosen_alpha = candidate_alpha;
            break;
        }
    }
    Ok(chosen_alpha)
}

fn evaluate_suffix_with_delta(
    model: &Qwen3_5TextModel,
    architecture: Qwen4ExpArchitecture,
    probe: &TriggerProbeSnapshot,
    target_layer: usize,
    delta_vector: &[f32],
) -> Result<Vec<f32>, ModelSqlError> {
    let (mut suffix_state, token_count) = prepare_decoder_state(model, &probe.prompt_token_ids)?;
    let mut lanes = probe
        .lanes_before_target_layer
        .retain()
        .map_err(map_execution_error)?;
    let layer_count = model.weights.decoder_layer_weights.len();
    for layer_index in target_layer..layer_count {
        let layer_delta = (layer_index == target_layer).then_some(delta_vector);
        let step = run_single_layer_with_optional_delta(
            model,
            layer_index,
            token_count,
            &architecture,
            lanes,
            &mut suffix_state,
            layer_delta,
            false,
        )?;
        lanes = step.lanes;
    }
    let logits = model
        .final_vocabulary_logits(&lanes, token_count)
        .map_err(map_execution_error)?;
    logits.to_vec_f32().map_err(map_execution_error)
}

fn token_probability(raw_logits: &[f32], token_id: u32) -> f32 {
    let Some(&target_logit) = raw_logits.get(token_id as usize) else {
        return 0.0;
    };
    let max_logit = raw_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let partition_sum: f64 = raw_logits
        .iter()
        .map(|&logit| f64::from((logit - max_logit).exp()))
        .sum();
    if partition_sum <= 0.0 {
        0.0
    } else {
        (f64::from((target_logit - max_logit).exp()) / partition_sum) as f32
    }
}

/// Applies matching Way 1 Virtual 257th Expert deltas to `moe_output` at
/// `layer_index` for a live `SELECT` forward pass.
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_way1_patch_if_matched(
    model: &Qwen3_5TextModel,
    layer_index: usize,
    moe_input: &MlxArray,
    moe_output: MlxArray,
    patch_store: &crate::patch::ModelPatchStore,
    already_emitted_token_ids: &BTreeSet<u32>,
) -> Result<(MlxArray, Vec<crate::patch::VirtualExpertMatch>), ModelSqlError> {
    let has_entries_for_layer = patch_store.records.iter().any(|record| {
        record
            .way1_virtual_expert
            .as_ref()
            .is_some_and(|entry| entry.target_layer == layer_index)
    });
    if !has_entries_for_layer {
        return Ok((moe_output, Vec::new()));
    }
    let query_f32 = extract_last_token_row_f32(model, moe_input)?;
    let (combined_delta, matches) =
        crate::patch::virtual_expert_math::aggregate_layer_virtual_expert_delta(
            patch_store,
            layer_index,
            &query_f32,
            already_emitted_token_ids,
        );
    let Some(delta_vector) = combined_delta else {
        return Ok((moe_output, matches));
    };
    let steered_output = add_last_token_delta(model, &moe_output, &delta_vector)?;
    Ok((steered_output, matches))
}
