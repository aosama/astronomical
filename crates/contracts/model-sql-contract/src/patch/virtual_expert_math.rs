//! Pure-Rust vector math for Way 1 Virtual 257th Expert gating and Way 2 State
//! Cartridge prompt compilation.
//!
//! Separated from MLX execution so threshold gating, orthogonal suppression,
//! already-mentioned turn guards, and Way 2 cartridge formatting are verified
//! exhaustively by fast unit tests.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use super::patch_store::{
    KnowledgeEntryKind, ModelPatchStore, PatchFactRecord, PatchOperation, RelationCardinality,
    VirtualExpertEntry,
};

/// Result of evaluating one Way 1 Virtual 257th Expert against a live hidden
/// state vector.
#[derive(Clone, Debug, PartialEq)]
pub struct VirtualExpertMatch {
    pub record_id: u64,
    pub cosine_score: f32,
    pub gate_strength: f32,
    pub delta_vector: Vec<f32>,
}

/// Normalizes `vector` to unit L2 norm. Returns `None` for empty or near-zero
/// vectors so callers never divide by zero.
#[must_use]
pub fn normalize_unit_vector(vector: &[f32]) -> Option<Vec<f32>> {
    if vector.is_empty() {
        return None;
    }
    let squared_norm: f64 = vector
        .iter()
        .map(|&component| f64::from(component) * f64::from(component))
        .sum();
    let l2_norm = squared_norm.sqrt();
    if !l2_norm.is_finite() || l2_norm < 1e-12 {
        return None;
    }
    Some(
        vector
            .iter()
            .map(|&component| (f64::from(component) / l2_norm) as f32)
            .collect(),
    )
}

/// Computes cosine similarity between `left` and `right`. Returns `0.0` when
/// shapes mismatch or either vector has zero norm.
#[must_use]
pub fn cosine_similarity(left: &[f32], right: &[f32]) -> f32 {
    if left.is_empty() || left.len() != right.len() {
        return 0.0;
    }
    let mut dot_product = 0.0_f64;
    let mut left_norm_sq = 0.0_f64;
    let mut right_norm_sq = 0.0_f64;
    for (&left_component, &right_component) in left.iter().zip(right.iter()) {
        let left_val = f64::from(left_component);
        let right_val = f64::from(right_component);
        dot_product += left_val * right_val;
        left_norm_sq += left_val * left_val;
        right_norm_sq += right_val * right_val;
    }
    let denominator = (left_norm_sq * right_norm_sq).sqrt();
    if !denominator.is_finite() || denominator < 1e-12 {
        return 0.0;
    }
    (dot_product / denominator).clamp(-1.0, 1.0) as f32
}

/// Evaluates a single Way 1 Virtual 257th Expert entry against `query_hidden`.
///
/// Enforces two safety invariants:
/// 1. **Zero ripple-effect guarantee:** returns `None` whenever cosine
///    similarity falls below `entry.cosine_threshold`.
/// 2. **Already-mentioned guard (`1:N MULTISET`):** skips injection if the
///    record's target token was already emitted during the current generation
///    turn, preventing additive `UNION` answers from repeating endlessly.
#[must_use]
pub fn evaluate_virtual_expert_delta(
    record: &PatchFactRecord,
    query_hidden: &[f32],
    already_emitted_token_ids: &BTreeSet<u32>,
) -> Option<VirtualExpertMatch> {
    let entry = record.way1_virtual_expert.as_ref()?;
    if entry.trigger_key_unit.len() != query_hidden.len() {
        return None;
    }
    if record.cardinality == RelationCardinality::MultisetOneToMany
        && let Some(target_token_id) = entry.target_token_id
        && already_emitted_token_ids.contains(&target_token_id)
    {
        return None;
    }
    let raw_similarity = cosine_similarity(query_hidden, &entry.trigger_key_unit);
    let dual_similarity = entry
        .dual_trigger_key_unit
        .as_deref()
        .map_or(f32::NEG_INFINITY, |dual_key| {
            cosine_similarity(query_hidden, dual_key)
        });
    let similarity = raw_similarity.max(dual_similarity);
    if similarity < entry.cosine_threshold {
        return None;
    }
    let gate_strength = smooth_threshold_gate(similarity, entry.cosine_threshold);
    let delta_vector = build_steered_delta(query_hidden.len(), entry, gate_strength)?;
    Some(VirtualExpertMatch {
        record_id: record.record_id,
        cosine_score: similarity,
        gate_strength,
        delta_vector,
    })
}

/// Sums all matching Way 1 Virtual 257th Expert deltas targeting `layer_index`.
#[must_use]
pub fn aggregate_layer_virtual_expert_delta(
    store: &ModelPatchStore,
    layer_index: usize,
    query_hidden: &[f32],
    already_emitted_token_ids: &BTreeSet<u32>,
) -> (Option<Vec<f32>>, Vec<VirtualExpertMatch>) {
    let mut matches = Vec::new();
    let mut combined_delta: Option<Vec<f32>> = None;
    for record in &store.records {
        let Some(entry) = &record.way1_virtual_expert else {
            continue;
        };
        if entry.target_layer != layer_index {
            continue;
        }
        if let Some(matched) =
            evaluate_virtual_expert_delta(record, query_hidden, already_emitted_token_ids)
        {
            match &mut combined_delta {
                Some(accumulator) => {
                    for (acc, &delta_val) in accumulator.iter_mut().zip(matched.delta_vector.iter())
                    {
                        *acc += delta_val;
                    }
                }
                None => combined_delta = Some(matched.delta_vector.clone()),
            }
            matches.push(matched);
        }
    }
    (combined_delta, matches)
}

/// Builds the deterministic Way 2 State Cartridge prefix block representing all
/// active `INSERT`, `UPDATE`, and Tombstone `DELETE` records in `store`.
///
/// Materializing this prefix into `astro_decoder_state_cache` enables Qwen 4's
/// full-attention Copy Heads (layers `[3, 7, ..., 39]`) to recall multi-token
/// facts, perform multi-hop deductions, and abstain cleanly on tombstoned facts.
#[must_use]
pub fn build_way2_cartridge_prefix(store: &ModelPatchStore) -> String {
    if store.records.is_empty() {
        return String::new();
    }
    let mut block = String::from("[KNOWLEDGE OVERLAY — AUTHORITATIVE RECORDS]\n");
    for record in &store.records {
        let _ = writeln!(block, "- {}", record.way2_cartridge_statement);
    }
    block.push_str("[END KNOWLEDGE OVERLAY]\n\n");
    block
}

/// Generates the canonical declarative session-cartridge statement for a
/// Knowledge Pack entry, formatting rules cleanly as `RULE:` constraints.
#[must_use]
pub fn format_knowledge_pack_statement(
    entry_kind: KnowledgeEntryKind,
    subject: &str,
    relation: &str,
    object_text: &str,
    cardinality: RelationCardinality,
    operation: &PatchOperation,
) -> String {
    if entry_kind == KnowledgeEntryKind::Rule {
        return format!(
            "RULE: {} {} {}.",
            subject.trim(),
            relation.trim(),
            object_text.trim().trim_end_matches('.')
        );
    }
    format_way2_statement(subject, relation, object_text, cardinality, operation)
}

/// Collects all suppressed token IDs (primary + encoding variants) belonging to
/// active retraction entries whose subject appears in `prompt_text`, preventing
/// multi-token formatting wrappers (`**Value**`) from leaking retracted answers
/// on subsequent decode steps.
#[must_use]
pub fn collect_matching_retraction_token_ids(
    store: &ModelPatchStore,
    prompt_text: &str,
) -> BTreeSet<u32> {
    let lowered_prompt = prompt_text.to_ascii_lowercase();
    let mut blocked_ids = BTreeSet::new();
    for record in &store.records {
        if !matches!(record.operation, PatchOperation::Delete { .. })
            && record.resolved_kind() != KnowledgeEntryKind::Retraction
        {
            continue;
        }
        let subject_key = record.subject.trim().to_ascii_lowercase();
        if subject_key.is_empty() || !lowered_prompt.contains(&subject_key) {
            continue;
        }
        if let Some(entry) = &record.way1_virtual_expert {
            if let Some(primary_id) = entry.suppressed_token_id {
                blocked_ids.insert(primary_id);
            }
            for variant in &entry.suppressed_variants {
                blocked_ids.insert(variant.token_id);
            }
        }
    }
    blocked_ids
}

/// Generates the canonical declarative Way 2 statement for a mutation record.
#[must_use]
pub fn format_way2_statement(
    subject: &str,
    relation: &str,
    object_text: &str,
    cardinality: RelationCardinality,
    operation: &PatchOperation,
) -> String {
    let subject_clean = subject.trim();
    let relation_clean = relation.trim();
    match operation {
        PatchOperation::Insert => match cardinality {
            RelationCardinality::UniqueOneToOne => {
                format!("FACT: {subject_clean} {relation_clean} {object_text}.")
            }
            RelationCardinality::MultisetOneToMany => {
                format!(
                    "ADDITIONAL FACT (keep existing items too): {subject_clean} {relation_clean} {object_text}."
                )
            }
        },
        PatchOperation::Update { previous_object } => format!(
            "UPDATED FACT (replaces outdated `{previous_object}`): {subject_clean} {relation_clean} {object_text}."
        ),
        PatchOperation::Delete { .. } => format!(
            // Deliberately omit the deleted object string from Way 2 so
            // full-attention Copy Heads cannot prime or echo the retracted fact.
            "TOMBSTONE: The record for `{subject_clean} {relation_clean}` has been deleted; the answer is unknown."
        ),
    }
}

fn smooth_threshold_gate(similarity: f32, threshold: f32) -> f32 {
    if threshold >= 0.999 {
        return 1.0;
    }
    // Linear ramp from 0.5 at threshold to 1.0 at exact cosine match (1.0) so
    // exact trigger prompts receive full calibrated gain while borderline
    // paraphrases scale smoothly without cliff artifacts.
    let progress = ((similarity - threshold) / (1.0 - threshold)).clamp(0.0, 1.0);
    0.5 + 0.5 * progress
}

fn build_steered_delta(
    hidden_size: usize,
    entry: &VirtualExpertEntry,
    gate_strength: f32,
) -> Option<Vec<f32>> {
    let mut delta = vec![0.0_f32; hidden_size];
    let mut has_any_contribution = false;
    if let Some(inject_unit) = &entry.inject_vector_unit
        && inject_unit.len() == hidden_size
        && entry.alpha > 0.0
    {
        let scale = entry.alpha * gate_strength;
        for (slot, &component) in delta.iter_mut().zip(inject_unit.iter()) {
            *slot += scale * component;
        }
        has_any_contribution = true;
    }
    if let Some(suppress_unit) = &entry.suppress_vector_unit
        && suppress_unit.len() == hidden_size
        && entry.beta > 0.0
    {
        let scale = entry.beta * gate_strength;
        for (slot, &component) in delta.iter_mut().zip(suppress_unit.iter()) {
            *slot -= scale * component;
        }
        has_any_contribution = true;
    }
    for variant in &entry.suppressed_variants {
        if variant.suppress_vector_unit.len() == hidden_size && entry.beta > 0.0 {
            let scale = entry.beta * gate_strength;
            for (slot, &component) in delta.iter_mut().zip(variant.suppress_vector_unit.iter()) {
                *slot -= scale * component;
            }
            has_any_contribution = true;
        }
    }
    has_any_contribution.then_some(delta)
}
