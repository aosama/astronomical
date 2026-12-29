//! Stage-1b per-head expression×N-gram incidence assembly and algebraic row allocation.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;

use crate::algebraic_row_allocator::representatives::locate_prompt_pulse_positions;
use crate::algebraic_row_allocator::ridge_solver::{
    MappingIncidenceRow, clamp_row_deltas_rms, compute_delta_rms, solve_ridge_mapping_system,
};
use crate::error::Qwen4NgramCompilerError;
use crate::target_rows::PhrasingTrainingSpec;

/// Reuse regularization multiplier for 2-gram rows relative to 3-gram rows (`eta_2 / eta_3 = 4.0`).
pub const BIGRAM_REUSE_PENALTY_MULTIPLIER: f32 = 4.0;
/// Base trigram ridge weight in Stage 1b so clean uncontested rows preserve ~98% of Stage 1a's target.
pub const DEFAULT_STAGE1B_TRIGRAM_LAMBDA: f32 = 0.02;
const ANCHOR_EQUATION_WEIGHT: f32 = 1.0;
const FOLLOWER_EQUATION_WEIGHT: f32 = 1.0;
const QUIET_EQUATION_WEIGHT: f32 = 0.35;

/// Solved unscaled `(anchor, follower)` perturbation targets for one distinct expected-reply cluster.
#[derive(Clone, Debug, PartialEq)]
pub struct ClusterDeltaTarget {
    /// Unscaled row-space delta `[head_count * head_row_width]` injected at anchor tokens.
    pub anchor_unscaled_delta: Vec<f32>,
    /// Unscaled row-space delta `[head_count * head_row_width]` injected at follower tokens.
    pub follower_unscaled_delta: Vec<f32>,
}

impl ClusterDeltaTarget {
    /// Unpacks a contiguous `[cluster_count * 2 * embedding_width]` parameter buffer into clusters.
    #[must_use]
    pub fn from_flat_delta_table(
        flat_delta_table: &[f32],
        cluster_count: usize,
        embedding_width: usize,
    ) -> Vec<Self> {
        let mut clusters = Vec::with_capacity(cluster_count);
        for cluster_index in 0..cluster_count {
            let anchor_start = (cluster_index * 2) * embedding_width;
            let follower_start = (cluster_index * 2 + 1) * embedding_width;
            clusters.push(Self {
                anchor_unscaled_delta: flat_delta_table
                    [anchor_start..anchor_start + embedding_width]
                    .to_vec(),
                follower_unscaled_delta: flat_delta_table
                    [follower_start..follower_start + embedding_width]
                    .to_vec(),
            });
        }
        clusters
    }

    fn head_slice(&self, is_follower: bool, head_index: usize, row_width: usize) -> &[f32] {
        let source = if is_follower {
            &self.follower_unscaled_delta
        } else {
            &self.anchor_unscaled_delta
        };
        let start = head_index * row_width;
        &source[start..start + row_width]
    }
}

/// Summary statistics from one Stage-1b algebraic row allocation pass.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RowAllocationDiagnostics {
    pub allocated_row_count: usize,
    pub shared_conflict_row_count: usize,
    pub max_allocated_delta_rms: f32,
    pub mean_allocated_delta_rms: f32,
}

/// Inputs for Stage-1b closed-form row allocation across a fact group's supervised expressions.
pub struct AlgebraicRowAllocationRequest<'a> {
    pub ngram_store: &'a NgramShardFileStore,
    pub specs: &'a [PhrasingTrainingSpec],
    pub cluster_by_spec: &'a [usize],
    pub cluster_deltas: &'a [ClusterDeltaTarget],
    pub trainable_row_ids: &'a [u64],
    pub baseline_unscaled_by_row: &'a HashMap<u64, Vec<f32>>,
    pub base_trigram_lambda: f32,
    pub max_row_delta_rms: f32,
}

/// Outputs of Stage-1b algebraic row allocation: full continuous row map + allocation metrics.
#[derive(Clone, Debug)]
pub struct AlgebraicRowAllocationOutcome {
    pub allocated_unscaled_by_row: HashMap<u64, Vec<f32>>,
    pub diagnostics: RowAllocationDiagnostics,
}

#[derive(Default)]
struct AllocationStatsAccumulator {
    allocated_row_count: usize,
    shared_conflict_row_count: usize,
    max_delta_rms: f32,
    sum_delta_rms: f32,
}

struct ExpressionPulseOccurrence {
    spec_index: usize,
    prompt_row_ids: Vec<u64>,
    anchor_pos: Option<usize>,
    follower_pos: Option<usize>,
    quiet_positions: Vec<usize>,
}

/// Allocates Stage-1a cluster deltas across all trainable N-gram rows via closed-form ridge
/// least-squares per head, honoring `4x` bigram reuse regularization and per-row RMS clamping.
pub fn allocate_ngram_rows_algebraically(
    request: AlgebraicRowAllocationRequest<'_>,
) -> Result<AlgebraicRowAllocationOutcome, Qwen4NgramCompilerError> {
    if request.specs.len() != request.cluster_by_spec.len() {
        return Err(Qwen4NgramCompilerError::InvalidInput {
            reason: "cluster_by_spec length must match specs length".to_owned(),
        });
    }
    let head_count = request.ngram_store.hash_tables().head_count();
    let candidate_set: BTreeSet<u64> = request.trainable_row_ids.iter().copied().collect();
    let rows_by_head = group_trainable_rows_by_head(request.ngram_store, request.trainable_row_ids);
    let prompt_occurrences =
        collect_expression_pulse_occurrences(request.ngram_store, request.specs, &candidate_set);

    let mut allocated_map = request.baseline_unscaled_by_row.clone();
    let mut stats = AllocationStatsAccumulator::default();
    let heads_per_order = head_count / 2;

    for head_index in 0..head_count {
        let Some(head_rows) = rows_by_head.get(&head_index) else {
            continue;
        };
        let lambda_for_head = if head_index < heads_per_order {
            request.base_trigram_lambda * BIGRAM_REUSE_PENALTY_MULTIPLIER
        } else {
            request.base_trigram_lambda
        };
        solve_and_commit_single_head(
            &request,
            head_index,
            head_rows,
            lambda_for_head,
            &prompt_occurrences,
            &mut allocated_map,
            &mut stats,
        )?;
    }

    let mean_delta_rms = if stats.allocated_row_count > 0 {
        stats.sum_delta_rms / stats.allocated_row_count as f32
    } else {
        0.0
    };
    Ok(AlgebraicRowAllocationOutcome {
        allocated_unscaled_by_row: allocated_map,
        diagnostics: RowAllocationDiagnostics {
            allocated_row_count: stats.allocated_row_count,
            shared_conflict_row_count: stats.shared_conflict_row_count,
            max_allocated_delta_rms: stats.max_delta_rms,
            mean_allocated_delta_rms: mean_delta_rms,
        },
    })
}

fn collect_expression_pulse_occurrences(
    ngram_store: &NgramShardFileStore,
    specs: &[PhrasingTrainingSpec],
    candidate_set: &BTreeSet<u64>,
) -> Vec<ExpressionPulseOccurrence> {
    let hash_tables = ngram_store.hash_tables();
    let head_count = hash_tables.head_count();
    let mut occurrences = Vec::with_capacity(specs.len());
    for (spec_index, spec) in specs.iter().enumerate() {
        let prompt_tokens = &spec.sequence.full_token_ids[..spec.sequence.answer_start_index];
        let prompt_row_ids = hash_tables.row_ids(&hash_tables.initial_context(), prompt_tokens);
        let (anchors, followers, quiet_positions) = locate_prompt_pulse_positions(
            &prompt_row_ids,
            prompt_tokens.len(),
            head_count,
            candidate_set,
            candidate_set,
        );
        occurrences.push(ExpressionPulseOccurrence {
            spec_index,
            prompt_row_ids,
            anchor_pos: anchors.first().copied(),
            follower_pos: followers.first().copied(),
            quiet_positions,
        });
    }
    occurrences
}

fn group_trainable_rows_by_head(
    ngram_store: &NgramShardFileStore,
    trainable_row_ids: &[u64],
) -> BTreeMap<usize, Vec<u64>> {
    let head_offsets = ngram_store.geometry().head_row_offsets();
    let mut grouped: BTreeMap<usize, Vec<u64>> = BTreeMap::new();
    for &row_id in trainable_row_ids {
        let head_index = head_offsets
            .partition_point(|&offset| offset <= row_id)
            .saturating_sub(1);
        grouped.entry(head_index).or_default().push(row_id);
    }
    grouped
}

fn solve_and_commit_single_head(
    request: &AlgebraicRowAllocationRequest<'_>,
    head_index: usize,
    head_rows: &[u64],
    lambda_for_head: f32,
    occurrences: &[ExpressionPulseOccurrence],
    allocated_map: &mut HashMap<u64, Vec<f32>>,
    stats: &mut AllocationStatsAccumulator,
) -> Result<(), Qwen4NgramCompilerError> {
    let head_count = request.ngram_store.hash_tables().head_count();
    let row_width = request.ngram_store.head_row_width();
    let slot_by_row: HashMap<u64, usize> = head_rows
        .iter()
        .enumerate()
        .map(|(slot_index, &row_id)| (row_id, slot_index))
        .collect();
    let (equations, conflict_slots) = build_head_mapping_equations(
        request,
        head_index,
        head_count,
        row_width,
        &slot_by_row,
        occurrences,
    );
    let regularization = vec![lambda_for_head.max(1e-6); head_rows.len()];
    let solved_deltas =
        solve_ridge_mapping_system(&equations, head_rows.len(), &regularization, row_width)?;
    stats.shared_conflict_row_count += conflict_slots.len();
    for (slot_index, &row_id) in head_rows.iter().enumerate() {
        let baseline_row = read_baseline_row(
            request.ngram_store,
            row_id,
            request.baseline_unscaled_by_row,
        )?;
        let delta_slice = &solved_deltas[slot_index * row_width..(slot_index + 1) * row_width];
        let mut updated_row: Vec<f32> = baseline_row
            .iter()
            .zip(delta_slice)
            .map(|(&base_val, &delta_val)| base_val + delta_val)
            .collect();
        clamp_row_deltas_rms(
            &mut updated_row,
            &baseline_row,
            row_width,
            request.max_row_delta_rms,
        );
        let applied_rms = compute_delta_rms(&updated_row, &baseline_row);
        stats.allocated_row_count += 1;
        stats.sum_delta_rms += applied_rms;
        stats.max_delta_rms = stats.max_delta_rms.max(applied_rms);
        allocated_map.insert(row_id, updated_row);
    }
    Ok(())
}

fn build_head_mapping_equations(
    request: &AlgebraicRowAllocationRequest<'_>,
    head_index: usize,
    head_count: usize,
    row_width: usize,
    slot_by_row: &HashMap<u64, usize>,
    occurrences: &[ExpressionPulseOccurrence],
) -> (Vec<MappingIncidenceRow>, BTreeSet<usize>) {
    let mut equations = Vec::new();
    let mut seen_role_key_by_slot: HashMap<usize, (usize, u8)> = HashMap::new();
    let mut conflict_slots = BTreeSet::new();
    let zero_target = vec![0.0_f32; row_width];

    for occurrence in occurrences {
        let cluster_index = request.cluster_by_spec[occurrence.spec_index];
        let Some(cluster_delta) = request.cluster_deltas.get(cluster_index) else {
            continue;
        };
        if let Some(anchor_pos) = occurrence.anchor_pos {
            push_slot_equation(
                occurrence.prompt_row_ids[anchor_pos * head_count + head_index],
                slot_by_row,
                (cluster_index, 0),
                ANCHOR_EQUATION_WEIGHT,
                cluster_delta.head_slice(false, head_index, row_width),
                (&mut seen_role_key_by_slot, &mut conflict_slots),
                &mut equations,
            );
        }
        if let Some(follower_pos) = occurrence.follower_pos {
            push_slot_equation(
                occurrence.prompt_row_ids[follower_pos * head_count + head_index],
                slot_by_row,
                (cluster_index, 1),
                FOLLOWER_EQUATION_WEIGHT,
                cluster_delta.head_slice(true, head_index, row_width),
                (&mut seen_role_key_by_slot, &mut conflict_slots),
                &mut equations,
            );
        }
        for &quiet_pos in &occurrence.quiet_positions {
            push_slot_equation(
                occurrence.prompt_row_ids[quiet_pos * head_count + head_index],
                slot_by_row,
                (usize::MAX, 2),
                QUIET_EQUATION_WEIGHT,
                &zero_target,
                (&mut seen_role_key_by_slot, &mut conflict_slots),
                &mut equations,
            );
        }
    }
    (equations, conflict_slots)
}

fn push_slot_equation(
    row_id: u64,
    slot_by_row: &HashMap<u64, usize>,
    role_key: (usize, u8),
    equation_weight: f32,
    target_slice: &[f32],
    (seen_role_key_by_slot, conflict_slots): (
        &mut HashMap<usize, (usize, u8)>,
        &mut BTreeSet<usize>,
    ),
    equations: &mut Vec<MappingIncidenceRow>,
) {
    let Some(&slot_index) = slot_by_row.get(&row_id) else {
        return;
    };
    if let Some(&previous_role) = seen_role_key_by_slot.get(&slot_index) {
        if previous_role != role_key {
            conflict_slots.insert(slot_index);
        }
    } else {
        seen_role_key_by_slot.insert(slot_index, role_key);
    }
    equations.push(MappingIncidenceRow {
        row_weights: vec![(slot_index, 1.0)],
        equation_weight,
        target_delta: target_slice.to_vec(),
    });
}

fn read_baseline_row(
    ngram_store: &NgramShardFileStore,
    row_id: u64,
    baseline_unscaled_by_row: &HashMap<u64, Vec<f32>>,
) -> Result<Vec<f32>, Qwen4NgramCompilerError> {
    if let Some(existing) = baseline_unscaled_by_row.get(&row_id) {
        return Ok(existing.clone());
    }
    Ok(ngram_store.read_dequantized_head_row(row_id)?)
}
