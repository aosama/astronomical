//! Stage-1a representative micro-batch preparation and shared continuous `delta` lookup
//! projection (`[cluster_count * 2 * head_count, head_row_width]` -> `[B, T_max, emb_width]`).

use std::collections::{BTreeSet, HashMap};

use mlx_bridge::{MlxArray, MlxBindingsContext, MlxDtype};
use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;

use crate::algebraic_row_allocator::locate_prompt_pulse_positions;
use crate::error::Qwen4NgramCompilerError;
use crate::fact_compiler::delta_target_solver::DeltaTargetSolveRequest;
use crate::fact_compiler::row_bindings::gather_scaled_embeddings_from_map;
use crate::fact_compiler::sequence_objective::{
    CommonBatchPrepEnv, SharedBatchTensors, partition_sequences_into_uncheckpointed_slices,
    prepare_common_batch_scaffold,
};
use crate::target_rows::TrainingSequencePlan;

pub(crate) struct PreparedDeltaBatch {
    pub tensors: SharedBatchTensors,
    pub baseline_scaled_embeddings: MlxArray,
    pub delta_gather_indices: MlxArray,
}

impl PreparedDeltaBatch {
    pub(crate) fn retain_clone(&self) -> Result<Self, Qwen4NgramCompilerError> {
        Ok(Self {
            tensors: self.tensors.retain_clone()?,
            baseline_scaled_embeddings: self.baseline_scaled_embeddings.retain()?,
            delta_gather_indices: self.delta_gather_indices.retain()?,
        })
    }
}

pub(crate) fn prepare_delta_microbatches_for_indices(
    request: &DeltaTargetSolveRequest<'_>,
    representative_indices: &[usize],
    drop_follower_for_spec: Option<usize>,
) -> Result<Vec<PreparedDeltaBatch>, Qwen4NgramCompilerError> {
    let candidate_set: BTreeSet<u64> = request.trainable_row_ids.iter().copied().collect();
    let trainable_slot_by_row: HashMap<u64, usize> = request
        .trainable_row_ids
        .iter()
        .copied()
        .enumerate()
        .map(|(slot_index, row_id)| (row_id, slot_index))
        .collect();
    // `spec.sequence` already includes `[turn1_high, prior_high, prior_off]` invariance prompts
    // from `encode_direct_training_sequence`; avoid duplicating them into redundant PLE forwards.
    let mut seq_entries: Vec<(TrainingSequencePlan, usize, bool)> = representative_indices
        .iter()
        .map(|&spec_index| {
            let use_follower = drop_follower_for_spec != Some(spec_index);
            (
                request.specs[spec_index].sequence.clone(),
                request.cluster_by_spec[spec_index],
                use_follower,
            )
        })
        .collect();
    seq_entries.sort_by_key(|(plan, _, _)| plan.full_token_ids.len());
    let sorted_plans: Vec<TrainingSequencePlan> = seq_entries
        .iter()
        .map(|(plan, _, _)| plan.clone())
        .collect();
    let sorted_clusters: Vec<usize> = seq_entries.iter().map(|(_, cluster, _)| *cluster).collect();
    let sorted_use_follower: Vec<bool> = seq_entries
        .iter()
        .map(|(_, _, use_follower)| *use_follower)
        .collect();
    let slices = partition_sequences_into_uncheckpointed_slices(&sorted_plans, None);
    let mut batches = Vec::with_capacity(slices.len());
    let mut offset = 0_usize;
    for plan_slice in slices {
        let cluster_slice = &sorted_clusters[offset..offset + plan_slice.len()];
        let follower_slice = &sorted_use_follower[offset..offset + plan_slice.len()];
        offset += plan_slice.len();
        batches.push(prepare_single_delta_batch(
            request,
            plan_slice,
            cluster_slice,
            follower_slice,
            None,
            &candidate_set,
            &trainable_slot_by_row,
        )?);
    }
    Ok(batches)
}

fn prepare_single_delta_batch(
    request: &DeltaTargetSolveRequest<'_>,
    sequences: &[TrainingSequencePlan],
    cluster_indices: &[usize],
    use_follower_by_seq: &[bool],
    group_preservation: Option<&[u32]>,
    candidate_set: &BTreeSet<u64>,
    trainable_slot_by_row: &HashMap<u64, usize>,
) -> Result<PreparedDeltaBatch, Qwen4NgramCompilerError> {
    let head_count = request.env.ngram_store.hash_tables().head_count();
    let scaffold = prepare_common_batch_scaffold(
        CommonBatchPrepEnv {
            config: request.env.config,
            weights: request.env.weights,
            post_ple_stack: request.env.post_ple_stack,
            ngram_store: request.env.ngram_store,
            trainable_slot_by_row,
            baseline_unscaled_by_row: request.env.baseline_unscaled_by_row,
        },
        sequences,
        group_preservation,
    )?;
    let baseline_scaled_embeddings = build_batched_baseline_scaled_embeddings(
        request.env.ngram_store,
        &scaffold.per_seq_row_ids,
        request.env.baseline_unscaled_by_row,
        scaffold.tensors.max_tokens,
    )?;
    let delta_gather_indices = build_batched_delta_gather_indices(
        sequences,
        cluster_indices,
        use_follower_by_seq,
        &scaffold.per_seq_row_ids,
        candidate_set,
        (scaffold.tensors.max_tokens, head_count),
    )?;
    Ok(PreparedDeltaBatch {
        tensors: scaffold.tensors,
        baseline_scaled_embeddings,
        delta_gather_indices,
    })
}

fn build_batched_baseline_scaled_embeddings(
    ngram_store: &NgramShardFileStore,
    per_seq_row_ids: &[Vec<u64>],
    baseline_unscaled_by_row: &HashMap<u64, Vec<f32>>,
    max_tokens: usize,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let head_count = ngram_store.hash_tables().head_count();
    let row_width = ngram_store.head_row_width();
    let emb_width = head_count * row_width;
    let batch_size = per_seq_row_ids.len();
    let mut flat_embeddings = Vec::with_capacity(batch_size * max_tokens * emb_width);
    for seq_rows in per_seq_row_ids {
        let seq_tokens = seq_rows.len() / head_count;
        let scaled =
            gather_scaled_embeddings_from_map(ngram_store, seq_rows, baseline_unscaled_by_row)?;
        flat_embeddings.extend_from_slice(&scaled);
        let pad_floats = max_tokens.saturating_sub(seq_tokens) * emb_width;
        flat_embeddings.extend(std::iter::repeat_n(0.0_f32, pad_floats));
    }
    Ok(MlxArray::from_f32(
        &flat_embeddings,
        &[batch_size as i32, max_tokens as i32, emb_width as i32],
    )?)
}

/// Builds per-`(batch, token, head)` lookup indices into `[zero_slot(H) ; delta_table(2*C*H)]`:
/// frozen/non-candidate heads and quiet positions map to the zero slot `0..H`, active anchor and
/// follower tokens map to their cluster's `(anchor, follower)` slice, and the trailing KL row
/// maps active entity heads to cluster 0's anchor slice.
pub(crate) fn build_batched_delta_gather_indices(
    sequences: &[TrainingSequencePlan],
    cluster_indices: &[usize],
    use_follower_by_seq: &[bool],
    per_seq_row_ids: &[Vec<u64>],
    candidate_set: &BTreeSet<u64>,
    (max_tokens, head_count): (usize, usize),
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let gather_indices = compute_batched_delta_gather_indices_vec(
        sequences,
        cluster_indices,
        use_follower_by_seq,
        per_seq_row_ids,
        candidate_set,
        (max_tokens, head_count),
    );
    Ok(MlxArray::from_i32(
        &gather_indices,
        &[gather_indices.len() as i32],
    )?)
}

pub(crate) fn compute_batched_delta_gather_indices_vec(
    sequences: &[TrainingSequencePlan],
    cluster_indices: &[usize],
    use_follower_by_seq: &[bool],
    per_seq_row_ids: &[Vec<u64>],
    candidate_set: &BTreeSet<u64>,
    (max_tokens, head_count): (usize, usize),
) -> Vec<i32> {
    let batch_size = per_seq_row_ids.len();
    let mut gather_indices = Vec::with_capacity(batch_size * max_tokens * head_count);
    for (batch_idx, seq_rows) in per_seq_row_ids.iter().enumerate() {
        let seq_tokens = seq_rows.len() / head_count;
        if let Some(seq_plan) = sequences.get(batch_idx) {
            let prompt_len = seq_plan.answer_start_index.min(seq_tokens);
            let cluster_index = cluster_indices[batch_idx];
            let (anchors, followers, _) = locate_prompt_pulse_positions(
                &seq_rows[..prompt_len * head_count],
                prompt_len,
                head_count,
                candidate_set,
                candidate_set,
            );
            let follower_pos = if use_follower_by_seq.get(batch_idx).copied().unwrap_or(true) {
                followers.first().copied()
            } else {
                None
            };
            append_sequence_delta_indices(
                seq_rows,
                (seq_tokens, max_tokens, head_count),
                (anchors.first().copied(), follower_pos, cluster_index),
                candidate_set,
                &mut gather_indices,
            );
        } else {
            append_kl_row_delta_indices(
                seq_rows,
                (seq_tokens, max_tokens, head_count),
                candidate_set,
                &mut gather_indices,
            );
        }
    }
    gather_indices
}

fn append_sequence_delta_indices(
    seq_rows: &[u64],
    (seq_tokens, max_tokens, head_count): (usize, usize, usize),
    (anchor_pos, follower_pos, cluster_index): (Option<usize>, Option<usize>, usize),
    candidate_set: &BTreeSet<u64>,
    gather_indices: &mut Vec<i32>,
) {
    let anchor_slot_base = (1 + cluster_index * 2) * head_count;
    let follower_slot_base = (1 + cluster_index * 2 + 1) * head_count;
    // Match the physical N-gram table across the ENTIRE sequence (prompt AND answer): when the
    // canonical answer repeats the entity phrase (e.g. "Kervaire invariant problem is solved..."),
    // those answer tokens hit the exact same N-gram row IDs as the prompt's anchor/follower, so
    // Stage 1a must inject the same delta there to eliminate any Stage 1a -> Stage 1b/1c cliff.
    let anchor_row_ids =
        collect_position_candidate_rows(seq_rows, anchor_pos, head_count, candidate_set);
    let follower_row_ids =
        collect_position_candidate_rows(seq_rows, follower_pos, head_count, candidate_set);
    for token_pos in 0..max_tokens {
        for head_index in 0..head_count {
            let slot_index = if token_pos < seq_tokens {
                let row_id = seq_rows[token_pos * head_count + head_index];
                if anchor_row_ids.contains(&row_id) {
                    anchor_slot_base + head_index
                } else if follower_row_ids.contains(&row_id) {
                    follower_slot_base + head_index
                } else {
                    head_index
                }
            } else {
                head_index
            };
            gather_indices.push(slot_index as i32);
        }
    }
}

fn collect_position_candidate_rows(
    seq_rows: &[u64],
    position: Option<usize>,
    head_count: usize,
    candidate_set: &BTreeSet<u64>,
) -> BTreeSet<u64> {
    let Some(token_pos) = position else {
        return BTreeSet::new();
    };
    let start = token_pos * head_count;
    let end = (start + head_count).min(seq_rows.len());
    seq_rows[start..end]
        .iter()
        .copied()
        .filter(|row_id| candidate_set.contains(row_id))
        .collect()
}

fn append_kl_row_delta_indices(
    seq_rows: &[u64],
    (seq_tokens, max_tokens, head_count): (usize, usize, usize),
    candidate_set: &BTreeSet<u64>,
    gather_indices: &mut Vec<i32>,
) {
    let anchor_slot_base = head_count;
    for token_pos in 0..max_tokens {
        for head_index in 0..head_count {
            let is_active_entity_head = token_pos < seq_tokens
                && candidate_set.contains(&seq_rows[token_pos * head_count + head_index]);
            let slot_index = if is_active_entity_head {
                anchor_slot_base + head_index
            } else {
                head_index
            };
            gather_indices.push(slot_index as i32);
        }
    }
}

pub(crate) fn inject_delta_embeddings(
    ctx: &MlxBindingsContext,
    delta_table: &MlxArray,
    baseline_scaled_embeddings: &MlxArray,
    delta_gather_indices: &MlxArray,
    (batch_size, max_tokens, head_count, head_row_width): (i32, i32, i32, i32),
    weight_scale: f32,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let zero_slot = ctx.zeros(&[head_count, head_row_width], MlxDtype::Float32)?;
    let lookup_table = ctx.concatenate_axis(&[&zero_slot, delta_table], 0)?;
    let gathered_delta = ctx.take_axis(&lookup_table, delta_gather_indices, 0)?;
    let delta_3d = ctx.reshape(
        &gathered_delta,
        &[batch_size, max_tokens, head_count * head_row_width],
    )?;
    let scaled_delta = ctx.multiply_scalar(&delta_3d, weight_scale)?;
    Ok(ctx.add(baseline_scaled_embeddings, &scaled_delta)?)
}

#[cfg(test)]
mod delta_batch_prep_unit_tests {
    use std::collections::BTreeSet;

    use mlx_bridge::MlxArray;
    use serial_test::file_serial;

    use super::{compute_batched_delta_gather_indices_vec, inject_delta_embeddings};
    use crate::target_rows::TrainingSequencePlan;

    #[test]
    #[file_serial]
    fn should_map_active_anchor_follower_and_kl_heads_and_zero_frozen_heads() {
        let head_count = 2_usize;
        let row_width = 2_usize;
        let max_tokens = 4_usize;
        let candidate_set: BTreeSet<u64> = [10, 11, 21].into_iter().collect();
        let seq0 = TrainingSequencePlan {
            full_token_ids: vec![1, 2, 3, 4],
            answer_start_index: 3,
            description: "seq0".to_owned(),
            extra_gate_invariance_prompts: Vec::new(),
        };
        let per_seq_row_ids = vec![
            vec![0, 0, 10, 11, 99, 21, 10, 11],
            vec![0, 0, 10, 88, 0, 0, 0, 0],
        ];
        let gather_vec = compute_batched_delta_gather_indices_vec(
            std::slice::from_ref(&seq0),
            &[0],
            &[true],
            &per_seq_row_ids,
            &candidate_set,
            (max_tokens, head_count),
        );
        // Boundary: per-sequence follower dropout suppresses follower slot injection on that
        // sequence so anchor rows also learn to stand alone on mid-sentence held-out paraphrases.
        let anchor_only_vec = compute_batched_delta_gather_indices_vec(
            std::slice::from_ref(&seq0),
            &[0],
            &[false],
            &per_seq_row_ids,
            &candidate_set,
            (max_tokens, head_count),
        );
        assert_eq!(&anchor_only_vec[4..6], &[0, 1]);
        let (ctx, _graphs) = crate::runtime_init::initialize_mlx_gpu_context().expect("mlx ctx");
        let delta_table =
            MlxArray::from_f32(&[1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0], &[4, 2]).expect("delta");
        let baseline =
            MlxArray::from_f32(&vec![10.0_f32; 2 * max_tokens * 4], &[2, 4, 4]).expect("baseline");
        let gather_arr = MlxArray::from_i32(&gather_vec, &[gather_vec.len() as i32]).expect("idx");
        let injected = inject_delta_embeddings(
            &ctx,
            &delta_table,
            &baseline,
            &gather_arr,
            (2, max_tokens as i32, head_count as i32, row_width as i32),
            0.5,
        )
        .expect("inject")
        .to_vec_f32()
        .expect("f32");
        assert_eq!(&injected[0..4], &[10.0, 10.0, 10.0, 10.0]);
        assert_eq!(&injected[4..8], &[10.5, 10.5, 11.0, 11.0]);
        assert_eq!(&injected[8..12], &[10.0, 10.0, 12.0, 12.0]);
        assert_eq!(&injected[12..16], &[10.5, 10.5, 11.0, 11.0]);
        let kl_tok1_start = (max_tokens + 1) * 4;
        assert_eq!(
            &injected[kl_tok1_start..kl_tok1_start + 4],
            &[10.5, 10.5, 10.0, 10.0]
        );
    }
}
