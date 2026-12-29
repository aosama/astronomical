//! Answer-cluster grouping, diverse Stage-1a representative selection, and prompt pulse
//! boundary localization for the Phase-3 N-gram compiler.

use std::collections::{BTreeSet, HashMap};

use ngram_database_contract::PhrasingSuiteRole;

use crate::target_rows::PhrasingTrainingSpec;

/// Groups `specs` into deterministic answer clusters by trimmed `expected_reply`.
/// Returns `(cluster_index_by_spec, cluster_count)`.
#[must_use]
pub fn assign_answer_clusters(specs: &[PhrasingTrainingSpec]) -> (Vec<usize>, usize) {
    let mut reply_to_cluster: HashMap<&str, usize> = HashMap::new();
    let mut cluster_by_spec = Vec::with_capacity(specs.len());
    for spec in specs {
        let reply_key = spec.expected_reply.trim();
        let next_cluster = reply_to_cluster.len();
        let cluster_index = *reply_to_cluster.entry(reply_key).or_insert(next_cluster);
        cluster_by_spec.push(cluster_index);
    }
    (cluster_by_spec, reply_to_cluster.len())
}

/// Selects up to `max_representatives` diverse supervised expression indices for Stage 1a/1c:
/// covers every distinct answer cluster, reserves one slot for a model-generated supervised
/// expression when available, and maximizes opening-prefix diversity.
#[must_use]
pub fn select_stage1a_representative_indices(
    specs: &[PhrasingTrainingSpec],
    max_representatives: usize,
) -> Vec<usize> {
    if specs.is_empty() || max_representatives == 0 {
        return Vec::new();
    }
    let (cluster_by_spec, cluster_count) = assign_answer_clusters(specs);
    let mut selected_indices = Vec::with_capacity(max_representatives.min(specs.len()));
    let mut seen_prefixes: BTreeSet<String> = BTreeSet::new();

    for cluster_index in 0..cluster_count {
        if selected_indices.len() >= max_representatives {
            break;
        }
        if let Some(spec_index) = first_preferred_in_cluster(specs, &cluster_by_spec, cluster_index)
        {
            selected_indices.push(spec_index);
            seen_prefixes.insert(opening_prefix_key(&specs[spec_index].question_text));
        }
    }
    if selected_indices.len() < max_representatives
        && let Some(generated_index) = pick_diverse_generated_among(
            specs,
            &(0..specs.len()).collect::<Vec<_>>(),
            &selected_indices,
            &seen_prefixes,
        )
    {
        selected_indices.push(generated_index);
        seen_prefixes.insert(opening_prefix_key(&specs[generated_index].question_text));
    }
    fill_remaining_diverse_among(
        specs,
        &(0..specs.len()).collect::<Vec<_>>(),
        max_representatives,
        &mut selected_indices,
        &mut seen_prefixes,
    );
    selected_indices
}

fn first_preferred_in_cluster(
    specs: &[PhrasingTrainingSpec],
    cluster_by_spec: &[usize],
    target_cluster: usize,
) -> Option<usize> {
    specs
        .iter()
        .enumerate()
        .find(|&(spec_index, spec)| {
            cluster_by_spec[spec_index] == target_cluster
                && spec.suite_role == PhrasingSuiteRole::Template
        })
        .or_else(|| {
            specs
                .iter()
                .enumerate()
                .find(|&(spec_index, _)| cluster_by_spec[spec_index] == target_cluster)
        })
        .map(|(spec_index, _)| spec_index)
}

fn pick_diverse_generated_among(
    specs: &[PhrasingTrainingSpec],
    eligible_indices: &[usize],
    already_selected: &[usize],
    seen_prefixes: &BTreeSet<String>,
) -> Option<usize> {
    let candidates = eligible_indices.iter().copied().filter(|&spec_index| {
        specs[spec_index].suite_role == PhrasingSuiteRole::GeneratedSupervised
            && !already_selected.contains(&spec_index)
    });
    candidates
        .clone()
        .find(|&spec_index| {
            !seen_prefixes.contains(&opening_prefix_key(&specs[spec_index].question_text))
        })
        .or_else(|| candidates.into_iter().next())
}

fn fill_remaining_diverse_among(
    specs: &[PhrasingTrainingSpec],
    eligible_indices: &[usize],
    max_representatives: usize,
    selected_indices: &mut Vec<usize>,
    seen_prefixes: &mut BTreeSet<String>,
) {
    // Prefer unseen opening prefixes first (e.g. "what is" vs "tell me" vs "what do") so one
    // shared delta learns to overcome distinct pre-trained prompt priors simultaneously.
    for require_unseen_prefix in [true, false] {
        for &spec_index in eligible_indices {
            if selected_indices.len() >= max_representatives {
                return;
            }
            if selected_indices.contains(&spec_index) {
                continue;
            }
            let prefix_key = opening_prefix_key(&specs[spec_index].question_text);
            if require_unseen_prefix && seen_prefixes.contains(&prefix_key) {
                continue;
            }
            selected_indices.push(spec_index);
            seen_prefixes.insert(prefix_key);
        }
    }
}

fn opening_prefix_key(question_text: &str) -> String {
    let words: Vec<String> = question_text
        .split_whitespace()
        .take(2)
        .map(str::to_ascii_lowercase)
        .collect();
    words.join(" ")
}

/// Identifies `(anchor_positions, follower_positions, quiet_positions)` inside a prompt token slice
/// from the terminal contiguous active candidate cluster `[cluster_start..=cluster_end]`.
#[must_use]
pub fn locate_prompt_pulse_positions(
    prompt_row_ids: &[u64],
    prompt_len: usize,
    head_count: usize,
    all_candidate_set: &BTreeSet<u64>,
    trainable_subset: &BTreeSet<u64>,
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut candidate_hits = vec![0_usize; prompt_len];
    let mut subset_hits = vec![0_usize; prompt_len];
    for token_position in 0..prompt_len {
        let token_slice =
            &prompt_row_ids[token_position * head_count..(token_position + 1) * head_count];
        candidate_hits[token_position] = token_slice
            .iter()
            .filter(|row_id| all_candidate_set.contains(row_id))
            .count();
        subset_hits[token_position] = token_slice
            .iter()
            .filter(|row_id| trainable_subset.contains(row_id))
            .count();
    }
    let use_candidates = !all_candidate_set.is_empty();
    let active_counts = if use_candidates {
        &candidate_hits
    } else {
        &subset_hits
    };
    let Some(cluster_end) = (0..prompt_len).rev().find(|&pos| active_counts[pos] > 0) else {
        return (Vec::new(), Vec::new(), Vec::new());
    };
    let mut cluster_start = cluster_end;
    while cluster_start > 0 && active_counts[cluster_start - 1] > 0 {
        cluster_start -= 1;
    }
    let anchors = vec![cluster_start];
    // Place the follower pulse at `cluster_end` (the terminal boundary token right before the
    // answer, e.g. `?` / `.` / `<|im_end|>`) so Stage 1a and Stage 1b align the terminal cue
    // across all supervised and held-out phrasings, while keeping quiet-collision anchoring
    // strictly before `cluster_start`.
    let followers = if cluster_end > cluster_start {
        vec![cluster_end]
    } else {
        Vec::new()
    };
    let quiets: Vec<usize> = (0..cluster_start)
        .filter(|&pos| subset_hits[pos] > 0)
        .collect();
    (anchors, followers, quiets)
}
