//! Monotonic failing-paraphrase STE polish keeping verified phrasings' rows locked, with a
//! bounded supervised joint-polish fallback when a failing phrasing shares all of its active rows
//! with passing phrasings (and strict exclusion of held-out validation phrasings from training).

use std::collections::{BTreeSet, HashMap};
use std::time::Instant;

use ngram_database_contract::{PhrasingSuiteRole, PhrasingVerificationRecord};

use crate::coordinator::database::Qwen4NgramCompilerSession;
use crate::error::Qwen4NgramCompilerError;
use crate::fact_compiler::compile_sequence_subset_into_ngram_rows;
use crate::fact_compiler::engram_edit_stage0::pre_open_group_ple_gates_locally;
use crate::fact_compiler::engram_edit_stage2_local::{
    Stage2SolveRequest, solve_secondary_ple_rows_locally,
};
use crate::fact_compiler::engram_edit_stage2_teacher::extract_multi_mode_ple_teacher;
use crate::fact_compiler::optimizer::SubsetCompileRequest;
use crate::target_rows::{PhrasingTrainingSpec, TrainingSequencePlan};

// Cap joint shared-row polish at 2 phrasings so the batch stays in a single `[2, <=52]`
// uncheckpointed 40-layer micro-batch (`<= 104` padded tokens) per optimizer step.
const MAX_JOINT_POLISH_BATCH_PHRASINGS: usize = 2;

pub(crate) struct PolishGroupRequest<'a> {
    pub phrase_key_lower: &'a str,
    pub specs: &'a [PhrasingTrainingSpec],
    pub baseline_map: &'a HashMap<u64, Vec<f32>>,
    pub polish_deadline: Option<Instant>,
    pub max_rounds: usize,
}

impl Qwen4NgramCompilerSession {
    pub(crate) fn run_polish_rounds_for_failures(
        &mut self,
        request: PolishGroupRequest<'_>,
        verifications: &mut [PhrasingVerificationRecord],
        on_progress: &mut impl FnMut(&str),
    ) -> Result<bool, Qwen4NgramCompilerError> {
        let mut mutated_rows =
            self.ensure_primary_phrasing_locked(&request, verifications, on_progress)?;
        let mut locked_rows = collect_locked_supervised_rows(request.specs, verifications);
        for round_index in 0..request.max_rounds {
            self.check_cancelled()?;
            let mut candidates = collect_ordered_secondary_failures(request.specs, verifications);
            if candidates.is_empty()
                || request
                    .polish_deadline
                    .is_some_and(|deadline| Instant::now() >= deadline)
            {
                break;
            }
            while let Some(fail_index) = candidates.first().copied() {
                self.check_cancelled()?;
                candidates.remove(0);
                if verifications[fail_index].passed
                    || request
                        .polish_deadline
                        .is_some_and(|deadline| Instant::now() >= deadline)
                {
                    continue;
                }
                let step_mutated = self.polish_secondary_failure_monotonically(
                    &request,
                    fail_index,
                    round_index,
                    &mut locked_rows,
                    verifications,
                    on_progress,
                )?;
                mutated_rows |= step_mutated;
            }
        }
        Ok(mutated_rows)
    }

    fn ensure_primary_phrasing_locked(
        &mut self,
        request: &PolishGroupRequest<'_>,
        verifications: &mut [PhrasingVerificationRecord],
        on_progress: &mut impl FnMut(&str),
    ) -> Result<bool, Qwen4NgramCompilerError> {
        if !verifications.first().is_some_and(|rec| !rec.passed) {
            return Ok(false);
        }
        let already_locked = collect_locked_supervised_rows(request.specs, verifications);
        let exclusive_primary_rows: Vec<u64> = request.specs[0]
            .active_row_ids
            .iter()
            .copied()
            .filter(|row_id| !already_locked.contains(row_id))
            .collect();
        let (batch_indices, repair_rows) = if !exclusive_primary_rows.is_empty() {
            (vec![0_usize], exclusive_primary_rows)
        } else {
            select_joint_shared_row_repair_batch(request.specs, verifications, 0)
        };
        if repair_rows.is_empty() {
            return Ok(false);
        }
        let mut mutated = false;
        for round_index in 0..request.max_rounds {
            self.check_cancelled()?;
            if verifications[0].passed
                || request
                    .polish_deadline
                    .is_some_and(|deadline| Instant::now() >= deadline)
            {
                break;
            }
            mutated |= self.polish_rows_for_indices(
                request,
                &batch_indices,
                &repair_rows,
                round_index,
                verifications,
                on_progress,
            )?;
        }
        if mutated {
            self.reverify_specs_touching_rows(
                request.specs,
                &batch_indices,
                &repair_rows,
                verifications,
                on_progress,
            )?;
            if verifications[0].passed {
                self.realign_secondary_rows_after_primary_lock(
                    request,
                    verifications,
                    on_progress,
                )?;
            }
        }
        Ok(mutated)
    }

    fn polish_secondary_failure_monotonically(
        &mut self,
        request: &PolishGroupRequest<'_>,
        fail_index: usize,
        round_index: usize,
        locked_rows: &mut BTreeSet<u64>,
        verifications: &mut [PhrasingVerificationRecord],
        on_progress: &mut impl FnMut(&str),
    ) -> Result<bool, Qwen4NgramCompilerError> {
        let exclusive_rows: Vec<u64> = request.specs[fail_index]
            .active_row_ids
            .iter()
            .copied()
            .filter(|row_id| !locked_rows.contains(row_id))
            .collect();
        let (batch_indices, repair_rows) = if !exclusive_rows.is_empty() {
            (vec![fail_index], exclusive_rows)
        } else {
            // Every row of `fail_index` is shared with already-passing phrasings (e.g. "What is X?"
            // sharing entity anchor rows with "what do you know about X"); jointly polish them so
            // passing phrasings remain explicitly supervised and cannot silently regress.
            select_joint_shared_row_repair_batch(request.specs, verifications, fail_index)
        };
        let mutated = self.polish_rows_for_indices(
            request,
            &batch_indices,
            &repair_rows,
            round_index,
            verifications,
            on_progress,
        )?;
        if mutated {
            self.reverify_specs_touching_rows(
                request.specs,
                &batch_indices,
                &repair_rows,
                verifications,
                on_progress,
            )?;
            let edited_primary_anchor = request.specs.first().is_some_and(|primary| {
                primary
                    .active_row_ids
                    .iter()
                    .any(|row_id| repair_rows.contains(row_id))
            });
            if edited_primary_anchor && verifications.first().is_some_and(|rec| rec.passed) {
                self.realign_secondary_rows_after_primary_lock(
                    request,
                    verifications,
                    on_progress,
                )?;
            }
        }
        *locked_rows = collect_locked_supervised_rows(request.specs, verifications);
        Ok(mutated)
    }

    /// Re-transfers failing non-locked secondary rows (such as alternate phrasing prefixes or
    /// terminal follower rows) locally (`< 0.35s`) against the locked `specs[0]` teacher whenever
    /// polish updates the primary phrasing's shared anchor rows.
    fn realign_secondary_rows_after_primary_lock(
        &mut self,
        request: &PolishGroupRequest<'_>,
        verifications: &mut [PhrasingVerificationRecord],
        on_progress: &mut impl FnMut(&str),
    ) -> Result<(), Qwen4NgramCompilerError> {
        let Some(primary_spec) = request.specs.first() else {
            return Ok(());
        };
        let locked_rows = collect_locked_supervised_rows(request.specs, verifications);
        let failing_secondary_specs: Vec<&PhrasingTrainingSpec> = request
            .specs
            .iter()
            .enumerate()
            .skip(1)
            .filter_map(|(spec_index, spec)| {
                (spec.suite_role != PhrasingSuiteRole::GeneratedHeldOut
                    && !verifications[spec_index].passed
                    && spec.expected_reply == primary_spec.expected_reply)
                    .then_some(spec)
            })
            .collect();
        let secondary_rows: Vec<u64> = failing_secondary_specs
            .iter()
            .flat_map(|spec| spec.active_row_ids.iter().copied())
            .filter(|row_id| !locked_rows.contains(row_id))
            .collect::<BTreeSet<u64>>()
            .into_iter()
            .collect();
        if failing_secondary_specs.is_empty() || secondary_rows.is_empty() {
            return Ok(());
        }
        let all_candidate_set: BTreeSet<u64> = request
            .specs
            .iter()
            .filter(|spec| spec.suite_role != PhrasingSuiteRole::GeneratedHeldOut)
            .flat_map(|spec| spec.active_row_ids.iter().copied())
            .collect();
        let all_candidate_vec: Vec<u64> = all_candidate_set.iter().copied().collect();
        let live_all_map = self.read_live_dequantized_rows(&all_candidate_vec)?;
        let weights = self.loaded_weights_rc();
        let teacher = extract_multi_mode_ple_teacher(
            &self.config,
            &weights,
            &self.ngram_store,
            primary_spec,
            &all_candidate_set,
            &live_all_map,
        )?;
        let aligned_rows = solve_secondary_ple_rows_locally(&Stage2SolveRequest {
            config: &self.config,
            weights: &weights,
            ngram_store: &self.ngram_store,
            baseline_unscaled_by_row: request.baseline_map,
            initial_unscaled_by_row: request.baseline_map,
            frozen_with_locked: &live_all_map,
            secondary_specs: &failing_secondary_specs,
            secondary_row_ids: &secondary_rows,
            all_candidate_set: &all_candidate_set,
            teacher: &teacher,
            base_l2_weight: self.compiler_settings.l2_anchor_weight * 0.18,
        })?;
        if aligned_rows.is_empty() {
            return Ok(());
        }
        on_progress(&format!(
            "[polish stage-2] Re-aligned {} secondary N-gram rows to locked primary teacher.",
            aligned_rows.len()
        ));
        self.merge_subset_rows_atomically(
            request.phrase_key_lower,
            &aligned_rows,
            0.95,
            Vec::new(),
        )?;
        self.reverify_specs_touching_rows(
            request.specs,
            &[],
            &secondary_rows,
            verifications,
            on_progress,
        )
    }

    fn reverify_specs_touching_rows(
        &mut self,
        specs: &[PhrasingTrainingSpec],
        already_verified: &[usize],
        touched_rows: &[u64],
        verifications: &mut [PhrasingVerificationRecord],
        on_progress: &mut impl FnMut(&str),
    ) -> Result<(), Qwen4NgramCompilerError> {
        let touched_set: BTreeSet<u64> = touched_rows.iter().copied().collect();
        for (spec_index, spec) in specs.iter().enumerate() {
            if already_verified.contains(&spec_index) {
                continue;
            }
            if spec
                .active_row_ids
                .iter()
                .any(|row_id| touched_set.contains(row_id))
            {
                verifications[spec_index] =
                    self.verify_single_phrasing(spec, spec_index + 1, specs.len(), on_progress)?;
            }
        }
        Ok(())
    }

    fn polish_rows_for_indices(
        &mut self,
        request: &PolishGroupRequest<'_>,
        batch_indices: &[usize],
        repair_rows: &[u64],
        round_index: usize,
        verifications: &mut [PhrasingVerificationRecord],
        on_progress: &mut impl FnMut(&str),
    ) -> Result<bool, Qwen4NgramCompilerError> {
        if repair_rows.is_empty() || batch_indices.is_empty() {
            return Ok(false);
        }
        let mut batch_sequences: Vec<TrainingSequencePlan> =
            Vec::with_capacity(batch_indices.len() * 2);
        for &spec_index in batch_indices {
            let spec = &request.specs[spec_index];
            batch_sequences.push(spec.sequence.clone());
            // Only supervise `thinking_sequence` when direct `Off` recall already passed and
            // `Reasoning: High` alone failed; locking `Off` with 4-lane PLE gate invariance + KL
            // already elicits clean `<think>{reply}</think>{reply}` in half the padded tokens.
            if verifications[spec_index]
                .reply_text
                .starts_with("off(ok=true")
            {
                batch_sequences.push(spec.prior_context_thinking_sequence.clone());
            }
        }
        on_progress(&format!(
            "[polish round {}] Refining {} phrasing(s) across {} N-gram rows…",
            round_index + 1,
            batch_indices.len(),
            repair_rows.len()
        ));
        let live_map = self.read_live_dequantized_rows(repair_rows)?;
        let weights = self.loaded_weights_rc();
        let rep_specs: Vec<&PhrasingTrainingSpec> = batch_indices
            .iter()
            .map(|&spec_index| &request.specs[spec_index])
            .collect();
        let repair_set: BTreeSet<u64> = repair_rows.iter().copied().collect();
        let warm_start_map = pre_open_group_ple_gates_locally(
            &self.config,
            &weights,
            &self.ngram_store,
            &live_map,
            &rep_specs,
            repair_rows,
            &repair_set,
        )?;
        let mut polish_settings = self.compiler_settings;
        polish_settings.optimization_steps = 8 + round_index * 2;
        polish_settings.learning_rate =
            (self.compiler_settings.learning_rate * 0.65).clamp(0.16, 0.24);
        let polish_outcome = compile_sequence_subset_into_ngram_rows(
            SubsetCompileRequest {
                config: &self.config,
                weights: &weights,
                ngram_store: &self.ngram_store,
                baseline_unscaled_by_row: request.baseline_map,
                initial_unscaled_by_row: &warm_start_map,
                aliased_row_to_canonical: None,
                sequences: &batch_sequences,
                preservation_prompt_tokens: None,
                trainable_row_ids: repair_rows,
                settings: polish_settings,
                stage_deadline: request.polish_deadline,
                cancellation: self.cancellation_flag.as_deref(),
            },
            &mut *on_progress,
        )?;
        self.merge_subset_rows_atomically(
            request.phrase_key_lower,
            &polish_outcome.compiled_rows,
            polish_outcome.final_mean_target_probability,
            polish_outcome.step_history,
        )?;
        for &spec_index in batch_indices {
            verifications[spec_index] = self.verify_single_phrasing(
                &request.specs[spec_index],
                spec_index + 1,
                request.specs.len(),
                on_progress,
            )?;
        }
        Ok(true)
    }
}

/// Builds a bounded supervised joint-polish batch `(batch_indices, repair_rows)` when every active
/// row of `fail_index` is already locked by passing phrasings. Never includes `GeneratedHeldOut`.
pub(crate) fn select_joint_shared_row_repair_batch(
    specs: &[PhrasingTrainingSpec],
    verifications: &[PhrasingVerificationRecord],
    fail_index: usize,
) -> (Vec<usize>, Vec<u64>) {
    let Some(fail_spec) = specs.get(fail_index) else {
        return (Vec::new(), Vec::new());
    };
    if fail_spec.suite_role == PhrasingSuiteRole::GeneratedHeldOut
        || fail_spec.active_row_ids.is_empty()
    {
        return (Vec::new(), Vec::new());
    }
    let fail_row_set: BTreeSet<u64> = fail_spec.active_row_ids.iter().copied().collect();
    let mut sharing_peers: Vec<(usize, bool, usize, usize)> = specs
        .iter()
        .enumerate()
        .filter_map(|(spec_index, spec)| {
            if spec_index == fail_index || spec.suite_role == PhrasingSuiteRole::GeneratedHeldOut {
                return None;
            }
            let overlap = spec
                .active_row_ids
                .iter()
                .filter(|row_id| fail_row_set.contains(row_id))
                .count();
            if overlap == 0 {
                return None;
            }
            let is_passed = verifications.get(spec_index).is_some_and(|rec| rec.passed);
            Some((
                spec_index,
                is_passed,
                overlap,
                spec.sequence.full_token_ids.len(),
            ))
        })
        .collect();
    // Prioritize passing peers with the highest row overlap (tie-break: shorter sequence length)
    // so passing phrasings stay explicitly guarded while updating `fail_row_set`.
    sharing_peers.sort_by(|left, right| {
        right
            .1
            .cmp(&left.1)
            .then_with(|| right.2.cmp(&left.2))
            .then_with(|| left.3.cmp(&right.3))
            .then_with(|| left.0.cmp(&right.0))
    });
    let mut batch_indices = vec![fail_index];
    for (peer_index, _, _, _) in sharing_peers
        .into_iter()
        .take(MAX_JOINT_POLISH_BATCH_PHRASINGS.saturating_sub(1))
    {
        batch_indices.push(peer_index);
    }
    batch_indices.sort_unstable();
    let repair_rows: Vec<u64> = fail_row_set.into_iter().collect();
    (batch_indices, repair_rows)
}

pub(crate) fn collect_locked_supervised_rows(
    specs: &[PhrasingTrainingSpec],
    verifications: &[PhrasingVerificationRecord],
) -> BTreeSet<u64> {
    specs
        .iter()
        .zip(verifications)
        .filter(|(spec, rec)| spec.suite_role != PhrasingSuiteRole::GeneratedHeldOut && rec.passed)
        .flat_map(|(spec, _)| spec.active_row_ids.iter().copied())
        .collect()
}

pub(crate) fn collect_ordered_secondary_failures(
    specs: &[PhrasingTrainingSpec],
    verifications: &[PhrasingVerificationRecord],
) -> Vec<usize> {
    let mut failing: Vec<usize> = specs
        .iter()
        .zip(verifications)
        .enumerate()
        .skip(1)
        .filter_map(|(spec_index, (spec, rec))| {
            (spec.suite_role != PhrasingSuiteRole::GeneratedHeldOut && !rec.passed)
                .then_some(spec_index)
        })
        .collect();
    failing.sort_by_key(|&spec_index| specs[spec_index].sequence.answer_start_index);
    failing
}

#[cfg(test)]
mod staged_polish_unit_tests {
    use ngram_database_contract::{PhrasingSuiteRole, PhrasingVerificationRecord};

    use super::{
        collect_locked_supervised_rows, collect_ordered_secondary_failures,
        select_joint_shared_row_repair_batch,
    };
    use crate::target_rows::{PhrasingTrainingSpec, TrainingSequencePlan};

    fn dummy_spec(
        question: &str,
        role: PhrasingSuiteRole,
        active_row_ids: Vec<u64>,
        prompt_len: usize,
    ) -> PhrasingTrainingSpec {
        let plan = TrainingSequencePlan {
            full_token_ids: vec![1; prompt_len + 4],
            answer_start_index: prompt_len,
            description: question.to_owned(),
            extra_gate_invariance_prompts: Vec::new(),
        };
        PhrasingTrainingSpec {
            question_text: question.to_owned(),
            expected_reply: "ans".to_owned(),
            required_answer_values: vec!["ans".to_owned()],
            is_primary: false,
            is_multi_token_entity: true,
            suite_role: role,
            sequence: plan.clone(),
            thinking_sequence: plan.clone(),
            prior_context_thinking_sequence: plan,
            preservation_prompt_tokens: Vec::new(),
            active_row_ids,
        }
    }

    fn record(question: &str, role: PhrasingSuiteRole, passed: bool) -> PhrasingVerificationRecord {
        PhrasingVerificationRecord {
            question: question.to_owned(),
            reply_text: "ans".to_owned(),
            passed,
            suite_role: role,
        }
    }

    #[test]
    fn should_exclude_held_out_phrasings_and_build_joint_repair_batch_when_all_rows_are_shared() {
        let specs = vec![
            dummy_spec(
                "what do you know about X",
                PhrasingSuiteRole::Template,
                vec![10, 11, 20],
                8,
            ),
            dummy_spec("What is X?", PhrasingSuiteRole::Template, vec![10, 11], 6),
            dummy_spec(
                "Explain X.",
                PhrasingSuiteRole::GeneratedHeldOut,
                vec![10, 30],
                7,
            ),
        ];
        let verifications = vec![
            record(
                "what do you know about X",
                PhrasingSuiteRole::Template,
                true,
            ),
            record("What is X?", PhrasingSuiteRole::Template, false),
            record("Explain X.", PhrasingSuiteRole::GeneratedHeldOut, false),
        ];

        // Negative: held-out failure (index 2) must NEVER appear in secondary polish candidates.
        assert_eq!(
            collect_ordered_secondary_failures(&specs, &verifications),
            vec![1]
        );
        assert!(
            select_joint_shared_row_repair_batch(&specs, &verifications, 2)
                .0
                .is_empty()
        );
        // Boundary: out-of-bounds index yields empty batch.
        assert!(
            select_joint_shared_row_repair_batch(&specs, &verifications, 99)
                .0
                .is_empty()
        );

        // Positive: failing template 1 shares 100% of its rows [10, 11] with passing template 0,
        // so joint polish includes both [0, 1] over [10, 11] while keeping held-out 2 excluded.
        let locked = collect_locked_supervised_rows(&specs, &verifications);
        assert!(locked.contains(&10) && locked.contains(&11) && !locked.contains(&30));
        let (batch_indices, repair_rows) =
            select_joint_shared_row_repair_batch(&specs, &verifications, 1);
        assert_eq!(batch_indices, vec![0, 1]);
        assert_eq!(repair_rows, vec![10, 11]);
    }
}
