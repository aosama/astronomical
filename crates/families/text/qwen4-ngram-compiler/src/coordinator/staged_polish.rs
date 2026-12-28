//! Monotonic failing-paraphrase STE polish keeping verified phrasings' rows locked.

use std::collections::{BTreeSet, HashMap};
use std::time::Instant;

use ngram_database_contract::PhrasingVerificationRecord;

use crate::coordinator::database::Qwen4NgramCompilerSession;
use crate::error::Qwen4NgramCompilerError;
use crate::fact_compiler::compile_sequence_subset_into_ngram_rows;
use crate::fact_compiler::engram_edit_stage0::pre_open_group_ple_gates_locally;
use crate::fact_compiler::optimizer::SubsetCompileRequest;
use crate::target_rows::{
    PhrasingTrainingSpec, TrainingSequencePlan, select_repair_batch_indices_excluding,
};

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
        let mut locked_rows = collect_locked_primary_and_passed_rows(request.specs, verifications);
        for round_index in 0..request.max_rounds {
            let mut candidates = collect_ordered_secondary_failures(request.specs, verifications);
            if candidates.is_empty()
                || request
                    .polish_deadline
                    .is_some_and(|deadline| Instant::now() >= deadline)
            {
                break;
            }
            while let Some(fail_index) = candidates.first().copied() {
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
        let already_locked = collect_locked_primary_and_passed_rows(request.specs, verifications);
        let primary_rows: Vec<u64> = request.specs[0]
            .active_row_ids
            .iter()
            .copied()
            .filter(|row_id| !already_locked.contains(row_id))
            .collect();
        if primary_rows.is_empty() {
            return Ok(false);
        }
        let mut mutated = false;
        for round_index in 0..request.max_rounds {
            if verifications[0].passed
                || request
                    .polish_deadline
                    .is_some_and(|deadline| Instant::now() >= deadline)
            {
                break;
            }
            mutated |= self.polish_rows_for_indices(
                request,
                &[0],
                &primary_rows,
                round_index,
                verifications,
                on_progress,
            )?;
        }
        if !mutated {
            return Ok(false);
        }
        let primary_set: BTreeSet<u64> = primary_rows.into_iter().collect();
        for spec_index in 1..request.specs.len() {
            if request.specs[spec_index]
                .active_row_ids
                .iter()
                .any(|row| primary_set.contains(row))
            {
                verifications[spec_index] = self.verify_single_phrasing(
                    &request.specs[spec_index],
                    spec_index + 1,
                    request.specs.len(),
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
        let mutated = if !exclusive_rows.is_empty() {
            let step_mutated = self.polish_rows_for_indices(
                request,
                std::slice::from_ref(&fail_index),
                &exclusive_rows,
                round_index,
                verifications,
                on_progress,
            )?;
            let touched_set: BTreeSet<u64> = exclusive_rows.into_iter().collect();
            for other_index in 1..request.specs.len() {
                if other_index != fail_index
                    && !verifications[other_index].passed
                    && request.specs[other_index]
                        .active_row_ids
                        .iter()
                        .any(|row| touched_set.contains(row))
                {
                    verifications[other_index] = self.verify_single_phrasing(
                        &request.specs[other_index],
                        other_index + 1,
                        request.specs.len(),
                        on_progress,
                    )?;
                }
            }
            step_mutated
        } else {
            let passed_frozen =
                collect_locked_primary_and_passed_rows(request.specs, verifications);
            let shared_batch =
                select_repair_batch_indices_excluding(request.specs, &[fail_index], &passed_frozen);
            let shared_rows: Vec<u64> = shared_batch
                .iter()
                .flat_map(|&spec_index| request.specs[spec_index].active_row_ids.iter().copied())
                .filter(|row_id| !passed_frozen.contains(row_id))
                .collect::<BTreeSet<u64>>()
                .into_iter()
                .collect();
            self.polish_rows_for_indices(
                request,
                &shared_batch,
                &shared_rows,
                round_index,
                verifications,
                on_progress,
            )?
        };
        *locked_rows = collect_locked_primary_and_passed_rows(request.specs, verifications);
        Ok(mutated)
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
        if repair_rows.is_empty() {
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
            "[polish round {}] Refining {} phrasing(s) across {} isolated N-gram rows…",
            round_index + 1,
            batch_indices.len(),
            repair_rows.len()
        ));
        let live_map = self.read_live_dequantized_rows(repair_rows)?;
        let weights = self.loaded_weights_rc();
        let rep_specs: Vec<&PhrasingTrainingSpec> = batch_indices
            .iter()
            .map(|&idx| &request.specs[idx])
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
        polish_settings.optimization_steps = 12 + round_index * 3;
        polish_settings.learning_rate =
            (self.compiler_settings.learning_rate * 0.90).clamp(0.32, 0.48);
        let polish_outcome = compile_sequence_subset_into_ngram_rows(
            SubsetCompileRequest {
                config: &self.config,
                weights: &weights,
                ngram_store: &self.ngram_store,
                baseline_unscaled_by_row: request.baseline_map,
                initial_unscaled_by_row: &warm_start_map,
                aliased_row_to_canonical: None,
                sequences: &batch_sequences,
                preservation_prompt_tokens: request
                    .specs
                    .first()
                    .map(|spec| spec.preservation_prompt_tokens.as_slice()),
                trainable_row_ids: repair_rows,
                settings: polish_settings,
                stage_deadline: request.polish_deadline,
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

fn collect_locked_primary_and_passed_rows(
    specs: &[PhrasingTrainingSpec],
    verifications: &[PhrasingVerificationRecord],
) -> BTreeSet<u64> {
    specs
        .iter()
        .zip(verifications)
        .filter(|(_, rec)| rec.passed)
        .flat_map(|(spec, _)| spec.active_row_ids.iter().copied())
        .collect()
}

fn collect_ordered_secondary_failures(
    specs: &[PhrasingTrainingSpec],
    verifications: &[PhrasingVerificationRecord],
) -> Vec<usize> {
    let mut failing: Vec<usize> = verifications
        .iter()
        .enumerate()
        .skip(1)
        .filter_map(|(spec_index, rec)| (!rec.passed).then_some(spec_index))
        .collect();
    failing.sort_by_key(|&spec_index| specs[spec_index].sequence.answer_start_index);
    failing
}
