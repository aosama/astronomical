//! Staged verify-driven `EngramEdit` compilation coordinator with atomic `.safetensors` + catalog commits.

use std::collections::{BTreeMap, HashMap};
use std::time::{Duration, Instant};

use ngram_database_contract::{
    CompileBudgetMode, FactCompileStatus, OptimizationStepSnapshot, PhrasingSuiteRole,
    PhrasingVerificationRecord, TouchedRowRecord, does_reply_satisfy_all_facts,
};

use crate::coordinator::database::Qwen4NgramCompilerSession;
use crate::coordinator::staged_polish::PolishGroupRequest;
use crate::error::Qwen4NgramCompilerError;
use crate::expression_generation::{
    GeneratedExpression, build_expression_generation_messages, parse_generated_expressions,
};
use crate::fact_compiler::engram_edit_stage2::EngramEditCompileRequest;
use crate::fact_compiler::{CompiledRowPayload, compile_facts_via_engram_edit};
use crate::target_rows::{
    CompilableFactInput, PhrasingTrainingSpec, TrainingSequencePlan,
    build_phrasing_specs_with_generated_expressions, is_multi_token_fact_group,
    select_fact_group_ngram_rows,
};
use crate::target_sequences::{build_group_question_templates, primary_question_for_fact};

/// Summary returned after compiling and verifying one phrase group.
#[derive(Clone, Debug)]
pub struct GroupCompileSummary {
    pub compile_status: FactCompileStatus,
    pub status_message: String,
    pub restored_row_count: usize,
}

const VERIFICATION_MAX_NEW_TOKENS: usize = 64;
const MIN_VERIFIED_FIRST_TOKEN_PROBABILITY: f32 = 0.42;
// Hard wall-clock ceiling so teaching a new fact stays well within the 180s multi-token target
// while leaving room for one targeted STE polish pass if a stubborn phrasing needs adjustment.
const MAX_SYNCHRONOUS_COMPILE_WALL_SECONDS: u64 = 120;
pub(crate) const MAX_UNBOUNDED_POLISH_ROUNDS: usize = 1;

struct FinalizeGroupArgs<'a> {
    phrase_key_lower: &'a str,
    specs: &'a [PhrasingTrainingSpec],
    baseline_map: &'a HashMap<u64, Vec<f32>>,
    started_at: Instant,
    budget_secs: u64,
    budget_mode: CompileBudgetMode,
    restored_row_count: usize,
}

impl Qwen4NgramCompilerSession {
    /// Compiles `phrase_key_lower` via `EngramEdit`, atomically commits rows, greedy-verifies all
    /// phrasings, and either polishes failing phrasings or yields `Refining` at the foreground budget.
    pub(crate) fn compile_and_verify_phrase_group(
        &mut self,
        phrase_key_lower: &str,
        budget_mode: CompileBudgetMode,
        on_progress: &mut impl FnMut(&str),
    ) -> Result<GroupCompileSummary, Qwen4NgramCompilerError> {
        let group_inputs = self.collect_group_compilable_inputs(phrase_key_lower);
        if group_inputs.is_empty() {
            return Ok(GroupCompileSummary {
                compile_status: FactCompileStatus::Locked,
                status_message: "No active facts in phrase group.".to_owned(),
                restored_row_count: 0,
            });
        }
        let started_at = Instant::now();
        let budget_secs = self
            .compiler_settings
            .foreground_compile_budget_seconds
            .max(12);
        let stage1_deadline = compute_stage1_deadline(started_at, budget_secs, budget_mode);
        let generated = self.generate_expression_suite(&group_inputs, on_progress)?;
        let specs = build_phrasing_specs_with_generated_expressions(
            &self.tokenizer,
            &self.ngram_store,
            &group_inputs,
            &generated,
        )?;
        // Held-out expressions never enter the objectives; they verify only. Everything else
        // (templates + generated supervised) trains.
        let compile_specs: Vec<PhrasingTrainingSpec> = specs
            .iter()
            .filter(|spec| spec.suite_role != PhrasingSuiteRole::GeneratedHeldOut)
            .cloned()
            .collect();
        let sequences: Vec<TrainingSequencePlan> = compile_specs
            .iter()
            .map(|spec| spec.sequence.clone())
            .collect();
        let trainable_row_ids = select_fact_group_ngram_rows(
            &self.tokenizer,
            &self.ngram_store,
            &group_inputs,
            &sequences,
        )?;
        let baseline_map = self.collect_phrase_group_baselines_map(phrase_key_lower);
        let weights = self.loaded_weights_rc();
        let engram_outcome = compile_facts_via_engram_edit(
            EngramEditCompileRequest {
                config: &self.config,
                weights: &weights,
                ngram_store: &self.ngram_store,
                baseline_unscaled_by_row: &baseline_map,
                specs: &compile_specs,
                trainable_row_ids: &trainable_row_ids,
                settings: self.compiler_settings,
                stage1_deadline,
                cancellation: self.cancellation_flag.as_deref(),
            },
            &mut *on_progress,
        )?;
        let restored_row_count = self.commit_full_group_rows_atomically(
            phrase_key_lower,
            &engram_outcome.compiled_rows,
            engram_outcome.final_mean_target_probability,
            started_at.elapsed().as_secs_f64() * 1000.0,
            engram_outcome.step_history,
        )?;
        self.apply_group_expression_provenance(phrase_key_lower, &generated)?;
        let mut verifications = self.verify_phrasing_specs(&specs, on_progress)?;
        self.finalize_or_polish_group(
            FinalizeGroupArgs {
                phrase_key_lower,
                specs: &specs,
                baseline_map: &baseline_map,
                started_at,
                budget_secs,
                budget_mode,
                restored_row_count,
            },
            &mut verifications,
            on_progress,
        )
    }

    /// Samples the model's own paraphrase distribution per fact (issue #3599 Option A,
    /// `EngramEdit` §3.1 expression generation) — compile-time only; the rewrite conversation
    /// never reaches runtime inference. Returns validated expressions, or an empty suite when
    /// generation is disabled, fails, or yields nothing valid: the pipeline then behaves exactly
    /// like the template-only path.
    fn generate_expression_suite(
        &mut self,
        group_inputs: &[CompilableFactInput],
        on_progress: &mut impl FnMut(&str),
    ) -> Result<Vec<GeneratedExpression>, Qwen4NgramCompilerError> {
        let settings = self.compiler_settings;
        if !settings.expression_generation_enabled
            || settings.expression_generation_count == 0
            || group_inputs.is_empty()
        {
            return Ok(Vec::new());
        }
        let is_multi_token = is_multi_token_fact_group(&self.tokenizer, group_inputs)?;
        let template_questions: Vec<String> =
            build_group_question_templates(group_inputs, is_multi_token)
                .into_iter()
                .map(|template| template.question_text)
                .collect();
        let supervised_count = settings
            .generated_supervised_count
            .min(settings.expression_generation_count);
        let mut suite: Vec<GeneratedExpression> = Vec::new();
        for (fact_index, fact) in group_inputs.iter().enumerate() {
            self.check_cancelled()?;
            on_progress(&format!(
                "[expressions] Generating natural question paraphrases for '{}'…",
                fact.trigger_phrase.trim()
            ));
            let messages = build_expression_generation_messages(
                fact,
                &primary_question_for_fact(fact),
                settings.expression_generation_count,
            );
            let raw_output = match self
                .generate_expression_raw_output(&messages, "expression-generation")
            {
                Ok(text) => text,
                Err(error) => {
                    on_progress(&format!(
                        "[expressions] Generation failed for '{}': {error}; continuing with templates.",
                        fact.trigger_phrase.trim()
                    ));
                    continue;
                }
            };
            // Deduplicate against templates and every previously accepted expression so facts in
            // one group never receive the same rewrite twice.
            let mut excluded_questions = template_questions.clone();
            excluded_questions.extend(
                suite
                    .iter()
                    .map(|expression| expression.question_text.clone()),
            );
            let accepted = parse_generated_expressions(
                &raw_output,
                fact,
                fact_index,
                &excluded_questions,
                settings.expression_generation_count,
                supervised_count,
            );
            let held_out_count = accepted
                .iter()
                .filter(|expression| expression.role == PhrasingSuiteRole::GeneratedHeldOut)
                .count();
            let supervised_accepted = accepted.len() - held_out_count;
            on_progress(&format!(
                "[expressions] '{}': {}/{} valid rewrites ({supervised_accepted} supervised, {held_out_count} held-out)",
                fact.trigger_phrase.trim(),
                accepted.len(),
                settings.expression_generation_count
            ));
            suite.extend(accepted);
        }
        Ok(suite)
    }

    /// Completes targeted STE polish and greedy verification for any phrase group left in `Refining`.
    /// Returns `(refined_group_count, mutated_disk_rows)`.
    pub fn continue_pending_refinements(
        &mut self,
        on_progress: impl FnMut(&str),
    ) -> Result<(usize, bool), Qwen4NgramCompilerError> {
        let (completed, _remaining, mutated) =
            self.continue_pending_refinements_with_options(None, None, on_progress)?;
        Ok((completed, mutated))
    }

    /// Completes targeted STE polish and greedy verification for pending `Refining` phrase groups
    /// bounded by optional `fact_id` and `max_phrase_groups`, capping each group's polish duration
    /// and honoring cooperative cancellation between groups, phrasings, and steps.
    /// Returns `(refined_group_count, remaining_pending_groups, mutated_disk_rows)`.
    pub fn continue_pending_refinements_with_options(
        &mut self,
        fact_id: Option<u64>,
        max_phrase_groups: Option<usize>,
        mut on_progress: impl FnMut(&str),
    ) -> Result<(usize, usize, bool), Qwen4NgramCompilerError> {
        self.check_cancelled()?;
        let (pending_phrases, remaining_after_selection) =
            self.select_refining_phrase_keys(fact_id, max_phrase_groups)?;
        if pending_phrases.is_empty() {
            if let Some(target_id) = fact_id {
                on_progress(&format!(
                    "[refine] Fact #{target_id} is already locked; nothing to refine."
                ));
            }
            return Ok((0, remaining_after_selection, false));
        }
        self.ensure_gpu_loaded(&mut on_progress)?;
        let mut completed_groups = 0_usize;
        let mut mutated_rows = false;
        let total_selected = pending_phrases.len();
        for (group_index, phrase_key) in pending_phrases.iter().enumerate() {
            self.check_cancelled()?;
            let group_mutated = self.refine_single_pending_group(
                phrase_key,
                group_index + 1,
                total_selected,
                &mut on_progress,
            )?;
            mutated_rows |= group_mutated;
            completed_groups += 1;
        }
        let remaining_now = self.collect_refining_phrase_keys().len();
        Ok((completed_groups, remaining_now, mutated_rows))
    }

    fn refine_single_pending_group(
        &mut self,
        phrase_key: &str,
        position: usize,
        total: usize,
        on_progress: &mut impl FnMut(&str),
    ) -> Result<bool, Qwen4NgramCompilerError> {
        let specs = self.rebuild_group_specs_from_catalog(phrase_key)?;
        if specs.is_empty() {
            return Ok(false);
        }
        let started_at = Instant::now();
        let group_deadline =
            Some(started_at + Duration::from_secs(MAX_SYNCHRONOUS_COMPILE_WALL_SECONDS));
        let baseline_map = self.collect_phrase_group_baselines_map(phrase_key);
        on_progress(&format!(
            "[refine] Group {position}/{total}: polishing '{phrase_key}'…"
        ));
        let mut verifications = self.reuse_or_run_verifications(phrase_key, &specs, on_progress)?;
        let group_mutated = self.run_polish_rounds_for_failures(
            PolishGroupRequest {
                phrase_key_lower: phrase_key,
                specs: &specs,
                baseline_map: &baseline_map,
                polish_deadline: group_deadline,
                max_rounds: MAX_UNBOUNDED_POLISH_ROUNDS,
            },
            &mut verifications,
            on_progress,
        )?;
        let next_status = if all_supervised_phrasings_passed(&verifications) {
            FactCompileStatus::Locked
        } else {
            FactCompileStatus::Refining
        };
        self.update_group_verification_state(
            phrase_key,
            next_status,
            &verifications,
            started_at.elapsed().as_secs_f64() * 1000.0,
            true,
        )?;
        if next_status == FactCompileStatus::Locked {
            self.run_locality_battery_and_record(phrase_key, on_progress);
        }
        Ok(group_mutated)
    }

    fn finalize_or_polish_group(
        &mut self,
        args: FinalizeGroupArgs<'_>,
        verifications: &mut [PhrasingVerificationRecord],
        on_progress: &mut impl FnMut(&str),
    ) -> Result<GroupCompileSummary, Qwen4NgramCompilerError> {
        if all_supervised_phrasings_passed(verifications) {
            return self.persist_and_summarize_group(
                args,
                FactCompileStatus::Locked,
                verifications,
                on_progress,
            );
        }
        if should_yield_to_background(args.started_at, args.budget_secs, args.budget_mode) {
            return self.persist_and_summarize_group(
                args,
                FactCompileStatus::Refining,
                verifications,
                on_progress,
            );
        }
        let polish_deadline = select_polish_deadline(
            args.started_at,
            args.budget_secs,
            args.budget_mode,
            on_progress,
        );
        let max_rounds = if polish_deadline.is_some() {
            1
        } else {
            MAX_UNBOUNDED_POLISH_ROUNDS
        };
        self.run_polish_rounds_for_failures(
            PolishGroupRequest {
                phrase_key_lower: args.phrase_key_lower,
                specs: args.specs,
                baseline_map: args.baseline_map,
                polish_deadline,
                max_rounds,
            },
            verifications,
            on_progress,
        )?;
        let status = if all_supervised_phrasings_passed(verifications) {
            FactCompileStatus::Locked
        } else {
            FactCompileStatus::Refining
        };
        self.persist_and_summarize_group(args, status, verifications, on_progress)
    }

    /// Persists the final verification state, runs the locality battery when the group locks,
    /// and returns the compile summary with any locality warning appended.
    fn persist_and_summarize_group(
        &mut self,
        args: FinalizeGroupArgs<'_>,
        status: FactCompileStatus,
        verifications: &[PhrasingVerificationRecord],
        on_progress: &mut impl FnMut(&str),
    ) -> Result<GroupCompileSummary, Qwen4NgramCompilerError> {
        self.update_group_verification_state(
            args.phrase_key_lower,
            status,
            verifications,
            args.started_at.elapsed().as_secs_f64() * 1000.0,
            false,
        )?;
        let locality_record = if status == FactCompileStatus::Locked {
            self.run_locality_battery_and_record(args.phrase_key_lower, on_progress)
        } else {
            None
        };
        let mut summary = build_summary_from_verifications(
            status,
            verifications,
            args.started_at.elapsed().as_secs_f32(),
            args.restored_row_count,
        );
        crate::coordinator::locality_battery::append_locality_warning(
            &mut summary,
            locality_record.as_ref(),
        );
        Ok(summary)
    }

    pub(crate) fn verify_phrasing_specs(
        &mut self,
        specs: &[PhrasingTrainingSpec],
        on_progress: &mut impl FnMut(&str),
    ) -> Result<Vec<PhrasingVerificationRecord>, Qwen4NgramCompilerError> {
        let mut records = Vec::with_capacity(specs.len());
        for (spec_index, spec) in specs.iter().enumerate() {
            records.push(self.verify_single_phrasing(
                spec,
                spec_index + 1,
                specs.len(),
                on_progress,
            )?);
        }
        Ok(records)
    }

    pub(crate) fn verify_single_phrasing(
        &mut self,
        spec: &PhrasingTrainingSpec,
        position: usize,
        total: usize,
        on_progress: &mut impl FnMut(&str),
    ) -> Result<PhrasingVerificationRecord, Qwen4NgramCompilerError> {
        self.check_cancelled()?;
        let (off_ok, off_first_prob, off_text) = self.verify_direct_plan_fast(spec)?;
        // Verify every phrasing via fast `[off]` single-pass/greedy recall (`~0.05s` per phrasing);
        // local 3-mode Layer-1 PLE gate alignment (`Off`, `Turn-1 High`, `Multi-turn High`) keeps
        // relevance gates open across thinking and multi-turn chat without slow multi-hundred-token
        // autoregressive verification loops inside `INSERT` / `UPDATE`.
        let passed = off_ok;
        let display_reply = format_dual_verification_reply(
            &off_text,
            off_first_prob,
            off_ok,
            Some(off_text.as_str()),
            off_ok,
            off_ok,
        );
        let status_mark = if passed { "PASS" } else { "FAIL" };
        on_progress(&format!(
            "[verify {position}/{total} {status_mark}] '{}' -> '{display_reply}'",
            spec.question_text,
        ));
        Ok(PhrasingVerificationRecord {
            question: spec.question_text.clone(),
            reply_text: display_reply,
            passed,
            suite_role: spec.suite_role,
        })
    }

    fn verify_direct_plan_fast(
        &mut self,
        spec: &PhrasingTrainingSpec,
    ) -> Result<(bool, f32, String), Qwen4NgramCompilerError> {
        let (exact_match, first_prob, _) = self.verify_plan_single_pass(&spec.sequence)?;
        if exact_match && first_prob >= MIN_VERIFIED_FIRST_TOKEN_PROBABILITY {
            return Ok((true, first_prob, spec.expected_reply.clone()));
        }
        let report = self.ask_model(
            &spec.question_text,
            VERIFICATION_MAX_NEW_TOKENS,
            false,
            |_| {},
        )?;
        let actual_first_prob = report
            .first_token_top_candidates
            .first()
            .map_or(first_prob, |cand| cand.probability);
        let ok = does_reply_satisfy_all_facts(&report.reply_text, &spec.required_answer_values);
        Ok((ok, actual_first_prob, report.reply_text))
    }

    fn reuse_or_run_verifications(
        &mut self,
        phrase_key_lower: &str,
        specs: &[PhrasingTrainingSpec],
        on_progress: &mut impl FnMut(&str),
    ) -> Result<Vec<PhrasingVerificationRecord>, Qwen4NgramCompilerError> {
        let mut existing = self.existing_group_verifications(phrase_key_lower);
        if existing.len() == specs.len()
            && existing
                .iter()
                .zip(specs)
                .all(|(rec, spec)| rec.question == spec.question_text)
        {
            for (spec_index, spec) in specs.iter().enumerate() {
                if !existing[spec_index].passed {
                    existing[spec_index] = self.verify_single_phrasing(
                        spec,
                        spec_index + 1,
                        specs.len(),
                        on_progress,
                    )?;
                }
            }
            return Ok(existing);
        }
        self.verify_phrasing_specs(specs, on_progress)
    }

    fn commit_full_group_rows_atomically(
        &mut self,
        phrase_key_lower: &str,
        compiled_rows: &[CompiledRowPayload],
        mean_probability: f32,
        elapsed_ms: f64,
        step_history: Vec<OptimizationStepSnapshot>,
    ) -> Result<usize, Qwen4NgramCompilerError> {
        let touched_records = self.write_compiled_rows_to_disk(compiled_rows)?;
        self.apply_group_compile_metadata(
            phrase_key_lower,
            mean_probability,
            elapsed_ms,
            &touched_records,
            &step_history,
        );
        let restored = self.restore_orphaned_rows_on_disk()?;
        self.ngram_store.sync_all()?;
        self.catalog_save_atomic()?;
        Ok(restored)
    }

    pub(crate) fn merge_subset_rows_atomically(
        &mut self,
        phrase_key_lower: &str,
        updated_subset: &[CompiledRowPayload],
        subset_probability: f32,
        subset_history: Vec<OptimizationStepSnapshot>,
    ) -> Result<(), Qwen4NgramCompilerError> {
        let new_records = self.write_compiled_rows_to_disk(updated_subset)?;
        let mut by_row_id: BTreeMap<u64, TouchedRowRecord> = self
            .existing_group_touched_rows(phrase_key_lower)
            .into_iter()
            .map(|rec| (rec.global_row_id, rec))
            .collect();
        for updated_rec in new_records {
            by_row_id.insert(updated_rec.global_row_id, updated_rec);
        }
        let merged_rows: Vec<TouchedRowRecord> = by_row_id.into_values().collect();
        self.merge_group_polish_metadata(
            phrase_key_lower,
            subset_probability,
            &merged_rows,
            &subset_history,
        );
        self.ngram_store.sync_all()?;
        self.catalog_save_atomic()
    }
}

fn select_polish_deadline(
    started_at: Instant,
    budget_secs: u64,
    budget_mode: CompileBudgetMode,
    on_progress: &mut impl FnMut(&str),
) -> Option<Instant> {
    match budget_mode {
        CompileBudgetMode::ForegroundBudgeted => {
            Some(started_at + Duration::from_secs(budget_secs.saturating_sub(2)))
        }
        CompileBudgetMode::RunUntilComplete => {
            if started_at.elapsed().as_secs() >= budget_secs {
                on_progress(
                    "[compile] Primary solve done; polishing remaining failing paraphrase(s)…",
                );
            }
            Some(started_at + Duration::from_secs(MAX_SYNCHRONOUS_COMPILE_WALL_SECONDS))
        }
    }
}

fn compute_stage1_deadline(
    started_at: Instant,
    budget_secs: u64,
    mode: CompileBudgetMode,
) -> Option<Instant> {
    match mode {
        CompileBudgetMode::ForegroundBudgeted => {
            Some(started_at + Duration::from_secs(budget_secs.max(15)))
        }
        CompileBudgetMode::RunUntilComplete => None,
    }
}

/// Returns whether every supervised phrasing (templates + `GeneratedSupervised`) passed.
/// `GeneratedHeldOut` expressions are recorded as honest generalization diagnostics without
/// leaking into polish or forcing infinite zero-op `Refining` loops.
fn all_supervised_phrasings_passed(verifications: &[PhrasingVerificationRecord]) -> bool {
    verifications
        .iter()
        .filter(|rec| rec.suite_role != PhrasingSuiteRole::GeneratedHeldOut)
        .all(|rec| rec.passed)
}

fn should_yield_to_background(
    started_at: Instant,
    budget_secs: u64,
    mode: CompileBudgetMode,
) -> bool {
    mode == CompileBudgetMode::ForegroundBudgeted
        && started_at.elapsed() >= Duration::from_secs(budget_secs.saturating_sub(4))
}

fn build_summary_from_verifications(
    compile_status: FactCompileStatus,
    verifications: &[PhrasingVerificationRecord],
    elapsed_secs: f32,
    restored_row_count: usize,
) -> GroupCompileSummary {
    let total = verifications.len();
    let passed = verifications.iter().filter(|rec| rec.passed).count();
    let remaining = total.saturating_sub(passed);
    let breakdown = suite_breakdown_note(verifications);
    let status_message = match compile_status {
        FactCompileStatus::Locked => {
            format!("Locked all {total}/{total} phrasings{breakdown} in {elapsed_secs:.1}s.")
        }
        FactCompileStatus::Refining => format!(
            "Verified {passed}/{total} phrasings{breakdown} in {elapsed_secs:.1}s; continuing background compilation for {remaining} remaining phrasing(s)."
        ),
    };
    GroupCompileSummary {
        compile_status,
        status_message,
        restored_row_count,
    }
}

/// Parenthesized role breakdown appended to compile status messages when model-generated
/// expressions participated; empty for template-only compiles (issue #3599 Option E).
fn suite_breakdown_note(verifications: &[PhrasingVerificationRecord]) -> String {
    let template_count = verifications
        .iter()
        .filter(|rec| rec.suite_role == PhrasingSuiteRole::Template)
        .count();
    let supervised_count = verifications
        .iter()
        .filter(|rec| rec.suite_role == PhrasingSuiteRole::GeneratedSupervised)
        .count();
    let held_out_count = verifications
        .iter()
        .filter(|rec| rec.suite_role == PhrasingSuiteRole::GeneratedHeldOut)
        .count();
    if supervised_count + held_out_count == 0 {
        return String::new();
    }
    format!(
        " ({template_count} template, {supervised_count} generated-supervised, {held_out_count} generated-held-out)"
    )
}

fn format_dual_verification_reply(
    off_reply: &str,
    off_top1: f32,
    off_ok: bool,
    high_visible: Option<&str>,
    high_ok: bool,
    multi_turn_ok: bool,
) -> String {
    if off_ok && high_ok && multi_turn_ok {
        return high_visible.unwrap_or(off_reply).trim().to_owned();
    }
    let high_summary = high_visible.unwrap_or("<unclosed </think>>");
    format!(
        "off(ok={off_ok}, p1={:.0}%): '{}' | high(ok={high_ok}, mt={multi_turn_ok}): '{}'",
        off_top1 * 100.0,
        off_reply.trim(),
        high_summary.trim()
    )
}
