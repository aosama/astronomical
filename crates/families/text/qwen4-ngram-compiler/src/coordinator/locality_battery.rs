//! Locality regression battery (issue #3599 Option D): after a phrase group locks, re-probe
//! previously locked facts whose N-gram rows intersect the new commit's rows — the only channel
//! through which one fact's compile can damage another. The result is recorded in the catalog so
//! interference is measured at commit time instead of surfacing later in chat.
//!
//! Selection and comparison are pure functions (unit-tested without a GPU); the session runner
//! rebuilds each candidate group's specs from the catalog (templates + recorded provenance) and
//! re-probes them with the existing fast single-pass verification.

use std::collections::BTreeSet;

use ngram_database_contract::{
    FactCompileStatus, LocalityCheckRecord, LocalityRegression, PhrasingVerificationRecord,
    StoredNgramFact,
};

use crate::coordinator::database::Qwen4NgramCompilerSession;
use crate::coordinator::staged_compile::GroupCompileSummary;
use crate::error::Qwen4NgramCompilerError;
use crate::expression_generation::expression_suite_from_provenance;
use crate::target_rows::{PhrasingTrainingSpec, build_phrasing_specs_with_generated_expressions};

/// Safety valve: at most this many candidate fact groups are re-probed per battery run so a
/// crowded catalog cannot turn the battery into a multi-minute foreground stall. Catalog order
/// keeps the choice deterministic; the record's `completed` flag reports the cap honestly.
const MAX_LOCALITY_PROBE_FACTS: usize = 8;

/// Selects one representative fact ID per previously locked phrase group (excluding the
/// committed group itself) whose touched N-gram rows intersect the rows the new commit wrote —
/// the only channel through which one fact's compile can damage another. Deduplicating by phrase
/// group avoids re-probing multi-fact groups twice, while catalog order keeps selection
/// deterministic.
#[must_use]
pub(crate) fn select_interference_candidates(
    facts: &[StoredNgramFact],
    committed_phrase_key: &str,
    committed_touched_rows: &[u64],
) -> Vec<u64> {
    if committed_touched_rows.is_empty() {
        return Vec::new();
    }
    let committed_rows: BTreeSet<u64> = committed_touched_rows.iter().copied().collect();
    let mut seen_phrase_keys: BTreeSet<String> = BTreeSet::new();
    let mut candidate_ids = Vec::new();
    for entry in facts {
        let phrase_key_lower = entry.fact.trigger_phrase().to_ascii_lowercase();
        if phrase_key_lower.eq_ignore_ascii_case(committed_phrase_key)
            || entry.compile_status != FactCompileStatus::Locked
            || !entry
                .touched_rows
                .iter()
                .any(|row| committed_rows.contains(&row.global_row_id))
        {
            continue;
        }
        if seen_phrase_keys.insert(phrase_key_lower) {
            candidate_ids.push(entry.id);
        }
    }
    candidate_ids
}

/// Compares each probed candidate group's fresh verifications against its stored records
/// positionally — the same alignment `reuse_or_run_verifications` relies on — guarded by
/// question equality: a stored passing phrasing that now fails is a regression. Comparison
/// stops at the first question mismatch or when the probe list runs short, so a drifted or
/// truncated suite never fabricates a regression.
#[must_use]
pub(crate) fn collect_regressions(
    probed: &[(u64, Vec<PhrasingVerificationRecord>)],
    stored_facts: &[StoredNgramFact],
) -> Vec<LocalityRegression> {
    let mut regressions = Vec::new();
    for (fact_id, current_records) in probed {
        let Some(stored_fact) = stored_facts.iter().find(|entry| entry.id == *fact_id) else {
            continue;
        };
        for (index, stored_record) in stored_fact.verified_phrasings.iter().enumerate() {
            let Some(current_record) = current_records.get(index) else {
                break;
            };
            if stored_record.question != current_record.question {
                break;
            }
            if stored_record.passed && !current_record.passed {
                regressions.push(LocalityRegression {
                    fact_id: *fact_id,
                    question: stored_record.question.clone(),
                });
            }
        }
    }
    regressions
}

/// Appends the locality battery outcome to a compile summary when the run detected interference
/// or could not complete; clean, absent, or non-locked runs leave the message untouched.
pub(crate) fn append_locality_warning(
    summary: &mut GroupCompileSummary,
    record: Option<&LocalityCheckRecord>,
) {
    let Some(record) = record else {
        return;
    };
    if record.regressions.is_empty() {
        if !record.completed {
            summary.status_message = format!(
                "{} Locality battery incomplete — re-check with `astronomical ngram refine`.",
                summary.status_message
            );
        }
        return;
    }
    let mut regressed_fact_ids: Vec<u64> = Vec::new();
    for regression in &record.regressions {
        if !regressed_fact_ids.contains(&regression.fact_id) {
            regressed_fact_ids.push(regression.fact_id);
        }
    }
    let fact_list = regressed_fact_ids
        .iter()
        .map(|fact_id| format!("#{fact_id}"))
        .collect::<Vec<_>>()
        .join(", ");
    summary.status_message = format!(
        "{} Locality regression: {} previously locked phrasing(s) on fact(s) {fact_list} now fail — this commit shares N-gram rows with them; inspect with `astronomical ngram probe`, re-check with `astronomical ngram refine`, or revert the new group with `astronomical ngram delete`.",
        summary.status_message,
        record.regressions.len()
    );
}

impl Qwen4NgramCompilerSession {
    /// Runs the locality battery for `phrase_key_lower`'s just-committed rows and records the
    /// result on the group's catalog facts. Returns `None` only when the battery itself could
    /// not run; per-candidate probe errors skip that candidate without failing the commit.
    pub(crate) fn run_locality_battery_and_record(
        &mut self,
        phrase_key_lower: &str,
        on_progress: &mut impl FnMut(&str),
    ) -> Option<LocalityCheckRecord> {
        let committed_rows: Vec<u64> = self
            .existing_group_touched_rows(phrase_key_lower)
            .into_iter()
            .map(|record| record.global_row_id)
            .collect();
        let candidate_ids =
            select_interference_candidates(&self.catalog.facts, phrase_key_lower, &committed_rows);
        let (probed, completed) = self.probe_interference_candidates(&candidate_ids, on_progress);
        let regressions = collect_regressions(&probed, &self.catalog.facts);
        let record = LocalityCheckRecord {
            probed_fact_ids: probed.iter().map(|(id, _)| *id).collect(),
            regressions,
            completed,
        };
        if let Err(error) = self.apply_group_locality_check(phrase_key_lower, &record) {
            on_progress(&format!(
                "[locality] Could not persist the battery record ({error}); the commit itself is unaffected."
            ));
        }
        on_progress(&format!(
            "[locality] Battery probed {} candidate fact group(s); {} regression(s){}",
            record.probed_fact_ids.len(),
            record.regressions.len(),
            if completed { "" } else { " (incomplete)" }
        ));
        Some(record)
    }

    fn probe_interference_candidates(
        &mut self,
        candidate_ids: &[u64],
        on_progress: &mut impl FnMut(&str),
    ) -> (Vec<(u64, Vec<PhrasingVerificationRecord>)>, bool) {
        let mut probed: Vec<(u64, Vec<PhrasingVerificationRecord>)> = Vec::new();
        let mut completed = candidate_ids.len() <= MAX_LOCALITY_PROBE_FACTS;
        for &fact_id in candidate_ids.iter().take(MAX_LOCALITY_PROBE_FACTS) {
            let Some(candidate_phrase_key) = self
                .catalog
                .facts
                .iter()
                .find(|entry| entry.id == fact_id)
                .map(|entry| entry.fact.trigger_phrase().to_ascii_lowercase())
            else {
                completed = false;
                continue;
            };
            match self.reverify_candidate_group(&candidate_phrase_key, on_progress) {
                Ok(records) => probed.push((fact_id, records)),
                Err(error) => {
                    completed = false;
                    on_progress(&format!(
                        "[locality] Candidate fact #{fact_id} could not be re-probed ({error}); battery continues."
                    ));
                }
            }
        }
        (probed, completed)
    }

    /// Rebuilds the exact phrasing suite recorded for `phrase_key_lower` (templates plus stored
    /// expression-suite provenance, with no fresh generation) so refinement and locality re-probes
    /// share one deterministic spec builder.
    pub(crate) fn rebuild_group_specs_from_catalog(
        &self,
        phrase_key_lower: &str,
    ) -> Result<Vec<PhrasingTrainingSpec>, Qwen4NgramCompilerError> {
        let group_inputs = self.collect_group_compilable_inputs(phrase_key_lower);
        if group_inputs.is_empty() {
            return Ok(Vec::new());
        }
        let provenances = self.group_expression_provenances(phrase_key_lower);
        let generated = expression_suite_from_provenance(&group_inputs, &provenances);
        build_phrasing_specs_with_generated_expressions(
            &self.tokenizer,
            &self.ngram_store,
            &group_inputs,
            &generated,
        )
    }

    /// Rebuilds one candidate group's specs from the catalog (templates + recorded provenance)
    /// and re-probes every phrasing against the live rows written by the new commit.
    fn reverify_candidate_group(
        &mut self,
        phrase_key_lower: &str,
        on_progress: &mut impl FnMut(&str),
    ) -> Result<Vec<PhrasingVerificationRecord>, Qwen4NgramCompilerError> {
        let specs = self.rebuild_group_specs_from_catalog(phrase_key_lower)?;
        self.verify_phrasing_specs(&specs, on_progress)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ngram_database_contract::{FactInputShape, PhrasingSuiteRole, TouchedRowRecord};

    fn test_fact(
        id: u64,
        entity: &str,
        status: FactCompileStatus,
        rows: &[u64],
        verified: &[(&str, bool)],
    ) -> StoredNgramFact {
        StoredNgramFact {
            id,
            fact: FactInputShape::Triple {
                entity: entity.to_owned(),
                relation: "capital".to_owned(),
                value: "Aurelia".to_owned(),
            },
            revision: 1,
            target_probability: 0.9,
            compile_elapsed_ms: 100.0,
            compile_status: status,
            verified_phrasings: verified
                .iter()
                .map(|(question, passed)| verification(question, *passed))
                .collect(),
            expression_provenance: None,
            locality_check: None,
            polish_attempts: 0,
            touched_rows: rows
                .iter()
                .map(|&row| TouchedRowRecord {
                    global_row_id: row,
                    shard_index: 0,
                    shard_local_row: row,
                    shard_file_name: "model.safetensors".to_owned(),
                    weight_file_offset: 0,
                    pre_insert_sha256: String::new(),
                    active_sha256: String::new(),
                })
                .collect(),
            step_history: Vec::new(),
        }
    }

    fn verification(question: &str, passed: bool) -> PhrasingVerificationRecord {
        PhrasingVerificationRecord {
            question: question.to_owned(),
            reply_text: String::new(),
            passed,
            suite_role: PhrasingSuiteRole::Template,
        }
    }

    #[test]
    fn should_select_only_locked_facts_sharing_committed_rows() {
        let facts = [
            test_fact(1, "Kakeya", FactCompileStatus::Locked, &[10], &[]),
            test_fact(2, "Rust", FactCompileStatus::Locked, &[20], &[]),
            test_fact(3, "MLX", FactCompileStatus::Refining, &[10], &[]),
            test_fact(4, "Valdoria", FactCompileStatus::Locked, &[10], &[]),
            test_fact(5, "Ramsey", FactCompileStatus::Locked, &[10, 30], &[]),
        ];
        let candidates = select_interference_candidates(&facts, "valdoria", &[10]);
        assert_eq!(candidates, vec![1, 5]);
    }

    #[test]
    fn should_select_no_candidates_without_committed_rows_or_overlap() {
        let facts = [test_fact(
            1,
            "Valdoria",
            FactCompileStatus::Locked,
            &[10],
            &[],
        )];
        assert!(select_interference_candidates(&facts, "rust", &[]).is_empty());
        assert!(select_interference_candidates(&facts, "rust", &[99]).is_empty());
    }

    #[test]
    fn should_report_positional_regressions_with_question_guard() {
        let stored = [test_fact(
            7,
            "Rust",
            FactCompileStatus::Locked,
            &[10],
            &[("q1", true), ("q2", false), ("q3", true)],
        )];
        // q1 regressed; q2 was already failing (not a regression); q3 still passes.
        let probed = vec![(
            7_u64,
            vec![
                verification("q1", false),
                verification("q2", false),
                verification("q3", true),
            ],
        )];
        let regressions = collect_regressions(&probed, &stored);
        assert_eq!(regressions.len(), 1);
        assert_eq!(regressions[0].fact_id, 7);
        assert_eq!(regressions[0].question, "q1");
    }

    #[test]
    fn should_stop_comparison_at_question_mismatch_or_short_probe() {
        let stored = [test_fact(
            7,
            "Rust",
            FactCompileStatus::Locked,
            &[10],
            &[("q1", true), ("q2", true)],
        )];
        // Question drift at index 1: comparison stops; q2's stored pass is not compared.
        let drifted = vec![(
            7_u64,
            vec![verification("q1", true), verification("other", false)],
        )];
        assert!(collect_regressions(&drifted, &stored).is_empty());
        // Short probe list: nothing beyond the available records is compared.
        let short = vec![(7_u64, vec![verification("q1", false)])];
        let regressions = collect_regressions(&short, &stored);
        assert_eq!(regressions.len(), 1);
        assert_eq!(regressions[0].question, "q1");
    }

    #[test]
    fn should_ignore_regressions_for_facts_missing_from_the_catalog() {
        let stored: [StoredNgramFact; 0] = [];
        let probed = vec![(99_u64, vec![verification("q1", false)])];
        assert!(collect_regressions(&probed, &stored).is_empty());
    }

    #[test]
    fn should_deduplicate_candidates_within_the_same_phrase_group() {
        let facts = [
            test_fact(1, "Rust", FactCompileStatus::Locked, &[10], &[]),
            test_fact(2, "rust", FactCompileStatus::Locked, &[10], &[]),
            test_fact(3, "Kakeya", FactCompileStatus::Locked, &[10], &[]),
        ];
        assert_eq!(
            select_interference_candidates(&facts, "ramsey", &[10]),
            vec![1, 3]
        );
    }

    #[test]
    fn should_append_locality_warning_only_for_incomplete_or_regressed_runs() {
        let mut clean_summary = GroupCompileSummary {
            compile_status: FactCompileStatus::Locked,
            status_message: "Locked all 4/4 phrasings in 12.0s.".to_owned(),
            restored_row_count: 0,
        };
        append_locality_warning(&mut clean_summary, None);
        append_locality_warning(
            &mut clean_summary,
            Some(&LocalityCheckRecord {
                probed_fact_ids: vec![1],
                regressions: Vec::new(),
                completed: true,
            }),
        );
        assert_eq!(
            clean_summary.status_message,
            "Locked all 4/4 phrasings in 12.0s."
        );

        let mut incomplete_summary = clean_summary.clone();
        append_locality_warning(
            &mut incomplete_summary,
            Some(&LocalityCheckRecord {
                probed_fact_ids: vec![1],
                regressions: Vec::new(),
                completed: false,
            }),
        );
        assert!(
            incomplete_summary
                .status_message
                .contains("Locality battery incomplete")
        );

        let mut regressed_summary = clean_summary;
        append_locality_warning(
            &mut regressed_summary,
            Some(&LocalityCheckRecord {
                probed_fact_ids: vec![7, 9],
                regressions: vec![
                    LocalityRegression {
                        fact_id: 7,
                        question: "q1".to_owned(),
                    },
                    LocalityRegression {
                        fact_id: 7,
                        question: "q2".to_owned(),
                    },
                    LocalityRegression {
                        fact_id: 9,
                        question: "q3".to_owned(),
                    },
                ],
                completed: true,
            }),
        );
        assert!(
            regressed_summary
                .status_message
                .contains("3 previously locked phrasing(s) on fact(s) #7, #9")
        );
    }
}
