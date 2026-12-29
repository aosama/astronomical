//! Catalog metadata, baseline lookup, and physical 72-byte `.safetensors` row write/restore helpers.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use ngram_database_contract::{
    ExpressionSuiteProvenance, FactCompileStatus, LocalityCheckRecord, OptimizationStepSnapshot,
    PhrasingVerificationRecord, StoredNgramFact, TouchedRowRecord,
};
use qwen4_ngram_store::affine_row_codec::dequantize_head_row_4bit;
use qwen4_ngram_store::catalog::sha256_of_row_bytes;
use qwen4_ngram_store::disk_inspector::restore_orphaned_rows;

use crate::coordinator::database::Qwen4NgramCompilerSession;
use crate::error::Qwen4NgramCompilerError;
use crate::expression_generation::{GeneratedExpression, build_expression_suite_provenance};
use crate::fact_compiler::CompiledRowPayload;
use crate::target_rows::CompilableFactInput;

impl Qwen4NgramCompilerSession {
    pub(crate) fn catalog_save_atomic(&self) -> Result<(), Qwen4NgramCompilerError> {
        Ok(self.catalog.save_atomic(&self.catalog_path)?)
    }

    pub(crate) fn collect_facts_by_ids(&self, ids: &[u64]) -> Vec<StoredNgramFact> {
        self.catalog
            .facts
            .iter()
            .filter(|entry| ids.contains(&entry.id))
            .cloned()
            .collect()
    }

    pub(crate) fn collect_refining_phrase_keys(&self) -> Vec<String> {
        collect_refining_keys_from_facts(&self.catalog.facts)
    }

    /// Selects pending `Refining` phrase keys subject to optional `fact_id` and `max_phrase_groups`
    /// bounds, returning `(selected_phrase_keys, remaining_pending_groups_after_batch)`.
    pub(crate) fn select_refining_phrase_keys(
        &self,
        fact_id: Option<u64>,
        max_phrase_groups: Option<usize>,
    ) -> Result<(Vec<String>, usize), Qwen4NgramCompilerError> {
        select_refining_keys_from_facts(&self.catalog.facts, fact_id, max_phrase_groups)
    }

    pub(crate) fn collect_group_compilable_inputs(
        &self,
        phrase_key_lower: &str,
    ) -> Vec<CompilableFactInput> {
        self.catalog
            .facts
            .iter()
            .filter(|fact| {
                fact.fact
                    .trigger_phrase()
                    .eq_ignore_ascii_case(phrase_key_lower)
            })
            .map(|fact| CompilableFactInput {
                trigger_phrase: fact.fact.trigger_phrase().to_owned(),
                relation: fact.fact.relation_label().map(str::to_owned),
                answer_value: fact.fact.answer_text().to_owned(),
            })
            .collect()
    }

    pub(crate) fn collect_phrase_group_baselines_map(
        &self,
        phrase_key_lower: &str,
    ) -> HashMap<u64, Vec<f32>> {
        self.collect_component_baselines_map(&[phrase_key_lower])
    }

    pub(crate) fn collect_component_baselines_map(
        &self,
        component_phrase_keys: &[&str],
    ) -> HashMap<u64, Vec<f32>> {
        let other_active_rows: BTreeSet<u64> = self
            .catalog
            .facts
            .iter()
            .filter(|entry| {
                let trigger = entry.fact.trigger_phrase();
                !component_phrase_keys
                    .iter()
                    .any(|key| trigger.eq_ignore_ascii_case(key))
            })
            .flat_map(|entry| entry.touched_rows.iter().map(|row| row.global_row_id))
            .collect();
        let group_size = self.ngram_store.group_size();
        self.catalog
            .original_row_backups
            .iter()
            .filter(|(row_id, _)| !other_active_rows.contains(row_id))
            .map(|(&row_id, backup)| {
                (
                    row_id,
                    dequantize_head_row_4bit(&backup.original_bytes, group_size),
                )
            })
            .collect()
    }

    pub(crate) fn read_live_dequantized_rows(
        &self,
        row_ids: &[u64],
    ) -> Result<HashMap<u64, Vec<f32>>, Qwen4NgramCompilerError> {
        let mut live_rows = HashMap::with_capacity(row_ids.len());
        for &row_id in row_ids {
            live_rows.insert(row_id, self.ngram_store.read_dequantized_head_row(row_id)?);
        }
        Ok(live_rows)
    }

    pub(crate) fn existing_group_touched_rows(
        &self,
        phrase_key_lower: &str,
    ) -> Vec<TouchedRowRecord> {
        self.catalog
            .facts
            .iter()
            .find(|entry| {
                entry
                    .fact
                    .trigger_phrase()
                    .eq_ignore_ascii_case(phrase_key_lower)
            })
            .map(|entry| entry.touched_rows.clone())
            .unwrap_or_default()
    }

    pub(crate) fn existing_group_verifications(
        &self,
        phrase_key_lower: &str,
    ) -> Vec<PhrasingVerificationRecord> {
        self.catalog
            .facts
            .iter()
            .find(|entry| {
                entry
                    .fact
                    .trigger_phrase()
                    .eq_ignore_ascii_case(phrase_key_lower)
            })
            .map(|entry| entry.verified_phrasings.clone())
            .unwrap_or_default()
    }

    pub(crate) fn apply_group_compile_metadata(
        &mut self,
        phrase_key_lower: &str,
        mean_probability: f32,
        elapsed_ms: f64,
        touched_records: &[TouchedRowRecord],
        step_history: &[OptimizationStepSnapshot],
    ) {
        for entry in &mut self.catalog.facts {
            if entry
                .fact
                .trigger_phrase()
                .eq_ignore_ascii_case(phrase_key_lower)
            {
                entry.target_probability = mean_probability;
                entry.compile_elapsed_ms = elapsed_ms;
                entry.touched_rows = touched_records.to_vec();
                entry.step_history = step_history.to_vec();
            }
        }
    }

    pub(crate) fn merge_group_polish_metadata(
        &mut self,
        phrase_key_lower: &str,
        subset_probability: f32,
        merged_rows: &[TouchedRowRecord],
        subset_history: &[OptimizationStepSnapshot],
    ) {
        for entry in &mut self.catalog.facts {
            if entry
                .fact
                .trigger_phrase()
                .eq_ignore_ascii_case(phrase_key_lower)
            {
                entry.target_probability = entry.target_probability.max(subset_probability);
                entry.touched_rows = merged_rows.to_vec();
                let step_offset = entry.step_history.len();
                for snapshot in subset_history {
                    entry.step_history.push(OptimizationStepSnapshot {
                        step: step_offset + snapshot.step,
                        ..snapshot.clone()
                    });
                }
            }
        }
    }

    pub(crate) fn update_group_verification_state(
        &mut self,
        phrase_key_lower: &str,
        status: FactCompileStatus,
        verifications: &[PhrasingVerificationRecord],
        elapsed_ms: f64,
        accumulate_elapsed: bool,
    ) -> Result<(), Qwen4NgramCompilerError> {
        for entry in &mut self.catalog.facts {
            if entry
                .fact
                .trigger_phrase()
                .eq_ignore_ascii_case(phrase_key_lower)
            {
                entry.compile_status = status;
                entry.verified_phrasings = verifications.to_vec();
                if accumulate_elapsed {
                    entry.compile_elapsed_ms += elapsed_ms;
                    if status == FactCompileStatus::Refining {
                        entry.polish_attempts = entry.polish_attempts.saturating_add(1);
                    } else {
                        entry.polish_attempts = 0;
                    }
                } else {
                    entry.compile_elapsed_ms = elapsed_ms;
                    entry.polish_attempts = 0;
                }
            }
        }
        self.catalog_save_atomic()
    }

    /// Records per-fact expression-suite provenance at commit time (issue #3599 Option E) so
    /// background refinement reconstructs the exact expressions the original compile verified.
    /// Always writes — including `None` when the group produced no expressions — so a stale
    /// suite from an earlier revision is cleared. `source_fact_index` aligns with the order of
    /// [`Qwen4NgramCompilerSession::collect_group_compilable_inputs`].
    pub(crate) fn apply_group_expression_provenance(
        &mut self,
        phrase_key_lower: &str,
        generated: &[GeneratedExpression],
    ) -> Result<(), Qwen4NgramCompilerError> {
        let requested_per_fact = self.compiler_settings.expression_generation_count;
        let max_new_tokens = self.compiler_settings.expression_generation_max_new_tokens;
        let mut fact_position = 0_usize;
        for entry in &mut self.catalog.facts {
            if !entry
                .fact
                .trigger_phrase()
                .eq_ignore_ascii_case(phrase_key_lower)
            {
                continue;
            }
            let fact_expressions: Vec<GeneratedExpression> = generated
                .iter()
                .filter(|expression| expression.source_fact_index == fact_position)
                .cloned()
                .collect();
            entry.expression_provenance = build_expression_suite_provenance(
                &fact_expressions,
                requested_per_fact,
                max_new_tokens,
            );
            fact_position += 1;
        }
        self.catalog_save_atomic()
    }

    /// Collects per-fact expression-suite provenance aligned with
    /// [`Qwen4NgramCompilerSession::collect_group_compilable_inputs`] order for deterministic
    /// suite rebuild during refinement.
    pub(crate) fn group_expression_provenances(
        &self,
        phrase_key_lower: &str,
    ) -> Vec<Option<ExpressionSuiteProvenance>> {
        self.catalog
            .facts
            .iter()
            .filter(|entry| {
                entry
                    .fact
                    .trigger_phrase()
                    .eq_ignore_ascii_case(phrase_key_lower)
            })
            .map(|entry| entry.expression_provenance.clone())
            .collect()
    }

    /// Records the locality battery result on every fact of `phrase_key_lower`'s group — the
    /// check is a group-level commit event — so later re-checks and Observatory see when
    /// neighbors were probed and what regressed.
    pub(crate) fn apply_group_locality_check(
        &mut self,
        phrase_key_lower: &str,
        record: &LocalityCheckRecord,
    ) -> Result<(), Qwen4NgramCompilerError> {
        for entry in &mut self.catalog.facts {
            if entry
                .fact
                .trigger_phrase()
                .eq_ignore_ascii_case(phrase_key_lower)
            {
                entry.locality_check = Some(record.clone());
            }
        }
        self.catalog_save_atomic()
    }

    pub(crate) fn write_compiled_rows_to_disk(
        &mut self,
        compiled_rows: &[CompiledRowPayload],
    ) -> Result<Vec<TouchedRowRecord>, Qwen4NgramCompilerError> {
        let mut records = Vec::with_capacity(compiled_rows.len());
        for row_payload in compiled_rows {
            let current_disk_bytes = self
                .ngram_store
                .read_raw_head_row(row_payload.global_row_id)?;
            let pre_insert_sha256 = self
                .catalog
                .ensure_original_backup(row_payload.global_row_id, current_disk_bytes);
            let written_bytes = self.ngram_store.quantize_and_write_head_row(
                row_payload.global_row_id,
                &row_payload.unscaled_values,
            )?;
            let inspected = self
                .ngram_store
                .inspect_head_row(row_payload.global_row_id)?;
            records.push(TouchedRowRecord {
                global_row_id: row_payload.global_row_id,
                shard_index: inspected.coordinate.shard_index,
                shard_local_row: inspected.coordinate.shard_local_row,
                shard_file_name: inspected.shard_file_name,
                weight_file_offset: inspected.weight_file_offset,
                pre_insert_sha256,
                active_sha256: sha256_of_row_bytes(&written_bytes),
            });
        }
        Ok(records)
    }

    pub(crate) fn restore_orphaned_rows_on_disk(
        &mut self,
    ) -> Result<usize, Qwen4NgramCompilerError> {
        Ok(restore_orphaned_rows(&mut self.catalog, &self.ngram_store)?)
    }

    pub(crate) fn commit_full_group_rows_atomically(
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

#[derive(Clone, Debug)]
struct PendingPhraseGroupOrder {
    phrase_key: String,
    has_completed_initial_verification: bool,
    min_polish_attempts: u32,
    first_catalog_position: usize,
}

/// Collects deduplicated `Refining` phrase keys ordered so unverified groups run first,
/// followed by groups with the fewest completed `polish_attempts` (preventing head-of-line
/// starvation when an earlier group remains `Refining` after a bounded polish pass).
fn collect_refining_keys_from_facts(facts: &[StoredNgramFact]) -> Vec<String> {
    let mut groups: Vec<PendingPhraseGroupOrder> = Vec::new();
    for (position, entry) in facts.iter().enumerate() {
        if entry.compile_status != FactCompileStatus::Refining {
            continue;
        }
        let key = entry.fact.trigger_phrase().to_ascii_lowercase();
        let is_verified = !entry.verified_phrasings.is_empty();
        if let Some(existing) = groups.iter_mut().find(|item| item.phrase_key == key) {
            existing.has_completed_initial_verification &= is_verified;
            existing.min_polish_attempts = existing.min_polish_attempts.min(entry.polish_attempts);
        } else {
            groups.push(PendingPhraseGroupOrder {
                phrase_key: key,
                has_completed_initial_verification: is_verified,
                min_polish_attempts: entry.polish_attempts,
                first_catalog_position: position,
            });
        }
    }
    groups.sort_by_key(|group| {
        (
            group.has_completed_initial_verification,
            group.min_polish_attempts,
            group.first_catalog_position,
        )
    });
    groups.into_iter().map(|group| group.phrase_key).collect()
}

/// Pure selector for pending `Refining` phrase groups subject to optional `fact_id` and
/// `max_phrase_groups` bounds, returning `(selected_phrase_keys, remaining_pending_groups)`.
pub(crate) fn select_refining_keys_from_facts(
    facts: &[StoredNgramFact],
    fact_id: Option<u64>,
    max_phrase_groups: Option<usize>,
) -> Result<(Vec<String>, usize), Qwen4NgramCompilerError> {
    if max_phrase_groups == Some(0) {
        return Err(Qwen4NgramCompilerError::InvalidInput {
            reason: "refinement limit must be at least 1".to_owned(),
        });
    }
    let all_refining_keys = collect_refining_keys_from_facts(facts);
    if let Some(target_id) = fact_id {
        let Some(target) = facts.iter().find(|entry| entry.id == target_id) else {
            return Err(Qwen4NgramCompilerError::InvalidInput {
                reason: format!("fact #{target_id} was not found"),
            });
        };
        if target.compile_status != FactCompileStatus::Refining {
            return Ok((Vec::new(), all_refining_keys.len()));
        }
        let target_key = target.fact.trigger_phrase().to_ascii_lowercase();
        let remaining = all_refining_keys
            .iter()
            .filter(|key| *key != &target_key)
            .count();
        return Ok((vec![target_key], remaining));
    }
    let total_refining = all_refining_keys.len();
    let selected = match max_phrase_groups {
        Some(limit) => all_refining_keys.into_iter().take(limit).collect(),
        None => all_refining_keys,
    };
    let remaining = total_refining.saturating_sub(selected.len());
    Ok((selected, remaining))
}

#[cfg(test)]
mod catalog_ops_tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use ngram_database_contract::{FactCompileStatus, FactInputShape, StoredNgramFact};

    use super::select_refining_keys_from_facts;
    use crate::error::{Qwen4NgramCompilerError, check_cancellation_flag};

    fn sample_fact(id: u64, phrase: &str, status: FactCompileStatus) -> StoredNgramFact {
        StoredNgramFact {
            id,
            fact: FactInputShape::PhraseFact {
                phrase: phrase.to_owned(),
                fact_text: "sample answer".to_owned(),
            },
            revision: 1,
            target_probability: 0.9,
            compile_elapsed_ms: 100.0,
            touched_rows: Vec::new(),
            step_history: Vec::new(),
            compile_status: status,
            verified_phrasings: Vec::new(),
            expression_provenance: None,
            locality_check: None,
            polish_attempts: 0,
        }
    }

    #[test]
    fn should_select_refining_phrase_keys_by_fact_id_limit_and_reject_invalid_bounds() {
        let facts = vec![
            sample_fact(1, "Alpha Topic", FactCompileStatus::Locked),
            sample_fact(2, "Beta Topic", FactCompileStatus::Refining),
            sample_fact(3, "beta topic", FactCompileStatus::Refining),
            sample_fact(4, "Gamma Topic", FactCompileStatus::Refining),
            sample_fact(5, "Delta Topic", FactCompileStatus::Refining),
        ];
        // Negative: zero limit or unknown fact id.
        assert!(matches!(
            select_refining_keys_from_facts(&facts, None, Some(0)),
            Err(Qwen4NgramCompilerError::InvalidInput { .. })
        ));
        assert!(matches!(
            select_refining_keys_from_facts(&facts, Some(999), None),
            Err(Qwen4NgramCompilerError::InvalidInput { .. })
        ));
        // Boundary: targeting an already locked fact returns 0 selected and preserves remaining.
        let (locked_sel, locked_rem) =
            select_refining_keys_from_facts(&facts, Some(1), None).expect("locked fact");
        assert!(locked_sel.is_empty());
        assert_eq!(locked_rem, 3);
        // Positive: targeting one refining fact selects only its deduplicated group.
        let (one_sel, one_rem) =
            select_refining_keys_from_facts(&facts, Some(4), None).expect("single fact");
        assert_eq!(one_sel, vec!["gamma topic".to_owned()]);
        assert_eq!(one_rem, 2);
        // Positive: bounded limit selects prefix and reports exact remaining count.
        let (limited_sel, limited_rem) =
            select_refining_keys_from_facts(&facts, None, Some(2)).expect("bounded limit");
        assert_eq!(
            limited_sel,
            vec!["beta topic".to_owned(), "gamma topic".to_owned()]
        );
        assert_eq!(limited_rem, 1);
        // Positive: unbounded selects all deduplicated refining phrase groups.
        let (all_sel, all_rem) =
            select_refining_keys_from_facts(&facts, None, None).expect("all refining");
        assert_eq!(all_sel.len(), 3);
        assert_eq!(all_rem, 0);
    }

    #[test]
    fn should_prioritize_unverified_and_least_polished_groups_to_prevent_starvation() {
        use ngram_database_contract::{PhrasingSuiteRole, PhrasingVerificationRecord};

        let verified_fail = vec![PhrasingVerificationRecord {
            question: "What is X?".to_owned(),
            reply_text: "miss".to_owned(),
            passed: false,
            suite_role: PhrasingSuiteRole::Template,
        }];
        let mut already_polished = sample_fact(1, "Stuck First", FactCompileStatus::Refining);
        already_polished.verified_phrasings = verified_fail.clone();
        already_polished.polish_attempts = 2;

        let mut fresh_pending = sample_fact(2, "Fresh Second", FactCompileStatus::Refining);
        fresh_pending.verified_phrasings = verified_fail;
        fresh_pending.polish_attempts = 0;

        let unverified_interrupted =
            sample_fact(3, "Interrupted Third", FactCompileStatus::Refining);

        let facts = vec![already_polished, fresh_pending, unverified_interrupted];
        let (batch_of_two, remaining) =
            select_refining_keys_from_facts(&facts, None, Some(2)).expect("fair round-robin");
        assert_eq!(
            batch_of_two,
            vec!["interrupted third".to_owned(), "fresh second".to_owned()]
        );
        assert_eq!(remaining, 1);
    }

    #[test]
    fn should_check_cooperative_cancellation_flag_for_active_and_cancelled_states() {
        assert!(check_cancellation_flag(None).is_ok());
        let flag = AtomicBool::new(false);
        assert!(check_cancellation_flag(Some(&flag)).is_ok());
        flag.store(true, Ordering::SeqCst);
        assert!(matches!(
            check_cancellation_flag(Some(&flag)),
            Err(Qwen4NgramCompilerError::Cancelled)
        ));
    }
}
