//! Catalog metadata, baseline lookup, and physical 72-byte `.safetensors` row write/restore helpers.

use std::collections::{BTreeSet, HashMap};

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
        let mut keys = Vec::new();
        for entry in &self.catalog.facts {
            if entry.compile_status == FactCompileStatus::Refining {
                let key = entry.fact.trigger_phrase().to_ascii_lowercase();
                if !keys.contains(&key) {
                    keys.push(key);
                }
            }
        }
        keys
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
        let other_active_rows: BTreeSet<u64> = self
            .catalog
            .facts
            .iter()
            .filter(|entry| {
                !entry
                    .fact
                    .trigger_phrase()
                    .eq_ignore_ascii_case(phrase_key_lower)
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
                } else {
                    entry.compile_elapsed_ms = elapsed_ms;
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
}
