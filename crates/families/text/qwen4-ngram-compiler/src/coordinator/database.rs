//! Qwen4 N-gram GPU compiler & explorer session executing `INSERT`, `UPDATE`, `DELETE`, `PROBE`, `ABLATE`, and `ASK`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use mlx_bridge::MlxCompiledElementwiseGraphs;
use ngram_database_contract::{
    CompileBudgetMode, FactCompileStatus, FactCompilerSettings, FactInputShape,
    InferenceReplyReport, NgramAblationReport, NgramDatabaseOverview, PhraseXrayReport,
    QuantizedHeadRowBytes, SqlCommand, SqlExecutionOutput, StoredNgramFact, WhereClause,
};
use qwen4_ngram_store::catalog::{NgramCatalogStore, matches_where_clause};
use qwen4_ngram_store::config::Qwen4CheckpointConfig;
use qwen4_ngram_store::disk_inspector::{
    OverviewPaths, build_ngram_database_overview, partition_deleted_facts, restore_orphaned_rows,
    verify_selected_facts,
};
use qwen4_ngram_store::error::Qwen4NgramStoreError;
use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;
use qwen4_ngram_store::safetensors_index::SafetensorsShardMap;
use qwen4_ngram_store::tokenizer::{
    Qwen4ChatMessage, TiktokenBpe, load_tiktoken_bpe_from_model_directory,
};
use runtime_integration::MlxRuntime;

use crate::error::{Qwen4NgramCompilerError, check_cancellation_flag};
use crate::explorer_probe::{probe_phrase_360, probe_prompt_ngram_ablation};
use crate::inference::{
    GenerationSettings, Qwen4ExecutionContext, generate_qwen4_chat_reply, generate_qwen4_reply,
    verify_sequence_plan_single_pass,
};
use crate::runtime_init::initialize_mlx_gpu_context;
use crate::target_rows::TrainingSequencePlan;
use crate::weights::{Qwen4LanguageWeights, load_qwen4_language_weights};

const DEFAULT_ASK_MAX_NEW_TOKENS: usize = 96;

struct LoadedGpuEngine {
    runtime: MlxRuntime,
    compiled_graphs: MlxCompiledElementwiseGraphs,
    weights: Rc<Qwen4LanguageWeights>,
}

/// Scoped Qwen4 N-gram database session against an isolated writable checkpoint clone.
///
/// Automatically releases its ~21 GB 4-bit language weights and clears the `mlx_buffer_cache`
/// on drop so Apple Silicon Unified Memory returns immediately to Astronomical's serving worker.
pub struct Qwen4NgramCompilerSession {
    model_id: String,
    checkpoint_directory: PathBuf,
    pub(crate) catalog_path: PathBuf,
    pub(crate) config: Qwen4CheckpointConfig,
    shard_map: SafetensorsShardMap,
    pub(crate) tokenizer: TiktokenBpe,
    pub(crate) ngram_store: NgramShardFileStore,
    pub(crate) catalog: NgramCatalogStore,
    pub(crate) compiler_settings: FactCompilerSettings,
    pub(crate) cancellation_flag: Option<Arc<AtomicBool>>,
    gpu_engine: Option<LoadedGpuEngine>,
}

impl Drop for Qwen4NgramCompilerSession {
    fn drop(&mut self) {
        self.unload_gpu();
    }
}

impl Qwen4NgramCompilerSession {
    /// Opens Qwen4's configuration, SafeTensors headers, tiktoken BPE, and writable N-gram shards lazily.
    pub fn open(
        model_id: &str,
        checkpoint_directory: &Path,
        catalog_path: &Path,
        compiler_settings: FactCompilerSettings,
    ) -> Result<Self, Qwen4NgramCompilerError> {
        Self::open_with_mode(
            model_id,
            checkpoint_directory,
            catalog_path,
            compiler_settings,
            true,
        )
    }

    /// Opens Qwen4's checkpoint in either read-only exploration mode (`writable = false`)
    /// or writable custom-model compilation mode (`writable = true`).
    pub fn open_with_mode(
        model_id: &str,
        checkpoint_directory: &Path,
        catalog_path: &Path,
        compiler_settings: FactCompilerSettings,
        writable: bool,
    ) -> Result<Self, Qwen4NgramCompilerError> {
        let mut config = Qwen4CheckpointConfig::from_model_directory(checkpoint_directory)?;
        let shard_map = SafetensorsShardMap::open(checkpoint_directory)?;
        config.reconcile_unquantized_modules(&shard_map.tensor_names());
        let tokenizer =
            load_tiktoken_bpe_from_model_directory(checkpoint_directory, config.vocabulary_size)?;
        let ngram_store = NgramShardFileStore::open(&config, &shard_map, writable)?;
        let catalog = NgramCatalogStore::load_or_empty(catalog_path)?;
        Ok(Self {
            model_id: model_id.to_owned(),
            checkpoint_directory: checkpoint_directory.to_path_buf(),
            catalog_path: catalog_path.to_path_buf(),
            config,
            shard_map,
            tokenizer,
            ngram_store,
            catalog,
            compiler_settings,
            cancellation_flag: None,
            gpu_engine: None,
        })
    }

    /// Attaches a cooperative cancellation flag checked between steps, phrasings, and phrase groups.
    pub fn set_cancellation_flag(&mut self, flag: Arc<AtomicBool>) {
        self.cancellation_flag = Some(flag);
    }

    pub(crate) fn check_cancelled(&self) -> Result<(), Qwen4NgramCompilerError> {
        check_cancellation_flag(self.cancellation_flag.as_deref())
    }

    /// Maps the 35B Qwen4 language weights into MLX Unified Memory on first GPU operation.
    pub fn ensure_gpu_loaded(
        &mut self,
        mut on_progress: impl FnMut(&str),
    ) -> Result<(), Qwen4NgramCompilerError> {
        self.check_cancelled()?;
        if self.gpu_engine.is_some() {
            return Ok(());
        }
        let (runtime, compiled_graphs) = initialize_mlx_gpu_context()?;
        let weights =
            load_qwen4_language_weights(&runtime, &self.config, &self.shard_map, &mut on_progress)?;
        self.gpu_engine = Some(LoadedGpuEngine {
            runtime,
            compiled_graphs,
            weights: Rc::new(weights),
        });
        Ok(())
    }

    /// Releases the 35B Qwen4 language weights and clears the `mlx_buffer_cache`.
    pub fn unload_gpu(&mut self) {
        self.gpu_engine = None;
        let _ = mlx_bridge::clear_allocator_cache();
    }

    /// Executes a parsed [`SqlCommand`] and reports `(output, mutated_disk_rows)`.
    pub fn execute_command_with_mode(
        &mut self,
        command: SqlCommand,
        budget_mode: CompileBudgetMode,
        mut on_progress: impl FnMut(&str),
    ) -> Result<(SqlExecutionOutput, bool), Qwen4NgramCompilerError> {
        match command {
            SqlCommand::DescribeNgram => Ok((
                SqlExecutionOutput::Overview(Box::new(self.overview())),
                false,
            )),
            SqlCommand::Select { filter } => {
                let facts = verify_selected_facts(&self.catalog, &self.ngram_store, &filter)?;
                Ok((SqlExecutionOutput::Selected { facts }, false))
            }
            SqlCommand::Insert { rows } => Ok((
                self.insert_facts(&rows, budget_mode, &mut on_progress)?,
                true,
            )),
            SqlCommand::Update { new_value, filter } => Ok((
                self.update_facts(&new_value, &filter, budget_mode, &mut on_progress)?,
                true,
            )),
            SqlCommand::Delete { filter } => Ok((
                self.delete_facts(&filter, budget_mode, &mut on_progress)?,
                true,
            )),
            SqlCommand::ProbePhrase { phrase } => Ok((
                SqlExecutionOutput::PhraseProbe(self.probe_phrase(&phrase, &mut on_progress)?),
                false,
            )),
            SqlCommand::AskModel { question } => Ok((
                SqlExecutionOutput::InferenceReply(Box::new(self.ask_model(
                    &question,
                    DEFAULT_ASK_MAX_NEW_TOKENS,
                    false,
                    &mut on_progress,
                )?)),
                false,
            )),
        }
    }

    /// Builds `DESCRIBE NGRAM` telemetry for the open writable clone session.
    #[must_use]
    pub fn overview(&self) -> NgramDatabaseOverview {
        let slot = qwen4_ngram_store::writable_clone::WritableCloneSlot::inspect_model(
            &self.model_id,
            &self.checkpoint_directory,
        );
        build_ngram_database_overview(
            OverviewPaths {
                model_id: &self.model_id,
                model_directory: &self.checkpoint_directory,
                catalog_path: &self.catalog_path,
                is_custom_ngram_model: slot.is_custom_ngram_model,
                base_model_id: slot.base_model_id.as_deref(),
            },
            &self.config,
            &self.shard_map,
            &self.ngram_store,
            &self.catalog,
            self.gpu_engine.is_some(),
        )
    }

    /// Runs the 360-degree Phrase & Fact X-Ray probe.
    pub fn probe_phrase(
        &mut self,
        phrase: &str,
        mut on_progress: impl FnMut(&str),
    ) -> Result<PhraseXrayReport, Qwen4NgramCompilerError> {
        self.ensure_gpu_loaded(&mut on_progress)?;
        let modified_ids = self.catalog.active_modified_row_ids();
        let exec = self.execution_context(&modified_ids);
        probe_phrase_360(&exec, phrase)
    }

    /// Runs a side-by-side With-Ngram vs. Ablated-Ngram A/B comparison on `question`.
    pub fn run_ablation_probe(
        &mut self,
        question: &str,
        max_new_tokens: usize,
        mut on_progress: impl FnMut(&str),
    ) -> Result<NgramAblationReport, Qwen4NgramCompilerError> {
        self.ensure_gpu_loaded(&mut on_progress)?;
        let modified_ids = self.catalog.active_modified_row_ids();
        let exec = self.execution_context(&modified_ids);
        probe_prompt_ngram_ablation(&exec, question, max_new_tokens)
    }

    /// Runs zero-hint Qwen4 inference reading directly from the N-gram shards on storage.
    pub fn ask_model(
        &mut self,
        question: &str,
        max_new_tokens: usize,
        enable_thinking: bool,
        mut on_progress: impl FnMut(&str),
    ) -> Result<InferenceReplyReport, Qwen4NgramCompilerError> {
        self.check_cancelled()?;
        self.ensure_gpu_loaded(&mut on_progress)?;
        let modified_ids = self.catalog.active_modified_row_ids();
        let exec = self.execution_context(&modified_ids);
        generate_qwen4_reply(
            &exec,
            question,
            GenerationSettings {
                max_new_tokens,
                enable_thinking,
                ablate_ngram: false,
            },
        )
    }

    /// Runs one compile-time rewrite conversation and returns the raw model text (issue #3599
    /// Option A expression generation). The conversation exists strictly at compile time and
    /// never reaches the runtime inference path; callers parse and validate the text offline.
    pub(crate) fn generate_expression_raw_output(
        &mut self,
        messages: &[Qwen4ChatMessage],
        label: &str,
    ) -> Result<String, Qwen4NgramCompilerError> {
        self.ensure_gpu_loaded(|_| {})?;
        let modified_ids = self.catalog.active_modified_row_ids();
        let exec = self.execution_context(&modified_ids);
        let report = generate_qwen4_chat_reply(
            &exec,
            label,
            messages,
            GenerationSettings {
                max_new_tokens: self.compiler_settings.expression_generation_max_new_tokens,
                enable_thinking: false,
                ablate_ngram: false,
            },
        )?;
        Ok(report.reply_text)
    }

    pub(crate) fn verify_plan_single_pass(
        &mut self,
        plan: &TrainingSequencePlan,
    ) -> Result<(bool, f32, String), Qwen4NgramCompilerError> {
        self.ensure_gpu_loaded(|_| {})?;
        let modified_ids = self.catalog.active_modified_row_ids();
        let exec = self.execution_context(&modified_ids);
        verify_sequence_plan_single_pass(&exec, plan)
    }

    fn execution_context<'a>(
        &'a self,
        modified_row_ids: &'a BTreeSet<u64>,
    ) -> Qwen4ExecutionContext<'a> {
        let engine = self.gpu_engine.as_ref().expect("GPU engine loaded");
        Qwen4ExecutionContext {
            context: &engine.runtime,
            compiled_graphs: &engine.compiled_graphs,
            config: &self.config,
            weights: &engine.weights,
            tokenizer: &self.tokenizer,
            ngram_store: &self.ngram_store,
            modified_row_ids,
        }
    }

    fn insert_facts(
        &mut self,
        new_rows: &[FactInputShape],
        budget_mode: CompileBudgetMode,
        on_progress: &mut impl FnMut(&str),
    ) -> Result<SqlExecutionOutput, Qwen4NgramCompilerError> {
        validate_non_empty_fact_shapes(new_rows)?;
        self.ensure_gpu_loaded(&mut *on_progress)?;
        let catalog_snapshot = self.catalog.clone();
        let prior_active_rows = self.snapshot_active_modified_row_bytes()?;
        let (inserted_ids, affected_phrases) = self.stage_inserted_catalog_entries(new_rows);
        match self.compile_phrase_groups(&affected_phrases, budget_mode, on_progress) {
            Ok((compile_status, status_message, restored_row_count)) => {
                let affected_facts = self.collect_facts_by_ids(&inserted_ids);
                Ok(SqlExecutionOutput::Mutated {
                    verb: "INSERT".to_owned(),
                    affected_facts,
                    restored_row_count,
                    compile_status,
                    status_message,
                })
            }
            Err(error) => {
                self.rollback_failed_mutation(catalog_snapshot, &prior_active_rows);
                Err(error)
            }
        }
    }

    fn stage_inserted_catalog_entries(
        &mut self,
        new_rows: &[FactInputShape],
    ) -> (Vec<u64>, Vec<String>) {
        let mut inserted_ids = Vec::with_capacity(new_rows.len());
        let mut affected_phrases = Vec::new();
        for shape in new_rows {
            let phrase_key = shape.trigger_phrase().to_ascii_lowercase();
            if !affected_phrases.contains(&phrase_key) {
                affected_phrases.push(phrase_key);
            }
            if let Some(existing) = self
                .catalog
                .facts
                .iter_mut()
                .find(|entry| entry.fact.has_same_key(shape))
            {
                existing.fact = shape.clone();
                existing.revision += 1;
                inserted_ids.push(existing.id);
            } else {
                let id = self.catalog.allocate_id();
                self.catalog.facts.push(StoredNgramFact {
                    id,
                    fact: shape.clone(),
                    revision: 1,
                    target_probability: 0.0,
                    compile_elapsed_ms: 0.0,
                    compile_status: FactCompileStatus::Refining,
                    verified_phrasings: Vec::new(),
                    expression_provenance: None,
                    locality_check: None,
                    polish_attempts: 0,
                    touched_rows: Vec::new(),
                    step_history: Vec::new(),
                });
                inserted_ids.push(id);
            }
        }
        (inserted_ids, affected_phrases)
    }

    fn update_facts(
        &mut self,
        new_value: &str,
        filter: &WhereClause,
        budget_mode: CompileBudgetMode,
        on_progress: &mut impl FnMut(&str),
    ) -> Result<SqlExecutionOutput, Qwen4NgramCompilerError> {
        if new_value.trim().is_empty() {
            return Err(Qwen4NgramStoreError::Validation {
                reason: "updated fact value must not be empty".to_owned(),
            }
            .into());
        }
        self.ensure_gpu_loaded(&mut *on_progress)?;
        let catalog_snapshot = self.catalog.clone();
        let prior_active_rows = self.snapshot_active_modified_row_bytes()?;
        let (matched_ids, affected_phrases) = self.stage_updated_catalog_entries(new_value, filter);
        if matched_ids.is_empty() {
            return Err(Qwen4NgramStoreError::NotFound {
                criteria: format!("{filter:?}"),
            }
            .into());
        }
        match self.compile_phrase_groups(&affected_phrases, budget_mode, on_progress) {
            Ok((compile_status, status_message, restored_row_count)) => {
                let affected_facts = self.collect_facts_by_ids(&matched_ids);
                Ok(SqlExecutionOutput::Mutated {
                    verb: "UPDATE".to_owned(),
                    affected_facts,
                    restored_row_count,
                    compile_status,
                    status_message,
                })
            }
            Err(error) => {
                self.rollback_failed_mutation(catalog_snapshot, &prior_active_rows);
                Err(error)
            }
        }
    }

    fn stage_updated_catalog_entries(
        &mut self,
        new_value: &str,
        filter: &WhereClause,
    ) -> (Vec<u64>, Vec<String>) {
        let mut matched_ids = Vec::new();
        let mut affected_phrases = Vec::new();
        for entry in &mut self.catalog.facts {
            if matches_where_clause(entry, filter) {
                matched_ids.push(entry.id);
                entry.revision += 1;
                match &mut entry.fact {
                    FactInputShape::Triple { value, .. } => *value = new_value.to_owned(),
                    FactInputShape::PhraseFact { fact_text, .. } => {
                        *fact_text = new_value.to_owned();
                    }
                }
                let phrase_key = entry.fact.trigger_phrase().to_ascii_lowercase();
                if !affected_phrases.contains(&phrase_key) {
                    affected_phrases.push(phrase_key);
                }
            }
        }
        (matched_ids, affected_phrases)
    }

    fn delete_facts(
        &mut self,
        filter: &WhereClause,
        budget_mode: CompileBudgetMode,
        on_progress: &mut impl FnMut(&str),
    ) -> Result<SqlExecutionOutput, Qwen4NgramCompilerError> {
        let catalog_snapshot = self.catalog.clone();
        let prior_active_rows = self.snapshot_active_modified_row_bytes()?;
        let (removed, remaining_phrases) = partition_deleted_facts(&mut self.catalog, filter);
        if removed.is_empty() {
            return Err(Qwen4NgramStoreError::NotFound {
                criteria: format!("{filter:?}"),
            }
            .into());
        }
        let mut compile_status = FactCompileStatus::Locked;
        let mut status_messages = Vec::new();
        let mut total_restored = restore_orphaned_rows(&mut self.catalog, &self.ngram_store)?;
        if !remaining_phrases.is_empty() {
            self.reset_recompiling_rows_to_original_backups(&remaining_phrases)?;
            self.ensure_gpu_loaded(&mut *on_progress)?;
            match self.compile_phrase_groups(&remaining_phrases, budget_mode, on_progress) {
                Ok((status, message, restored)) => {
                    compile_status = status;
                    status_messages.push(message);
                    total_restored += restored;
                }
                Err(error) => {
                    self.rollback_failed_mutation(catalog_snapshot, &prior_active_rows);
                    return Err(error);
                }
            }
        }
        total_restored += restore_orphaned_rows(&mut self.catalog, &self.ngram_store)?;
        self.ngram_store.sync_all()?;
        self.catalog.save_atomic(&self.catalog_path)?;
        let status_message = if status_messages.is_empty() {
            format!(
                "Deleted {} fact(s) and restored {total_restored} shard row(s) to pre-trained bytes.",
                removed.len()
            )
        } else {
            status_messages.join(" ")
        };
        Ok(SqlExecutionOutput::Mutated {
            verb: "DELETE".to_owned(),
            affected_facts: removed,
            restored_row_count: total_restored,
            compile_status,
            status_message,
        })
    }

    fn compile_phrase_groups(
        &mut self,
        phrase_keys: &[String],
        budget_mode: CompileBudgetMode,
        on_progress: &mut impl FnMut(&str),
    ) -> Result<(FactCompileStatus, String, usize), Qwen4NgramCompilerError> {
        let mut overall_status = FactCompileStatus::Locked;
        let mut messages = Vec::with_capacity(phrase_keys.len());
        let mut restored_total = 0_usize;
        for phrase_key in phrase_keys {
            let summary =
                self.compile_and_verify_phrase_group(phrase_key, budget_mode, on_progress)?;
            if summary.compile_status == FactCompileStatus::Refining {
                overall_status = FactCompileStatus::Refining;
            }
            restored_total += summary.restored_row_count;
            messages.push(summary.status_message);
        }
        Ok((overall_status, messages.join(" "), restored_total))
    }

    pub(crate) fn loaded_weights_rc(&self) -> Rc<Qwen4LanguageWeights> {
        Rc::clone(&self.gpu_engine.as_ref().expect("GPU engine loaded").weights)
    }

    fn snapshot_active_modified_row_bytes(
        &self,
    ) -> Result<BTreeMap<u64, QuantizedHeadRowBytes>, Qwen4NgramCompilerError> {
        let mut snapshot = BTreeMap::new();
        for row_id in self.catalog.active_modified_row_ids() {
            snapshot.insert(row_id, self.ngram_store.read_raw_head_row(row_id)?);
        }
        Ok(snapshot)
    }

    /// Reverts both `.safetensors` shard rows and `.astronomical-ngram-catalog.json` on disk
    /// when a compile or recompile is cancelled or errors after writing intermediate rows.
    fn rollback_failed_mutation(
        &mut self,
        catalog_snapshot: NgramCatalogStore,
        prior_active_rows: &BTreeMap<u64, QuantizedHeadRowBytes>,
    ) {
        self.catalog.next_fact_id = catalog_snapshot.next_fact_id;
        self.catalog.facts = catalog_snapshot.facts;
        let _ = restore_orphaned_rows(&mut self.catalog, &self.ngram_store);
        for (&row_id, raw_bytes) in prior_active_rows {
            let _ = self.ngram_store.write_raw_head_row(row_id, raw_bytes);
        }
        let _ = self.ngram_store.sync_all();
        let _ = self.catalog.save_atomic(&self.catalog_path);
    }

    /// Resets shared rows whose surviving owners are all in `recompiling_phrases` back to
    /// pre-trained `original_bytes` on disk before recompiling those surviving groups.
    pub(crate) fn reset_recompiling_rows_to_original_backups(
        &self,
        recompiling_phrases: &[String],
    ) -> Result<(), Qwen4NgramCompilerError> {
        let recompiling_set: BTreeSet<&str> =
            recompiling_phrases.iter().map(String::as_str).collect();
        let pinned_by_untouched_groups: BTreeSet<u64> = self
            .catalog
            .facts
            .iter()
            .filter(|entry| {
                let key = entry.fact.trigger_phrase().to_ascii_lowercase();
                !recompiling_set.contains(key.as_str())
            })
            .flat_map(|entry| entry.touched_rows.iter().map(|row| row.global_row_id))
            .collect();
        for (&row_id, backup) in &self.catalog.original_row_backups {
            if !pinned_by_untouched_groups.contains(&row_id) {
                self.ngram_store
                    .write_raw_head_row(row_id, &backup.original_bytes)?;
            }
        }
        Ok(())
    }
}

fn validate_non_empty_fact_shapes(
    shapes: &[FactInputShape],
) -> Result<(), Qwen4NgramCompilerError> {
    for shape in shapes {
        if shape.trigger_phrase().trim().is_empty() || shape.answer_text().trim().is_empty() {
            return Err(Qwen4NgramStoreError::Validation {
                reason: "trigger phrase and fact value must both be non-empty".to_owned(),
            }
            .into());
        }
    }
    Ok(())
}
