//! Connected-component joint `EngramEdit` compilation for inseparable ultra-short colliding groups
//! (`#3637` Recommendation 1c).

use std::collections::BTreeSet;
use std::time::Instant;

use ngram_database_contract::{
    CompileBudgetMode, FactCompileStatus, OptimizationStepSnapshot, PhrasingSuiteRole,
    TouchedRowRecord,
};

use crate::coordinator::compile_summary::GroupCompileSummary;
use crate::coordinator::database::Qwen4NgramCompilerSession;
use crate::coordinator::staged_compile::{FinalizeGroupArgs, all_supervised_phrasings_passed};
use crate::error::Qwen4NgramCompilerError;
use crate::expression_generation::GeneratedExpression;
use crate::fact_compiler::CompiledRowPayload;
use crate::row_collision_planner::prune_specs_to_allowed_rows;
use crate::target_rows::{
    PhrasingTrainingSpec, TrainingSequencePlan, select_fact_group_ngram_rows,
};

pub(crate) struct JointComponentCompileInput<'a> {
    pub primary_phrase_key: &'a str,
    pub primary_specs: Vec<PhrasingTrainingSpec>,
    pub primary_generated: Vec<GeneratedExpression>,
    pub primary_trainable_rows: Vec<u64>,
    pub component_phrase_keys: Vec<String>,
    pub excluded_outside_rows: BTreeSet<u64>,
    pub started_at: Instant,
    pub budget_secs: u64,
    pub stage1_deadline: Option<Instant>,
    pub budget_mode: CompileBudgetMode,
}

struct ComponentMemberBundle {
    phrase_key: String,
    specs: Vec<PhrasingTrainingSpec>,
    owned_rows: BTreeSet<u64>,
}

impl Qwen4NgramCompilerSession {
    /// Compiles a connected component of colliding phrase groups jointly in one multi-cluster
    /// `EngramEdit` solve so every participating fact shares consistent `.safetensors` row hashes
    /// (`all_disk_rows_intact == true`, zero overwritten siblings).
    pub(crate) fn compile_joint_collision_component(
        &mut self,
        input: JointComponentCompileInput<'_>,
        on_progress: &mut impl FnMut(&str),
    ) -> Result<GroupCompileSummary, Qwen4NgramCompilerError> {
        on_progress(&format!(
            "[compile] Jointly compiling {} colliding phrase group(s): {}…",
            input.component_phrase_keys.len(),
            input.component_phrase_keys.join(", ")
        ));
        self.reset_recompiling_rows_to_original_backups(&input.component_phrase_keys)?;
        let (mut members, joint_trainable_rows) = self.assemble_joint_component_bundles(
            &input.component_phrase_keys,
            input.primary_specs,
            &input.primary_trainable_rows,
            &input.excluded_outside_rows,
        )?;
        let joint_compile_specs: Vec<PhrasingTrainingSpec> = members
            .iter()
            .flat_map(|member| member.specs.iter())
            .filter(|spec| spec.suite_role != PhrasingSuiteRole::GeneratedHeldOut)
            .cloned()
            .collect();
        let key_refs: Vec<&str> = input
            .component_phrase_keys
            .iter()
            .map(String::as_str)
            .collect();
        let baseline_map = self.collect_component_baselines_map(&key_refs);
        let engram_outcome = self.run_engram_edit_for_specs(
            &baseline_map,
            &joint_compile_specs,
            &joint_trainable_rows,
            input.stage1_deadline,
            on_progress,
        )?;
        let restored_row_count = self.commit_joint_component_rows_atomically(
            &members,
            &engram_outcome.compiled_rows,
            engram_outcome.final_mean_target_probability,
            input.started_at.elapsed().as_secs_f64() * 1000.0,
            &engram_outcome.step_history,
        )?;
        self.apply_group_expression_provenance(input.primary_phrase_key, &input.primary_generated)?;
        self.verify_and_finalize_joint_members(
            &mut members,
            &baseline_map,
            (
                input.primary_phrase_key,
                input.started_at,
                input.budget_secs,
                input.budget_mode,
                restored_row_count,
            ),
            on_progress,
        )
    }

    fn verify_and_finalize_joint_members(
        &mut self,
        members: &mut Vec<ComponentMemberBundle>,
        baseline_map: &std::collections::HashMap<u64, Vec<f32>>,
        (primary_phrase_key, started_at, budget_secs, budget_mode, restored_row_count): (
            &str,
            Instant,
            u64,
            CompileBudgetMode,
            usize,
        ),
        on_progress: &mut impl FnMut(&str),
    ) -> Result<GroupCompileSummary, Qwen4NgramCompilerError> {
        for sibling in members.iter().skip(1) {
            let sibling_verifications = self.verify_phrasing_specs(&sibling.specs, on_progress)?;
            let sibling_status = if all_supervised_phrasings_passed(&sibling_verifications) {
                FactCompileStatus::Locked
            } else {
                FactCompileStatus::Refining
            };
            self.update_group_verification_state(
                &sibling.phrase_key,
                sibling_status,
                &sibling_verifications,
                started_at.elapsed().as_secs_f64() * 1000.0,
                false,
            )?;
        }
        let primary_member = members.remove(0);
        let mut primary_verifications =
            self.verify_phrasing_specs(&primary_member.specs, on_progress)?;
        self.finalize_or_polish_group(
            FinalizeGroupArgs {
                phrase_key_lower: primary_phrase_key,
                specs: &primary_member.specs,
                baseline_map,
                started_at,
                budget_secs,
                budget_mode,
                restored_row_count,
            },
            &mut primary_verifications,
            on_progress,
        )
    }

    fn assemble_joint_component_bundles(
        &self,
        component_phrase_keys: &[String],
        primary_specs: Vec<PhrasingTrainingSpec>,
        primary_trainable_rows: &[u64],
        excluded_outside_rows: &BTreeSet<u64>,
    ) -> Result<(Vec<ComponentMemberBundle>, Vec<u64>), Qwen4NgramCompilerError> {
        let mut raw_members: Vec<(String, Vec<PhrasingTrainingSpec>, Vec<u64>)> =
            Vec::with_capacity(component_phrase_keys.len());
        raw_members.push((
            component_phrase_keys[0].clone(),
            primary_specs,
            primary_trainable_rows.to_vec(),
        ));
        for sibling_key in component_phrase_keys.iter().skip(1) {
            let sibling_inputs = self.collect_group_compilable_inputs(sibling_key);
            let sibling_specs = self.rebuild_group_specs_from_catalog(sibling_key)?;
            let sibling_sequences: Vec<TrainingSequencePlan> = sibling_specs
                .iter()
                .filter(|spec| spec.suite_role != PhrasingSuiteRole::GeneratedHeldOut)
                .map(|spec| spec.sequence.clone())
                .collect();
            let sibling_rows = select_fact_group_ngram_rows(
                &self.tokenizer,
                &self.ngram_store,
                &sibling_inputs,
                &sibling_sequences,
            )?;
            raw_members.push((sibling_key.clone(), sibling_specs, sibling_rows));
        }

        let mut joint_allowed: BTreeSet<u64> = raw_members
            .iter()
            .flat_map(|(_, _, rows)| rows.iter().copied())
            .filter(|row_id| !excluded_outside_rows.contains(row_id))
            .collect();
        if joint_allowed.is_empty() {
            joint_allowed = raw_members
                .iter()
                .flat_map(|(_, _, rows)| rows.iter().copied())
                .collect();
        }
        let mut bundles = Vec::with_capacity(raw_members.len());
        for (phrase_key, specs, rows) in raw_members {
            let owned_rows: BTreeSet<u64> = rows
                .into_iter()
                .filter(|row_id| joint_allowed.contains(row_id))
                .collect();
            let pruned_specs = prune_specs_to_allowed_rows(&specs, &owned_rows);
            bundles.push(ComponentMemberBundle {
                phrase_key,
                specs: pruned_specs,
                owned_rows,
            });
        }
        Ok((bundles, joint_allowed.into_iter().collect()))
    }

    fn commit_joint_component_rows_atomically(
        &mut self,
        members: &[ComponentMemberBundle],
        compiled_rows: &[CompiledRowPayload],
        mean_probability: f32,
        elapsed_ms: f64,
        step_history: &[OptimizationStepSnapshot],
    ) -> Result<usize, Qwen4NgramCompilerError> {
        let all_written_records = self.write_compiled_rows_to_disk(compiled_rows)?;
        for member in members {
            let member_records: Vec<TouchedRowRecord> = all_written_records
                .iter()
                .filter(|record| member.owned_rows.contains(&record.global_row_id))
                .cloned()
                .collect();
            self.apply_group_compile_metadata(
                &member.phrase_key,
                mean_probability,
                elapsed_ms,
                &member_records,
                step_history,
            );
        }
        let restored = self.restore_orphaned_rows_on_disk()?;
        self.ngram_store.sync_all()?;
        self.catalog_save_atomic()?;
        Ok(restored)
    }
}
