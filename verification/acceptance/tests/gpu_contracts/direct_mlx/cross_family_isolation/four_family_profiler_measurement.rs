//! `mlx-performance-profiler` baseline measurement across all four synthetic
//! model topologies (`prefill` and `verify16`).
//!
//! Run with `cargo measure four-family-isolation-profile`.

use std::path::Path;

use mlx_bridge::MlxArray;
use mlx_performance_profiler::{MeasuredJob, ReportLocation, measure_job};
use model_serving::qwen4_exp::request_state::layer_and_qwen4_exp_state;
use model_serving::speculative_decoding::tree_rows::TreeRows;
use model_serving::{
    PerformanceAttribution, Qwen3_5MoEPagedExecutionMode, Qwen3_5TextModel,
    RequestDecoderStateStack,
};
use serial_test::serial;

use super::synthetic_four_family_fixtures::{
    COMPACT_PREFILL_TOKENS, SyntheticFamily, build_sixteen_row_branching_tree,
    build_synthetic_fixture, empty_decoder_state, initialize_harness_runtime,
    load_model_from_fixture,
};

const REPORT_SUBDIRECTORY: &str = "four-family-isolation-profile";

struct PrefillProfileJob<'model> {
    job_name: String,
    model: &'model Qwen3_5TextModel,
    prompt_tokens: &'model [u32],
    decoder_state: &'model mut RequestDecoderStateStack,
}

impl MeasuredJob for PrefillProfileJob<'_> {
    fn name(&self) -> &str {
        &self.job_name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let checkpoint = self
            .decoder_state
            .checkpoint()
            .map_err(|error| error.to_string())?;
        // Build all decoder layers lazily without LayerSubmission::PromptLayer
        // mid-pass evals so mlx-performance-profiler traces the full prefill
        // graph instead of only the post-eval output head tail.
        let (token_indices, token_count) = self
            .model
            .validated_token_indices(self.prompt_tokens, 0, None, self.decoder_state)
            .map_err(|error| error.to_string())?;
        let mut hidden_states = self
            .model
            .dispatch_embed_forward_tokens_with_host_ids(
                &token_indices,
                Some(self.prompt_tokens),
                self.decoder_state,
            )
            .map_err(|error| error.to_string())?;
        let mut attribution = PerformanceAttribution::disabled();
        let layer_count = self.model.config.layer_count() as usize;
        for layer_index in 0..layer_count {
            let layer_weights = self
                .model
                .forward_layer_weights(layer_index)
                .map_err(|error| error.to_string())?;
            let (layer_state, qwen4_state) =
                layer_and_qwen4_exp_state(self.decoder_state, layer_index)
                    .map_err(|error| error.to_string())?;
            hidden_states = self
                .model
                .forward_decoder_layer(
                    &hidden_states,
                    token_count,
                    0,
                    layer_index,
                    layer_weights.decoder_layer_weights(),
                    layer_state,
                    None,
                    None,
                    Qwen3_5MoEPagedExecutionMode::ProductionDefault,
                    qwen4_state,
                    &mut attribution,
                )
                .map_err(|error| error.to_string())?;
        }
        let logits = self
            .model
            .final_vocabulary_logits(&hidden_states, token_count)
            .map_err(|error| error.to_string())?;
        self.decoder_state
            .restore_checkpoint(checkpoint)
            .map_err(|error| error.to_string())?;
        Ok(vec![logits])
    }
}

struct Verify16ProfileJob<'model> {
    job_name: String,
    model: &'model Qwen3_5TextModel,
    tree_rows: &'model TreeRows,
    anchor_position: u32,
    decoder_state: &'model mut RequestDecoderStateStack,
}

impl MeasuredJob for Verify16ProfileJob<'_> {
    fn name(&self) -> &str {
        &self.job_name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let checkpoint = self
            .decoder_state
            .checkpoint()
            .map_err(|error| error.to_string())?;
        let (per_row_logits, taps) = self
            .model
            .build_verify_tree_outputs_for_measurement(
                self.tree_rows,
                self.anchor_position,
                self.decoder_state,
                &[],
            )
            .map_err(|error| error.to_string())?;
        self.decoder_state
            .restore_checkpoint(checkpoint)
            .map_err(|error| error.to_string())?;
        let mut outputs = vec![per_row_logits];
        outputs.extend(taps);
        Ok(outputs)
    }
}

fn profile_qwen4_four_lane(family: SyntheticFamily, report_directory: &Path) {
    let runtime = initialize_harness_runtime();
    let fixture = build_synthetic_fixture(&runtime, family, COMPACT_PREFILL_TOKENS);
    let mut model = load_model_from_fixture(runtime, &fixture, true);
    model
        .enable_draft_tree_verification()
        .expect("draft-tree verification should enable");
    model.set_tree_pass_built_whole_for_measurement(true);
    let tree_rows = build_sixteen_row_branching_tree(fixture.anchor_token_id);

    let mut warmup_state = empty_decoder_state(&model);
    let _ = model
        .forward_chunk(&fixture.prompt_tokens, 0, &mut warmup_state)
        .expect("prefill warmup should succeed");
    let _ = model
        .build_verify_tree_outputs_for_measurement(
            &tree_rows,
            fixture.prompt_tokens.len() as u32,
            &mut warmup_state,
            &[],
        )
        .expect("verify16 warmup should succeed");

    let mut prefill_state = empty_decoder_state(&model);
    measure_and_log_family_job(
        family,
        "prefill",
        report_directory,
        "Four-family isolation prefill baseline",
        &mut PrefillProfileJob {
            job_name: format!("{}_prefill", family.label()),
            model: &model,
            prompt_tokens: &fixture.prompt_tokens,
            decoder_state: &mut prefill_state,
        },
    );

    let mut verify_base_state = empty_decoder_state(&model);
    let _ = model
        .forward_chunk(&fixture.prompt_tokens, 0, &mut verify_base_state)
        .expect("verify base prefill should succeed");
    measure_and_log_family_job(
        family,
        "verify16",
        report_directory,
        "Four-family isolation verify16 baseline",
        &mut Verify16ProfileJob {
            job_name: format!("{}_verify16", family.label()),
            model: &model,
            tree_rows: &tree_rows,
            anchor_position: fixture.prompt_tokens.len() as u32,
            decoder_state: &mut verify_base_state,
        },
    );
}

trait IsolatedHybridMeasurementModel {
    fn enable_tree_verify(&mut self);
    fn new_state(&self, kv_growth_tokens: i32) -> RequestDecoderStateStack;
    fn eager_prefill(&self, prompt_tokens: &[u32], state: &mut RequestDecoderStateStack);
    fn lazy_prefill_logits(
        &self,
        prompt_tokens: &[u32],
        state: &mut RequestDecoderStateStack,
    ) -> Result<MlxArray, String>;
    fn lazy_verify16_outputs(
        &self,
        tree_rows: &TreeRows,
        anchor_position: u32,
        state: &mut RequestDecoderStateStack,
    ) -> Result<(MlxArray, Vec<MlxArray>), String>;
}

macro_rules! impl_isolated_hybrid_measurement_model {
    ($model_ty:path) => {
        impl IsolatedHybridMeasurementModel for $model_ty {
            fn enable_tree_verify(&mut self) {
                self.enable_draft_tree_verification()
                    .expect("draft-tree verification enables");
            }

            fn new_state(&self, kv_growth_tokens: i32) -> RequestDecoderStateStack {
                self.empty_decoder_state(kv_growth_tokens)
                    .expect("decoder state allocates")
            }

            fn eager_prefill(&self, prompt_tokens: &[u32], state: &mut RequestDecoderStateStack) {
                let _ = self
                    .forward_chunk(prompt_tokens, 0, state)
                    .expect("eager prefill succeeds");
            }

            fn lazy_prefill_logits(
                &self,
                prompt_tokens: &[u32],
                state: &mut RequestDecoderStateStack,
            ) -> Result<MlxArray, String> {
                self.forward_chunk_lazy(
                    prompt_tokens,
                    0,
                    state,
                    None,
                    &mut PerformanceAttribution::disabled(),
                )
                .map_err(|error| error.to_string())
            }

            fn lazy_verify16_outputs(
                &self,
                tree_rows: &TreeRows,
                anchor_position: u32,
                state: &mut RequestDecoderStateStack,
            ) -> Result<(MlxArray, Vec<MlxArray>), String> {
                self.verify_draft_tree_for_measurement(tree_rows, anchor_position, state, &[])
                    .map_err(|error| error.to_string())
            }
        }
    };
}

impl_isolated_hybrid_measurement_model!(prism_ternary::forward::PrismTernaryModel);
impl_isolated_hybrid_measurement_model!(qwen35_dense::forward::Qwen35DenseModel);
impl_isolated_hybrid_measurement_model!(qwen35_moe::forward::Qwen35MoeModel);

struct IsolatedPrefillJob<'model, M: IsolatedHybridMeasurementModel> {
    job_name: String,
    model: &'model M,
    prompt_tokens: &'model [u32],
    decoder_state: &'model mut RequestDecoderStateStack,
}

impl<M: IsolatedHybridMeasurementModel> MeasuredJob for IsolatedPrefillJob<'_, M> {
    fn name(&self) -> &str {
        &self.job_name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let checkpoint = self
            .decoder_state
            .checkpoint()
            .map_err(|error| error.to_string())?;
        let logits = self
            .model
            .lazy_prefill_logits(self.prompt_tokens, self.decoder_state)?;
        self.decoder_state
            .restore_checkpoint(checkpoint)
            .map_err(|error| error.to_string())?;
        Ok(vec![logits])
    }
}

struct IsolatedVerify16Job<'model, M: IsolatedHybridMeasurementModel> {
    job_name: String,
    model: &'model M,
    tree_rows: &'model TreeRows,
    anchor_position: u32,
    decoder_state: &'model mut RequestDecoderStateStack,
}

impl<M: IsolatedHybridMeasurementModel> MeasuredJob for IsolatedVerify16Job<'_, M> {
    fn name(&self) -> &str {
        &self.job_name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let checkpoint = self
            .decoder_state
            .checkpoint()
            .map_err(|error| error.to_string())?;
        let (per_row_logits, taps) = self.model.lazy_verify16_outputs(
            self.tree_rows,
            self.anchor_position,
            self.decoder_state,
        )?;
        self.decoder_state
            .restore_checkpoint(checkpoint)
            .map_err(|error| error.to_string())?;
        let mut outputs = vec![per_row_logits];
        outputs.extend(taps);
        Ok(outputs)
    }
}

fn measure_and_log_family_job(
    family: SyntheticFamily,
    phase: &str,
    report_directory: &Path,
    title: &str,
    job: &mut dyn MeasuredJob,
) {
    let summary = measure_job(
        job,
        ReportLocation {
            title,
            directory: report_directory,
            file_base: &format!("{}_{phase}", family.label()),
        },
    )
    .expect("family profiler job should succeed");
    eprintln!(
        "[four-family-isolation-profile] family={} phase={phase} launches={} gpu_ms={:.3}",
        family.label(),
        summary.executed_node_count,
        summary.gpu_execution_microseconds / 1_000.0
    );
}

fn profile_loaded_isolated_family<M: IsolatedHybridMeasurementModel>(
    family: SyntheticFamily,
    mut model: M,
    prompt_tokens: &[u32],
    anchor_token_id: u32,
    report_directory: &Path,
) {
    model.enable_tree_verify();
    let tree_rows = build_sixteen_row_branching_tree(anchor_token_id);

    let mut warmup_state = model.new_state(256);
    model.eager_prefill(prompt_tokens, &mut warmup_state);
    let _ = model
        .lazy_verify16_outputs(&tree_rows, prompt_tokens.len() as u32, &mut warmup_state)
        .expect("verify16 warmup succeeds");

    let mut prefill_state = model.new_state(256);
    measure_and_log_family_job(
        family,
        "prefill",
        report_directory,
        "Four-family isolation prefill baseline",
        &mut IsolatedPrefillJob {
            job_name: format!("{}_prefill", family.label()),
            model: &model,
            prompt_tokens,
            decoder_state: &mut prefill_state,
        },
    );

    let mut verify_base_state = model.new_state(256);
    model.eager_prefill(prompt_tokens, &mut verify_base_state);
    measure_and_log_family_job(
        family,
        "verify16",
        report_directory,
        "Four-family isolation verify16 baseline",
        &mut IsolatedVerify16Job {
            job_name: format!("{}_verify16", family.label()),
            model: &model,
            tree_rows: &tree_rows,
            anchor_position: prompt_tokens.len() as u32,
            decoder_state: &mut verify_base_state,
        },
    );
}

fn profile_prism_ternary(report_directory: &Path) {
    let family = SyntheticFamily::PrismTernary;
    let runtime = initialize_harness_runtime();
    let fixture = build_synthetic_fixture(&runtime, family, COMPACT_PREFILL_TOKENS);
    let mut artifact = prism_ternary::PrismTernaryArtifactValidator::new()
        .validate(&fixture.model_directory, 64)
        .expect("prism-ternary validates synthetic fixture");
    let model = prism_ternary::forward::PrismTernaryModel::load_from_artifact(
        runtime,
        &mut artifact,
        false,
        256,
        &mut PerformanceAttribution::disabled(),
    )
    .expect("prism-ternary loads synthetic fixture");
    profile_loaded_isolated_family(
        family,
        model,
        &fixture.prompt_tokens,
        fixture.anchor_token_id,
        report_directory,
    );
}

fn profile_dense_qwen35(report_directory: &Path) {
    let family = SyntheticFamily::DenseQwen35;
    let runtime = initialize_harness_runtime();
    let fixture = build_synthetic_fixture(&runtime, family, COMPACT_PREFILL_TOKENS);
    let mut artifact = qwen35_dense::Qwen35DenseArtifactValidator::new()
        .validate(&fixture.model_directory, 64)
        .expect("qwen35-dense validates synthetic fixture");
    let model = qwen35_dense::forward::Qwen35DenseModel::load_from_artifact(
        runtime,
        &mut artifact,
        Some(&fixture.model_directory),
        false,
        256,
        &mut PerformanceAttribution::disabled(),
    )
    .expect("qwen35-dense loads synthetic fixture");
    profile_loaded_isolated_family(
        family,
        model,
        &fixture.prompt_tokens,
        fixture.anchor_token_id,
        report_directory,
    );
}

fn profile_qwen35_moe(report_directory: &Path) {
    let family = SyntheticFamily::SparseQwen35Moe;
    let runtime = initialize_harness_runtime();
    let fixture = build_synthetic_fixture(&runtime, family, COMPACT_PREFILL_TOKENS);
    let mut artifact = qwen35_moe::Qwen35MoeArtifactValidator::new()
        .validate(&fixture.model_directory, 64)
        .expect("qwen35-moe validates synthetic fixture");
    let model = qwen35_moe::forward::Qwen35MoeModel::load_from_artifact(
        runtime,
        &mut artifact,
        &fixture.model_directory,
        false,
        256,
        true,
        &mut PerformanceAttribution::disabled(),
    )
    .expect("qwen35-moe loads synthetic fixture");
    profile_loaded_isolated_family(
        family,
        model,
        &fixture.prompt_tokens,
        fixture.anchor_token_id,
        report_directory,
    );
}

#[test]
#[ignore = "profiles all four synthetic architectures; run via cargo measure four-family-isolation-profile"]
#[serial]
fn should_profile_four_family_isolation_baselines() {
    let report_directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join(REPORT_SUBDIRECTORY);
    std::fs::create_dir_all(&report_directory).expect("report directory should create");
    for family in SyntheticFamily::ALL {
        match family {
            SyntheticFamily::DenseQwen35 => profile_dense_qwen35(&report_directory),
            SyntheticFamily::PrismTernary => profile_prism_ternary(&report_directory),
            SyntheticFamily::SparseQwen35Moe => profile_qwen35_moe(&report_directory),
            SyntheticFamily::Qwen4HybridFourLane => {
                profile_qwen4_four_lane(family, &report_directory);
            }
        }
    }
}
