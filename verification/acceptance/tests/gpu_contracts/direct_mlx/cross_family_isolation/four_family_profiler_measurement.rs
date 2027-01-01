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

fn profile_single_family(family: SyntheticFamily, report_directory: &Path) {
    let runtime = initialize_harness_runtime();
    let fixture = build_synthetic_fixture(&runtime, family, COMPACT_PREFILL_TOKENS);
    let mut model = load_model_from_fixture(runtime, &fixture, true);
    model
        .enable_draft_tree_verification()
        .expect("draft-tree verification should enable");
    model.set_tree_pass_built_whole_for_measurement(true);
    let tree_rows = build_sixteen_row_branching_tree(fixture.anchor_token_id);

    // Warm up both prefill and 16-row verify so kernel compilation is excluded.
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
    let prefill_summary = measure_job(
        &mut PrefillProfileJob {
            job_name: format!("{}_prefill", family.label()),
            model: &model,
            prompt_tokens: &fixture.prompt_tokens,
            decoder_state: &mut prefill_state,
        },
        ReportLocation {
            title: "Four-family isolation prefill baseline",
            directory: report_directory,
            file_base: &format!("{}_prefill", family.label()),
        },
    )
    .expect("prefill profile should succeed");
    eprintln!(
        "[four-family-isolation-profile] family={} phase=prefill launches={} gpu_ms={:.3}",
        family.label(),
        prefill_summary.executed_node_count,
        prefill_summary.gpu_execution_microseconds / 1_000.0
    );

    let mut verify_base_state = empty_decoder_state(&model);
    let _ = model
        .forward_chunk(&fixture.prompt_tokens, 0, &mut verify_base_state)
        .expect("verify base prefill should succeed");
    let verify_summary = measure_job(
        &mut Verify16ProfileJob {
            job_name: format!("{}_verify16", family.label()),
            model: &model,
            tree_rows: &tree_rows,
            anchor_position: fixture.prompt_tokens.len() as u32,
            decoder_state: &mut verify_base_state,
        },
        ReportLocation {
            title: "Four-family isolation verify16 baseline",
            directory: report_directory,
            file_base: &format!("{}_verify16", family.label()),
        },
    )
    .expect("verify16 profile should succeed");
    eprintln!(
        "[four-family-isolation-profile] family={} phase=verify16 launches={} gpu_ms={:.3}",
        family.label(),
        verify_summary.executed_node_count,
        verify_summary.gpu_execution_microseconds / 1_000.0
    );
}

struct PrismPrefillJob<'model> {
    job_name: String,
    model: &'model prism_ternary::forward::PrismTernaryModel,
    prompt_tokens: &'model [u32],
    decoder_state: &'model mut RequestDecoderStateStack,
}

impl MeasuredJob for PrismPrefillJob<'_> {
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
            .forward_chunk_lazy(
                self.prompt_tokens,
                0,
                self.decoder_state,
                None,
                &mut PerformanceAttribution::disabled(),
            )
            .map_err(|error| error.to_string())?;
        self.decoder_state
            .restore_checkpoint(checkpoint)
            .map_err(|error| error.to_string())?;
        Ok(vec![logits])
    }
}

struct PrismVerify16Job<'model> {
    job_name: String,
    model: &'model prism_ternary::forward::PrismTernaryModel,
    tree_rows: &'model TreeRows,
    anchor_position: u32,
    decoder_state: &'model mut RequestDecoderStateStack,
}

impl MeasuredJob for PrismVerify16Job<'_> {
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
            .verify_draft_tree_for_measurement(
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

fn profile_prism_ternary(report_directory: &Path) {
    use prism_ternary::PrismTernaryArtifactValidator;
    use prism_ternary::forward::PrismTernaryModel;

    let family = SyntheticFamily::PrismTernary;
    let runtime = initialize_harness_runtime();
    let fixture = build_synthetic_fixture(&runtime, family, COMPACT_PREFILL_TOKENS);
    let mut artifact = PrismTernaryArtifactValidator::new()
        .validate(&fixture.model_directory, 64)
        .expect("prism-ternary validates synthetic fixture");
    let mut model = PrismTernaryModel::load_from_artifact(
        runtime,
        &mut artifact,
        false,
        256,
        &mut PerformanceAttribution::disabled(),
    )
    .expect("prism-ternary loads synthetic fixture");
    model
        .enable_draft_tree_verification()
        .expect("prism draft-tree verification enables");
    let tree_rows = build_sixteen_row_branching_tree(fixture.anchor_token_id);

    let mut warmup_state = model.empty_decoder_state(256).expect("warmup state");
    let _ = model
        .forward_chunk(&fixture.prompt_tokens, 0, &mut warmup_state)
        .expect("prism prefill warmup");
    let _ = model
        .verify_draft_tree_for_measurement(
            &tree_rows,
            fixture.prompt_tokens.len() as u32,
            &mut warmup_state,
            &[],
        )
        .expect("prism verify16 warmup");

    let mut prefill_state = model.empty_decoder_state(256).expect("prefill state");
    let prefill_summary = measure_job(
        &mut PrismPrefillJob {
            job_name: format!("{}_prefill", family.label()),
            model: &model,
            prompt_tokens: &fixture.prompt_tokens,
            decoder_state: &mut prefill_state,
        },
        ReportLocation {
            title: "Four-family isolation prefill baseline",
            directory: report_directory,
            file_base: &format!("{}_prefill", family.label()),
        },
    )
    .expect("prism prefill profile succeeds");
    eprintln!(
        "[four-family-isolation-profile] family={} phase=prefill launches={} gpu_ms={:.3}",
        family.label(),
        prefill_summary.executed_node_count,
        prefill_summary.gpu_execution_microseconds / 1_000.0
    );

    let mut verify_base_state = model.empty_decoder_state(256).expect("verify base state");
    let _ = model
        .forward_chunk(&fixture.prompt_tokens, 0, &mut verify_base_state)
        .expect("prism verify base prefill");
    let verify_summary = measure_job(
        &mut PrismVerify16Job {
            job_name: format!("{}_verify16", family.label()),
            model: &model,
            tree_rows: &tree_rows,
            anchor_position: fixture.prompt_tokens.len() as u32,
            decoder_state: &mut verify_base_state,
        },
        ReportLocation {
            title: "Four-family isolation verify16 baseline",
            directory: report_directory,
            file_base: &format!("{}_verify16", family.label()),
        },
    )
    .expect("prism verify16 profile succeeds");
    eprintln!(
        "[four-family-isolation-profile] family={} phase=verify16 launches={} gpu_ms={:.3}",
        family.label(),
        verify_summary.executed_node_count,
        verify_summary.gpu_execution_microseconds / 1_000.0
    );
}

struct DensePrefillJob<'model> {
    job_name: String,
    model: &'model qwen35_dense::forward::Qwen35DenseModel,
    prompt_tokens: &'model [u32],
    decoder_state: &'model mut RequestDecoderStateStack,
}

impl MeasuredJob for DensePrefillJob<'_> {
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
            .forward_chunk_lazy(
                self.prompt_tokens,
                0,
                self.decoder_state,
                None,
                &mut PerformanceAttribution::disabled(),
            )
            .map_err(|error| error.to_string())?;
        self.decoder_state
            .restore_checkpoint(checkpoint)
            .map_err(|error| error.to_string())?;
        Ok(vec![logits])
    }
}

struct DenseVerify16Job<'model> {
    job_name: String,
    model: &'model qwen35_dense::forward::Qwen35DenseModel,
    tree_rows: &'model TreeRows,
    anchor_position: u32,
    decoder_state: &'model mut RequestDecoderStateStack,
}

impl MeasuredJob for DenseVerify16Job<'_> {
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
            .verify_draft_tree_for_measurement(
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

fn profile_dense_qwen35(report_directory: &Path) {
    use qwen35_dense::Qwen35DenseArtifactValidator;
    use qwen35_dense::forward::Qwen35DenseModel;

    let family = SyntheticFamily::DenseQwen35;
    let runtime = initialize_harness_runtime();
    let fixture = build_synthetic_fixture(&runtime, family, COMPACT_PREFILL_TOKENS);
    let mut artifact = Qwen35DenseArtifactValidator::new()
        .validate(&fixture.model_directory, 64)
        .expect("qwen35-dense validates synthetic fixture");
    let mut model = Qwen35DenseModel::load_from_artifact(
        runtime,
        &mut artifact,
        Some(&fixture.model_directory),
        false,
        256,
        &mut PerformanceAttribution::disabled(),
    )
    .expect("qwen35-dense loads synthetic fixture");
    model
        .enable_draft_tree_verification()
        .expect("dense draft-tree verification enables");
    let tree_rows = build_sixteen_row_branching_tree(fixture.anchor_token_id);

    let mut warmup_state = model.empty_decoder_state(256).expect("warmup state");
    let _ = model
        .forward_chunk(&fixture.prompt_tokens, 0, &mut warmup_state)
        .expect("dense prefill warmup");
    let _ = model
        .verify_draft_tree_for_measurement(
            &tree_rows,
            fixture.prompt_tokens.len() as u32,
            &mut warmup_state,
            &[],
        )
        .expect("dense verify16 warmup");

    let mut prefill_state = model.empty_decoder_state(256).expect("prefill state");
    let prefill_summary = measure_job(
        &mut DensePrefillJob {
            job_name: format!("{}_prefill", family.label()),
            model: &model,
            prompt_tokens: &fixture.prompt_tokens,
            decoder_state: &mut prefill_state,
        },
        ReportLocation {
            title: "Four-family isolation prefill baseline",
            directory: report_directory,
            file_base: &format!("{}_prefill", family.label()),
        },
    )
    .expect("dense prefill profile succeeds");
    eprintln!(
        "[four-family-isolation-profile] family={} phase=prefill launches={} gpu_ms={:.3}",
        family.label(),
        prefill_summary.executed_node_count,
        prefill_summary.gpu_execution_microseconds / 1_000.0
    );

    let mut verify_base_state = model.empty_decoder_state(256).expect("verify base state");
    let _ = model
        .forward_chunk(&fixture.prompt_tokens, 0, &mut verify_base_state)
        .expect("dense verify base prefill");
    let verify_summary = measure_job(
        &mut DenseVerify16Job {
            job_name: format!("{}_verify16", family.label()),
            model: &model,
            tree_rows: &tree_rows,
            anchor_position: fixture.prompt_tokens.len() as u32,
            decoder_state: &mut verify_base_state,
        },
        ReportLocation {
            title: "Four-family isolation verify16 baseline",
            directory: report_directory,
            file_base: &format!("{}_verify16", family.label()),
        },
    )
    .expect("dense verify16 profile succeeds");
    eprintln!(
        "[four-family-isolation-profile] family={} phase=verify16 launches={} gpu_ms={:.3}",
        family.label(),
        verify_summary.executed_node_count,
        verify_summary.gpu_execution_microseconds / 1_000.0
    );
}

struct MoePrefillJob<'model> {
    job_name: String,
    model: &'model qwen35_moe::forward::Qwen35MoeModel,
    prompt_tokens: &'model [u32],
    decoder_state: &'model mut RequestDecoderStateStack,
}

impl MeasuredJob for MoePrefillJob<'_> {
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
            .forward_chunk_lazy(
                self.prompt_tokens,
                0,
                self.decoder_state,
                None,
                &mut PerformanceAttribution::disabled(),
            )
            .map_err(|error| error.to_string())?;
        self.decoder_state
            .restore_checkpoint(checkpoint)
            .map_err(|error| error.to_string())?;
        Ok(vec![logits])
    }
}

struct MoeVerify16Job<'model> {
    job_name: String,
    model: &'model qwen35_moe::forward::Qwen35MoeModel,
    tree_rows: &'model TreeRows,
    anchor_position: u32,
    decoder_state: &'model mut RequestDecoderStateStack,
}

impl MeasuredJob for MoeVerify16Job<'_> {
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
            .verify_draft_tree_for_measurement(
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

fn profile_qwen35_moe(report_directory: &Path) {
    use qwen35_moe::Qwen35MoeArtifactValidator;
    use qwen35_moe::forward::Qwen35MoeModel;

    let family = SyntheticFamily::SparseQwen35Moe;
    let runtime = initialize_harness_runtime();
    let fixture = build_synthetic_fixture(&runtime, family, COMPACT_PREFILL_TOKENS);
    let mut artifact = Qwen35MoeArtifactValidator::new()
        .validate(&fixture.model_directory, 64)
        .expect("qwen35-moe validates synthetic fixture");
    let mut model = Qwen35MoeModel::load_from_artifact(
        runtime,
        &mut artifact,
        &fixture.model_directory,
        false,
        256,
        true,
        &mut PerformanceAttribution::disabled(),
    )
    .expect("qwen35-moe loads synthetic fixture");
    model
        .enable_draft_tree_verification()
        .expect("qwen35-moe draft-tree verification enables");
    let tree_rows = build_sixteen_row_branching_tree(fixture.anchor_token_id);

    let mut warmup_state = model.empty_decoder_state(256).expect("warmup state");
    let _ = model
        .forward_chunk(&fixture.prompt_tokens, 0, &mut warmup_state)
        .expect("qwen35-moe prefill warmup");
    let _ = model
        .verify_draft_tree_for_measurement(
            &tree_rows,
            fixture.prompt_tokens.len() as u32,
            &mut warmup_state,
            &[],
        )
        .expect("qwen35-moe verify16 warmup");

    let mut prefill_state = model.empty_decoder_state(256).expect("prefill state");
    let prefill_summary = measure_job(
        &mut MoePrefillJob {
            job_name: format!("{}_prefill", family.label()),
            model: &model,
            prompt_tokens: &fixture.prompt_tokens,
            decoder_state: &mut prefill_state,
        },
        ReportLocation {
            title: "Four-family isolation prefill baseline",
            directory: report_directory,
            file_base: &format!("{}_prefill", family.label()),
        },
    )
    .expect("qwen35-moe prefill profile succeeds");
    eprintln!(
        "[four-family-isolation-profile] family={} phase=prefill launches={} gpu_ms={:.3}",
        family.label(),
        prefill_summary.executed_node_count,
        prefill_summary.gpu_execution_microseconds / 1_000.0
    );

    let mut verify_base_state = model.empty_decoder_state(256).expect("verify base state");
    let _ = model
        .forward_chunk(&fixture.prompt_tokens, 0, &mut verify_base_state)
        .expect("qwen35-moe verify base prefill");
    let verify_summary = measure_job(
        &mut MoeVerify16Job {
            job_name: format!("{}_verify16", family.label()),
            model: &model,
            tree_rows: &tree_rows,
            anchor_position: fixture.prompt_tokens.len() as u32,
            decoder_state: &mut verify_base_state,
        },
        ReportLocation {
            title: "Four-family isolation verify16 baseline",
            directory: report_directory,
            file_base: &format!("{}_verify16", family.label()),
        },
    )
    .expect("qwen35-moe verify16 profile succeeds");
    eprintln!(
        "[four-family-isolation-profile] family={} phase=verify16 launches={} gpu_ms={:.3}",
        family.label(),
        verify_summary.executed_node_count,
        verify_summary.gpu_execution_microseconds / 1_000.0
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
                profile_single_family(family, &report_directory);
            }
        }
    }
}
