//! Paired 12-round `mlx-performance-profiler` audit and single end-to-end
//! served confirmation for isolated `qwen35-dense` models (`Qwen3.8-27B` and
//! `Qwen3.5-0.8B`, Epic #3765).
//!
//! Run with:
//! `cargo measure qwen35-dense-profiler-audit --configuration PATH`

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;

use ipc_protocol::worker_chunking_test_support::worker_chunking_with_prompt_chunks;
use mlx_performance_profiler::{MeasuredProcedure, ReportLocation, compare_procedures};
use model_primitives::PerformanceAttribution;
use model_serving::{AstroSsdPromptCacheDiskStoreConfig, DynInferenceEngine};
use qwen35_dense::forward::Qwen35DenseModel;
use qwen35_dense::policy::resolve_qwen35_dense_execution_policy;
use qwen35_dense::serving::Qwen35DenseTextEngine;
use qwen35_dense::{
    Qwen35DenseArtifactValidator, Qwen35DenseChatStart, Qwen35DenseChatStartup,
    start_qwen35_dense_chat,
};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;
use text_generation::RequestDecoderStateStack;
use text_generation::layers::hybrid_model::{
    HybridLayerForwardModel, prefill_hybrid_chunk_state_only,
};
use text_generation::speculative::engine_draft_runtime::{
    DraftRuntimeLoadOutcome, SpeculativeDraftRuntime,
};

use super::qwen35_dense_decode_profiler::run_decode_or_dflash2_race;
use super::served_chat_throughput_harness::{
    DEFAULT_MLX_BUFFER_CACHE_LIMIT_BYTES, SHORT_CODING_PROMPT, SYNTHETIC_CODING_FIXTURE,
    log_profiler_comparison, log_served_confirmation_suite, long_coding_prompt_text,
    run_served_chat_request, temporary_astro_ssd_prompt_cache_config,
};

pub(super) const AUDIT_LOG_TAG: &str = "qwen35-dense-audit";
const SERVED_LOG_TAG: &str = "qwen35-dense-served";
const REPORT_SUBDIRECTORY: &str = "qwen35-dense-profiler-audit";
pub(super) const DENSE_SAMPLING_TEMPERATURE_THOUSANDTHS: u16 = 700;

pub(super) struct DenseAuditContext {
    pub(super) model: RefCell<Qwen35DenseModel>,
    pub(super) draft_runtime: Option<Box<SpeculativeDraftRuntime>>,
    pub(super) prompt_tokens_2048: Vec<u32>,
    pub(super) cadence_prompt_chunk: Vec<u32>,
    pub(super) rotating_layer_count: usize,
}

#[tokio::test]
#[ignore = "profiles an installed qwen35-dense model via cargo measure qwen35-dense-profiler-audit --configuration PATH"]
#[file_serial]
async fn should_profile_and_confirm_qwen35_dense_prefill_and_decode() {
    let _gpu_guard = crate::common::direct_mlx_test_guard().await;
    let run_context = test_harness::test_run::TestRunContext::current();
    let model_directory = run_context.required_model_directory();
    let memory_limit_bytes = usize::try_from(
        run_context
            .configuration
            .paging_experiment
            .maximum_mlx_memory_bytes()
            .expect("valid paging_experiment memory limit"),
    )
    .unwrap_or(24 << 30);
    let report_directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join(REPORT_SUBDIRECTORY);
    std::fs::create_dir_all(&report_directory).expect("report directory created");

    let audit_context = Rc::new(load_dense_audit_context(
        &model_directory,
        memory_limit_bytes,
    ));
    run_gdn_chunkwise_vs_sequential_race(&audit_context, &report_directory);
    run_prefill_submission_cadence_race(&audit_context, &report_directory);
    run_decode_or_dflash2_race(&audit_context, &report_directory);
    drop(audit_context);

    run_served_engine_confirmation(&model_directory, memory_limit_bytes).await;
}

fn load_dense_audit_context(
    model_directory: &Path,
    memory_limit_bytes: usize,
) -> DenseAuditContext {
    let mut validated_artifact = Qwen35DenseArtifactValidator::new()
        .validate(model_directory, 512)
        .expect("qwen35-dense artifact validates");
    let tokenizer_json_bytes = validated_artifact.tokenizer_bytes().map(<[u8]>::to_vec);
    let hidden_size = validated_artifact.config().hidden_size() as usize;
    let execution_policy = resolve_qwen35_dense_execution_policy(hidden_size);
    let prompt_tokens_4096 = encode_repeated_coding_tokens(
        tokenizer_json_bytes
            .as_deref()
            .expect("tokenizer.json bytes present"),
        4_096,
    );
    let prompt_tokens_2048 = prompt_tokens_4096[..2_048].to_vec();
    let cadence_chunk_len = if hidden_size >= 4_096 { 512 } else { 2_048 };
    let cadence_prompt_chunk = prompt_tokens_4096[..cadence_chunk_len].to_vec();

    let memory_limits =
        MlxMemoryLimits::new(memory_limit_bytes, DEFAULT_MLX_BUFFER_CACHE_LIMIT_BYTES)
            .expect("valid MLX memory limits");
    let mlx_runtime = MlxRuntime::initialize(memory_limits).expect("MLX runtime initializes");
    let mut attribution = PerformanceAttribution::disabled();
    let mut model = Qwen35DenseModel::load_from_artifact(
        mlx_runtime,
        &mut validated_artifact,
        Some(model_directory),
        false,
        256,
        &mut attribution,
    )
    .expect("qwen35-dense model loads");
    let layer_config = model.hybrid_layer_config();
    model
        .kernels
        .apply_execution_policy(
            &model.runtime,
            layer_config,
            execution_policy,
            &mut attribution,
        )
        .expect("execution policy applies");

    let draft_runtime = match SpeculativeDraftRuntime::load_for_model_with_node_budget_override(
        &mut model,
        memory_limit_bytes,
        model_directory,
        execution_policy.draft_tree_node_budget_override,
        &mut attribution,
    ) {
        Ok(DraftRuntimeLoadOutcome::Loaded(loaded_drafter)) => {
            let uses_register_ordered = model.kernels.register_ordered_kernels.is_some();
            let _ = model.install_draft_vocabulary(
                tokenizer_json_bytes.as_deref(),
                memory_limit_bytes,
                uses_register_ordered,
            );
            Some(loaded_drafter)
        }
        _ => None,
    };
    // Rotate across at least 12 layers so streamed layer weights exceed GPU L2/SLC.
    let rotating_layer_count = layer_config.layer_count.min(12);
    eprintln!(
        "[{AUDIT_LOG_TAG}] loaded hidden={hidden_size} layers={} gdn_chunkwise_nax={} \
         drafter={} shortlist={}",
        layer_config.layer_count,
        model.kernels.gdn_chunkwise_nax_kernels.is_some(),
        draft_runtime.is_some(),
        model.draft_vocabulary.is_some(),
    );
    DenseAuditContext {
        model: RefCell::new(model),
        draft_runtime,
        prompt_tokens_2048,
        cadence_prompt_chunk,
        rotating_layer_count,
    }
}

fn encode_repeated_coding_tokens(tokenizer_json_bytes: &[u8], minimum_tokens: usize) -> Vec<u32> {
    let tokenizer = tokenizers::Tokenizer::from_bytes(tokenizer_json_bytes)
        .expect("tokenizer loads from bytes");
    let encoded_fixture = tokenizer
        .encode(SYNTHETIC_CODING_FIXTURE, false)
        .expect("synthetic coding fixture encodes");
    let mut repeated_token_ids: Vec<u32> = encoded_fixture.get_ids().to_vec();
    while repeated_token_ids.len() < minimum_tokens {
        repeated_token_ids.extend_from_slice(encoded_fixture.get_ids());
    }
    repeated_token_ids
}

struct GdnPrefillSliceProcedure {
    audit_context: Rc<DenseAuditContext>,
    enable_chunkwise_nax: bool,
    decoder_state: Option<RequestDecoderStateStack>,
}

impl MeasuredProcedure for GdnPrefillSliceProcedure {
    fn name(&self) -> &str {
        if self.enable_chunkwise_nax {
            "gdn_chunkwise_nax"
        } else {
            "gdn_sequential"
        }
    }

    fn prepare(&mut self) -> Result<(), String> {
        let mut model = self.audit_context.model.borrow_mut();
        if let Some(chunkwise_kernels) = model.kernels.gdn_chunkwise_nax_kernels.as_mut() {
            chunkwise_kernels.set_enabled(self.enable_chunkwise_nax);
        }
        self.decoder_state = Some(
            model
                .empty_decoder_state(256)
                .map_err(|error| error.to_string())?,
        );
        Ok(())
    }

    fn run(&mut self) -> Result<(), String> {
        let model = self.audit_context.model.borrow();
        let decoder_state = self
            .decoder_state
            .as_mut()
            .expect("decoder state prepared before run");
        let mut hidden_states = model
            .embed_tokens(&self.audit_context.prompt_tokens_2048)
            .map_err(|error| error.to_string())?;
        let mut attribution = PerformanceAttribution::disabled();
        for layer_index in 0..self.audit_context.rotating_layer_count {
            let layer_state = decoder_state
                .layer_mut(layer_index)
                .ok_or("missing decoder layer state")?;
            hidden_states = model
                .forward_hybrid_layer(
                    &hidden_states,
                    2_048,
                    0,
                    layer_index,
                    layer_state,
                    None,
                    &mut attribution,
                )
                .map_err(|error| error.to_string())?;
            model
                .runtime
                .evaluate_arrays(&[&hidden_states])
                .map_err(|error| error.to_string())?;
        }
        Ok(())
    }
}

fn run_gdn_chunkwise_vs_sequential_race(
    audit_context: &Rc<DenseAuditContext>,
    report_directory: &Path,
) {
    let mut sequential_procedure = GdnPrefillSliceProcedure {
        audit_context: Rc::clone(audit_context),
        enable_chunkwise_nax: false,
        decoder_state: None,
    };
    let mut chunkwise_nax_procedure = GdnPrefillSliceProcedure {
        audit_context: Rc::clone(audit_context),
        enable_chunkwise_nax: true,
        decoder_state: None,
    };
    let _ = sequential_procedure
        .prepare()
        .and_then(|()| sequential_procedure.run());
    let _ = chunkwise_nax_procedure
        .prepare()
        .and_then(|()| chunkwise_nax_procedure.run());
    let comparison = compare_procedures(
        &mut sequential_procedure,
        &mut chunkwise_nax_procedure,
        ReportLocation {
            title: "GDN sequential vs NAX chunkwise",
            directory: report_directory,
            file_base: "gdn_nax",
        },
    )
    .expect("GDN chunkwise profiler comparison succeeds");
    if let Some(chunkwise_kernels) = audit_context
        .model
        .borrow_mut()
        .kernels
        .gdn_chunkwise_nax_kernels
        .as_mut()
    {
        chunkwise_kernels.set_enabled(true);
    }
    log_profiler_comparison(
        AUDIT_LOG_TAG,
        "gdn_sequential_vs_chunkwise_nax",
        &comparison,
    );
}

struct PrefillCadenceProcedure {
    audit_context: Rc<DenseAuditContext>,
    procedure_label: &'static str,
    submission_interval: usize,
    decoder_state: Option<RequestDecoderStateStack>,
}

impl MeasuredProcedure for PrefillCadenceProcedure {
    fn name(&self) -> &str {
        self.procedure_label
    }

    fn prepare(&mut self) -> Result<(), String> {
        let mut model = self.audit_context.model.borrow_mut();
        model.kernels.prefill_layer_submission_interval = self.submission_interval;
        self.decoder_state = Some(
            model
                .empty_decoder_state(256)
                .map_err(|error| error.to_string())?,
        );
        Ok(())
    }

    fn run(&mut self) -> Result<(), String> {
        let model = self.audit_context.model.borrow();
        let decoder_state = self
            .decoder_state
            .as_mut()
            .expect("decoder state prepared before run");
        let mut attribution = PerformanceAttribution::disabled();
        let _ = prefill_hybrid_chunk_state_only(
            &*model,
            &self.audit_context.cadence_prompt_chunk,
            0,
            decoder_state,
            None,
            None,
            &mut attribution,
        )
        .map_err(|error| error.to_string())?;
        Ok(())
    }
}

fn run_prefill_submission_cadence_race(
    audit_context: &Rc<DenseAuditContext>,
    report_directory: &Path,
) {
    let hidden_size = audit_context.model.borrow().config.hidden_size() as usize;
    let saved_interval = audit_context
        .model
        .borrow()
        .kernels
        .prefill_layer_submission_interval;
    let cadence_pairs: &[(&'static str, usize, &'static str, usize)] = if hidden_size <= 1_536 {
        &[
            ("cadence_4", 4, "cadence_1", 1),
            ("cadence_4", 4, "cadence_0_whole", 0),
        ]
    } else {
        &[("cadence_4", 4, "cadence_1", 1)]
    };
    for &(baseline_label, baseline_interval, candidate_label, candidate_interval) in cadence_pairs {
        let mut baseline_procedure = PrefillCadenceProcedure {
            audit_context: Rc::clone(audit_context),
            procedure_label: baseline_label,
            submission_interval: baseline_interval,
            decoder_state: None,
        };
        let mut candidate_procedure = PrefillCadenceProcedure {
            audit_context: Rc::clone(audit_context),
            procedure_label: candidate_label,
            submission_interval: candidate_interval,
            decoder_state: None,
        };
        let _ = baseline_procedure
            .prepare()
            .and_then(|()| baseline_procedure.run());
        let _ = candidate_procedure
            .prepare()
            .and_then(|()| candidate_procedure.run());
        let comparison = compare_procedures(
            &mut baseline_procedure,
            &mut candidate_procedure,
            ReportLocation {
                title: "Prefill submission cadence",
                directory: report_directory,
                file_base: candidate_label,
            },
        )
        .expect("prefill cadence race succeeds");
        log_profiler_comparison(
            AUDIT_LOG_TAG,
            &format!("prefill_{baseline_label}_vs_{candidate_label}"),
            &comparison,
        );
    }
    audit_context
        .model
        .borrow_mut()
        .kernels
        .prefill_layer_submission_interval = saved_interval;
}

async fn run_served_engine_confirmation(model_directory: &Path, memory_limit_bytes: usize) {
    let prompt_cache_tempdir = tempfile::tempdir().expect("temporary prompt cache directory");
    let model_identifier = model_directory
        .file_name()
        .expect("model directory basename")
        .to_string_lossy()
        .into_owned();
    let long_prompt = long_coding_prompt_text();

    let (uncached_processor, mut uncached_engine) =
        start_served_dense_engine(model_directory, &model_identifier, memory_limit_bytes, None)
            .await;
    let _ = run_served_chat_request(
        &uncached_processor,
        &mut uncached_engine,
        &model_identifier,
        1,
        "Say hi.",
        8,
        DENSE_SAMPLING_TEMPERATURE_THOUSANDTHS,
    )
    .await;
    let short_prompt_metrics = run_served_chat_request(
        &uncached_processor,
        &mut uncached_engine,
        &model_identifier,
        2,
        SHORT_CODING_PROMPT,
        256,
        DENSE_SAMPLING_TEMPERATURE_THOUSANDTHS,
    )
    .await;
    let long_prefill_metrics = run_served_chat_request(
        &uncached_processor,
        &mut uncached_engine,
        &model_identifier,
        3,
        &long_prompt,
        1,
        DENSE_SAMPLING_TEMPERATURE_THOUSANDTHS,
    )
    .await;
    drop(uncached_engine);

    let prompt_cache_config =
        temporary_astro_ssd_prompt_cache_config(prompt_cache_tempdir.path(), &model_identifier);
    let (cached_processor, mut cached_engine) = start_served_dense_engine(
        model_directory,
        &model_identifier,
        memory_limit_bytes,
        Some(prompt_cache_config),
    )
    .await;
    let _ = run_served_chat_request(
        &cached_processor,
        &mut cached_engine,
        &model_identifier,
        10,
        &long_prompt,
        4,
        DENSE_SAMPLING_TEMPERATURE_THOUSANDTHS,
    )
    .await;
    let long_decode_metrics = run_served_chat_request(
        &cached_processor,
        &mut cached_engine,
        &model_identifier,
        11,
        &long_prompt,
        256,
        DENSE_SAMPLING_TEMPERATURE_THOUSANDTHS,
    )
    .await;

    log_served_confirmation_suite(
        SERVED_LOG_TAG,
        &model_identifier,
        &short_prompt_metrics,
        &long_prefill_metrics,
        &long_decode_metrics,
    );
}

async fn start_served_dense_engine(
    model_directory: &Path,
    model_identifier: &str,
    memory_limit_bytes: usize,
    astro_ssd_prompt_cache: Option<AstroSsdPromptCacheDiskStoreConfig>,
) -> (
    qwen35_dense::Qwen3_5GenerationProcessor,
    Qwen35DenseTextEngine,
) {
    let mut chunking = worker_chunking_with_prompt_chunks(None, 2_048);
    chunking.experimental_in_memory_prefix_adoption_enabled = false;
    let Qwen35DenseChatStartup {
        generation_processor,
        mut inference_engine,
        ..
    } = start_qwen35_dense_chat(Qwen35DenseChatStart {
        model_directory: model_directory.to_path_buf(),
        model_id: model_identifier.to_owned(),
        active_memory_limit_bytes: memory_limit_bytes,
        mlx_buffer_cache_limit_bytes: DEFAULT_MLX_BUFFER_CACHE_LIMIT_BYTES,
        maximum_context_tokens: 32_768,
        maximum_output_tokens: 1_024,
        chunking,
        performance_attribution_enabled: false,
        astro_ssd_prompt_cache,
    })
    .expect("qwen35-dense startup succeeds");
    inference_engine
        .load_boxed()
        .await
        .expect("qwen35-dense engine loads");
    (generation_processor, inference_engine)
}
