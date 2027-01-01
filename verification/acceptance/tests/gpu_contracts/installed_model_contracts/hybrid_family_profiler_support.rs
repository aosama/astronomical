//! Generic `mlx-performance-profiler` prefill and `DFlash2` procedures shared
//! across isolated 1-lane hybrid families (`qwen35-dense`, `qwen35-moe`, and
//! `prism-ternary`) for Epic #3765.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use mlx_performance_profiler::MeasuredProcedure;
use model_primitives::PerformanceAttribution;
use model_serving::speculative_decoding::dflash_drafter::{
    DFlashDraftTarget, StaticShortlistLookup,
};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use text_generation::RequestDecoderStateStack;
use text_generation::layers::hybrid_model::{
    HybridKernelState, HybridLayerForwardModel, HybridTapCaptureSpec,
    forward_hybrid_serving_stretch, prefill_hybrid_chunk_state_only,
};
use text_generation::speculative::draft_round_target::DraftRoundModel;
use text_generation::speculative::draft_session::DraftSession;
use text_generation::speculative::draft_tree_round::{
    DraftTreeRoundRequest, resolve_capture_tap_layer_ids, run_draft_tree_round,
};
use text_generation::speculative::engine_draft_runtime::{
    DraftRuntimeLoadOutcome, SpeculativeDraftRuntime,
};
use text_generation::speculative::speculation_session_admission::VerificationTokenChoice;

use super::served_chat_throughput_harness::{
    DEFAULT_MLX_BUFFER_CACHE_LIMIT_BYTES, SYNTHETIC_CODING_FIXTURE, warmup_and_compare_procedures,
};
use crate::stored_prompt_state::StoredPromptState;

/// Mutable kernel-state access plus empty decoder-state creation for generic
/// 1-lane hybrid profiler procedures.
pub trait ProfilableHybridModel:
    HybridLayerForwardModel + DraftRoundModel + DFlashDraftTarget
{
    fn hybrid_kernels_mut(&mut self) -> &mut HybridKernelState;
    fn runtime_and_hybrid_kernels_mut(&mut self) -> (&MlxRuntime, &mut HybridKernelState);
    fn new_empty_decoder_state(
        &self,
        kv_growth_tokens: usize,
    ) -> Result<RequestDecoderStateStack, String>;
    fn optional_static_shortlist_lookup(&self) -> Option<std::sync::Arc<StaticShortlistLookup>>;
    fn install_optional_shortlist(
        &mut self,
        tokenizer_bytes: Option<&[u8]>,
        memory_limit_bytes: usize,
        uses_register_ordered: bool,
    );
}

#[macro_export]
macro_rules! impl_profilable_hybrid_model {
    ($model_ty:path) => {
        impl
            $crate::installed_model_contracts::hybrid_family_profiler_support::ProfilableHybridModel
            for $model_ty
        {
            fn hybrid_kernels_mut(
                &mut self,
            ) -> &mut text_generation::layers::hybrid_model::HybridKernelState {
                &mut self.kernels
            }

            fn runtime_and_hybrid_kernels_mut(
                &mut self,
            ) -> (
                &runtime_integration::MlxRuntime,
                &mut text_generation::layers::hybrid_model::HybridKernelState,
            ) {
                (&self.runtime, &mut self.kernels)
            }

            fn new_empty_decoder_state(
                &self,
                kv_growth_tokens: usize,
            ) -> Result<text_generation::RequestDecoderStateStack, String> {
                self.empty_decoder_state(kv_growth_tokens as i32)
                    .map_err(|err| err.to_string())
            }

            fn optional_static_shortlist_lookup(
                &self,
            ) -> Option<
                std::sync::Arc<
                    model_serving::speculative_decoding::dflash_drafter::StaticShortlistLookup,
                >,
            > {
                self.static_shortlist_lookup()
            }

            fn install_optional_shortlist(
                &mut self,
                tokenizer_bytes: Option<&[u8]>,
                memory_limit_bytes: usize,
                uses_register_ordered: bool,
            ) {
                let _ = self.install_draft_vocabulary(
                    tokenizer_bytes,
                    memory_limit_bytes,
                    uses_register_ordered,
                );
            }
        }
    };
}

#[macro_export]
macro_rules! define_hybrid_family_profiler_audit_test {
    (
        test_fn = $test_fn:ident,
        ignore_msg = $ignore_msg:literal,
        model_ty = $model_ty:path,
        chat_family = $chat_family:ty,
        default_gib = $default_gib:expr,
        report_subdir = $report_subdir:literal,
        served_tag = $served_tag:literal,
        race_fn = $race_fn:ident
    ) => {
        $crate::impl_profilable_hybrid_model!($model_ty);

        #[tokio::test]
        #[ignore = $ignore_msg]
        #[serial_test::file_serial]
        async fn $test_fn() {
            let _gpu_guard = $crate::common::direct_mlx_test_guard().await;
            let (model_dir, mem_bytes, Some(report_dir)) =
                $crate::installed_model_contracts::hybrid_family_profiler_support::resolve_audit_run_inputs(
                    $default_gib,
                    Some($report_subdir),
                )
            else {
                unreachable!();
            };
            $race_fn(
                &$crate::installed_model_contracts::hybrid_family_profiler_support::HybridAuditInputs {
                    model_directory: &model_dir,
                    memory_limit_bytes: mem_bytes,
                    report_directory: &report_dir,
                },
            );
            $crate::installed_model_contracts::served_chat_throughput_harness::run_chat_family_served_confirmation::<$chat_family>(
                $served_tag,
                &model_dir,
                mem_bytes,
                700,
                256,
            )
            .await;
        }
    };
}

/// Runs the common GDN chunkwise NAX race, optional prefill cadence races, and
/// optional `DFlash2` round race (or fallback plain-decode hook) on a loaded
/// `ProfilableHybridModel`.
#[allow(clippy::too_many_arguments)]
pub fn execute_hybrid_profiler_race_suite<M: ProfilableHybridModel + 'static>(
    audit_tag: &str,
    model: M,
    drafter: Option<&Rc<SpeculativeDraftRuntime>>,
    prompt_tokens: &[u32],
    cadence_chunk_len: usize,
    cadence_pairs: &[(&'static str, usize, &'static str, usize)],
    decode_interval: usize,
    temperature_thousandths: u16,
    report_directory: &Path,
    no_drafter_hook: Option<fn(&Rc<RefCell<M>>, &[u32], &Path)>,
) {
    let prompt_2048 = Rc::new(prompt_tokens[..2_048].to_vec());
    let cadence_chunk = Rc::new(prompt_tokens[..cadence_chunk_len].to_vec());
    let rotating_layers = model.hybrid_config().layer_count.min(12);
    let shared_model = Rc::new(RefCell::new(model));
    run_generic_gdn_chunkwise_race(
        audit_tag,
        &shared_model,
        &prompt_2048,
        rotating_layers,
        report_directory,
    );
    if !cadence_pairs.is_empty() {
        run_generic_prefill_cadence_races(
            audit_tag,
            &shared_model,
            &cadence_chunk,
            cadence_pairs,
            report_directory,
        );
    }
    if let Some(draft_rt) = drafter {
        run_generic_dflash2_round_race(
            audit_tag,
            &shared_model,
            draft_rt,
            &prompt_2048[..256],
            decode_interval,
            temperature_thousandths,
            report_directory,
        );
    } else if let Some(hook) = no_drafter_hook {
        hook(&shared_model, &cadence_chunk[..64], report_directory);
    }
    drop(shared_model);
    let _ =
        initialize_audit_mlx_runtime(8 << 30).synchronize_gpu_stream_and_clear_mlx_buffer_cache();
}

/// Resolves `(model_directory, memory_limit_bytes, optional_report_directory)`
/// from `TestRunContext::current()`.
pub fn resolve_audit_run_inputs(
    default_memory_gib: usize,
    report_subdirectory: Option<&str>,
) -> (PathBuf, usize, Option<PathBuf>) {
    let run_context = test_harness::test_run::TestRunContext::current();
    let model_directory = run_context.required_model_directory();
    let memory_limit_bytes = usize::try_from(
        run_context
            .configuration
            .paging_experiment
            .maximum_mlx_memory_bytes()
            .expect("valid paging_experiment memory limit"),
    )
    .unwrap_or(default_memory_gib << 30);
    let report_directory = report_subdirectory.map(|subdir| {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(subdir);
        std::fs::create_dir_all(&dir).expect("report directory created");
        dir
    });
    (model_directory, memory_limit_bytes, report_directory)
}

/// Initializes an `MlxRuntime` for direct profiler races.
pub fn initialize_audit_mlx_runtime(memory_limit_bytes: usize) -> MlxRuntime {
    let limits = MlxMemoryLimits::new(memory_limit_bytes, DEFAULT_MLX_BUFFER_CACHE_LIMIT_BYTES)
        .expect("valid MLX memory limits");
    MlxRuntime::initialize(limits).expect("MLX runtime initializes")
}

/// Bundled runtime inputs for an installed-model hybrid profiler audit.
pub struct HybridAuditInputs<'path> {
    pub model_directory: &'path Path,
    pub memory_limit_bytes: usize,
    pub report_directory: &'path Path,
}

/// Copies optional `tokenizer.json` bytes and encodes `4,096` repeated tokens of
/// `SYNTHETIC_CODING_FIXTURE`.
pub fn extract_tokenizer_and_4096_tokens(
    tokenizer_bytes: Option<&[u8]>,
) -> (Option<Vec<u8>>, Vec<u32>) {
    let owned = tokenizer_bytes.map(<[u8]>::to_vec);
    let tokens = encode_repeated_fixture_tokens(owned.as_deref().expect("tokenizer.json"), 4_096);
    (owned, tokens)
}

/// Applies `policy` to `model`, loads optional `drafter/` + shortlist, and runs
/// `execute_hybrid_profiler_race_suite`.
#[allow(clippy::too_many_arguments)]
pub fn apply_policy_and_execute_hybrid_races<M: ProfilableHybridModel + 'static>(
    audit_tag: &str,
    mut model: M,
    policy: text_generation::family_execution_policy::FamilyExecutionPolicy,
    (tokenizer_bytes, prompt_tokens): (Option<&[u8]>, &[u32]),
    inputs: &HybridAuditInputs<'_>,
    cadence_chunk_len: usize,
    cadence_pairs: &[(&'static str, usize, &'static str, usize)],
    no_drafter_hook: Option<fn(&Rc<RefCell<M>>, &[u32], &Path)>,
) {
    let mut attribution = PerformanceAttribution::disabled();
    let cfg = model.hybrid_config();
    let (runtime, kernels) = model.runtime_and_hybrid_kernels_mut();
    kernels
        .apply_execution_policy(runtime, cfg, policy, &mut attribution)
        .expect("family execution policy applies");
    let drafter = load_optional_drafter_and_shortlist(
        &mut model,
        tokenizer_bytes,
        inputs.memory_limit_bytes,
        inputs.model_directory,
        policy.draft_tree_node_budget_override,
        &mut attribution,
    );
    execute_hybrid_profiler_race_suite(
        audit_tag,
        model,
        drafter.as_ref(),
        prompt_tokens,
        cadence_chunk_len,
        cadence_pairs,
        policy.decode_layer_submission_interval,
        700,
        inputs.report_directory,
        no_drafter_hook,
    );
}
/// Loads an optional `SpeculativeDraftRuntime` (`drafter/`) and installs the
/// target's two-tier `DraftVocabulary` shortlist when present.
pub fn load_optional_drafter_and_shortlist<M: ProfilableHybridModel>(
    model: &mut M,
    tokenizer_bytes: Option<&[u8]>,
    memory_limit_bytes: usize,
    model_directory: &Path,
    node_budget_override: Option<usize>,
    attribution: &mut PerformanceAttribution,
) -> Option<Rc<SpeculativeDraftRuntime>> {
    match SpeculativeDraftRuntime::load_for_model_with_node_budget_override(
        model,
        memory_limit_bytes,
        model_directory,
        node_budget_override,
        attribution,
    ) {
        Ok(DraftRuntimeLoadOutcome::Loaded(loaded)) => {
            let uses_reg = model.hybrid_kernels().register_ordered_kernels.is_some();
            model.install_optional_shortlist(tokenizer_bytes, memory_limit_bytes, uses_reg);
            Some(Rc::from(*loaded))
        }
        _ => None,
    }
}

/// Tokenizes `SYNTHETIC_CODING_FIXTURE` with `tokenizer_json_bytes` and repeats
/// until at least `minimum_tokens` IDs are buffered.
pub fn encode_repeated_fixture_tokens(
    tokenizer_json_bytes: &[u8],
    minimum_tokens: usize,
) -> Vec<u32> {
    let tokenizer = tokenizers::Tokenizer::from_bytes(tokenizer_json_bytes)
        .expect("tokenizer loads from bytes");
    let encoded_fixture = tokenizer
        .encode(SYNTHETIC_CODING_FIXTURE, false)
        .expect("synthetic coding fixture encodes");
    let mut token_ids: Vec<u32> = encoded_fixture.get_ids().to_vec();
    while token_ids.len() < minimum_tokens {
        token_ids.extend_from_slice(encoded_fixture.get_ids());
    }
    token_ids
}

struct GenericGdnSliceProcedure<M: ProfilableHybridModel> {
    model: Rc<RefCell<M>>,
    prompt_tokens_2048: Rc<Vec<u32>>,
    rotating_layer_count: usize,
    enable_chunkwise_nax: bool,
    decoder_state: Option<RequestDecoderStateStack>,
}

impl<M: ProfilableHybridModel> MeasuredProcedure for GenericGdnSliceProcedure<M> {
    fn name(&self) -> &str {
        if self.enable_chunkwise_nax {
            "gdn_chunkwise_nax"
        } else {
            "gdn_sequential"
        }
    }

    fn prepare(&mut self) -> Result<(), String> {
        let mut model = self.model.borrow_mut();
        if let Some(nax) = model
            .hybrid_kernels_mut()
            .gdn_chunkwise_nax_kernels
            .as_mut()
        {
            nax.set_enabled(self.enable_chunkwise_nax);
        }
        self.decoder_state = Some(model.new_empty_decoder_state(256)?);
        Ok(())
    }

    fn run(&mut self) -> Result<(), String> {
        let model = self.model.borrow();
        let decoder_state = self.decoder_state.as_mut().expect("decoder state prepared");
        let mut hidden = text_generation::layers::hybrid_model::embed_hybrid_tokens(
            &*model,
            &self.prompt_tokens_2048,
        )
        .map_err(|err| err.to_string())?;
        let mut attribution = PerformanceAttribution::disabled();
        for layer_index in 0..self.rotating_layer_count {
            let layer_state = decoder_state
                .layer_mut(layer_index)
                .ok_or("missing decoder layer state")?;
            hidden = model
                .forward_hybrid_layer(
                    &hidden,
                    2_048,
                    0,
                    layer_index,
                    layer_state,
                    None,
                    &mut attribution,
                )
                .map_err(|err| err.to_string())?;
            HybridLayerForwardModel::runtime(&*model)
                .evaluate_arrays(&[&hidden])
                .map_err(|err| err.to_string())?;
        }
        Ok(())
    }
}

/// Races sequential Gated DeltaNet against chunkwise NAX across
/// `rotating_layer_count` layers at `T = 2,048` tokens.
pub fn run_generic_gdn_chunkwise_race<M: ProfilableHybridModel + 'static>(
    audit_tag: &str,
    model: &Rc<RefCell<M>>,
    prompt_tokens_2048: &Rc<Vec<u32>>,
    rotating_layer_count: usize,
    report_directory: &Path,
) {
    let mut sequential = GenericGdnSliceProcedure {
        model: Rc::clone(model),
        prompt_tokens_2048: Rc::clone(prompt_tokens_2048),
        rotating_layer_count,
        enable_chunkwise_nax: false,
        decoder_state: None,
    };
    let mut chunkwise_nax = GenericGdnSliceProcedure {
        model: Rc::clone(model),
        prompt_tokens_2048: Rc::clone(prompt_tokens_2048),
        rotating_layer_count,
        enable_chunkwise_nax: true,
        decoder_state: None,
    };
    warmup_and_compare_procedures(
        audit_tag,
        "gdn_sequential_vs_chunkwise_nax",
        "GDN sequential vs NAX chunkwise",
        report_directory,
        "gdn_nax",
        &mut sequential,
        &mut chunkwise_nax,
    );
    if let Some(nax) = model
        .borrow_mut()
        .hybrid_kernels_mut()
        .gdn_chunkwise_nax_kernels
        .as_mut()
    {
        nax.set_enabled(true);
    }
}

struct GenericPrefillCadenceProcedure<M: ProfilableHybridModel> {
    model: Rc<RefCell<M>>,
    prompt_chunk: Rc<Vec<u32>>,
    procedure_label: &'static str,
    submission_interval: usize,
    decoder_state: Option<RequestDecoderStateStack>,
}

impl<M: ProfilableHybridModel> MeasuredProcedure for GenericPrefillCadenceProcedure<M> {
    fn name(&self) -> &str {
        self.procedure_label
    }

    fn prepare(&mut self) -> Result<(), String> {
        let mut model = self.model.borrow_mut();
        model.hybrid_kernels_mut().prefill_layer_submission_interval = self.submission_interval;
        self.decoder_state = Some(model.new_empty_decoder_state(256)?);
        Ok(())
    }

    fn run(&mut self) -> Result<(), String> {
        let model = self.model.borrow();
        let decoder_state = self.decoder_state.as_mut().expect("decoder state prepared");
        let mut attribution = PerformanceAttribution::disabled();
        let _ = prefill_hybrid_chunk_state_only(
            &*model,
            &self.prompt_chunk,
            0,
            decoder_state,
            None,
            None,
            &mut attribution,
        )
        .map_err(|err| err.to_string())?;
        Ok(())
    }
}

/// Races prefill layer submission intervals (`cadence_pairs`) on `prompt_chunk`
/// and restores the model's original `prefill_layer_submission_interval`.
pub fn run_generic_prefill_cadence_races<M: ProfilableHybridModel + 'static>(
    audit_tag: &str,
    model: &Rc<RefCell<M>>,
    prompt_chunk: &Rc<Vec<u32>>,
    cadence_pairs: &[(&'static str, usize, &'static str, usize)],
    report_directory: &Path,
) {
    let saved_interval = model
        .borrow()
        .hybrid_kernels()
        .prefill_layer_submission_interval;
    for &(base_label, base_interval, cand_label, cand_interval) in cadence_pairs {
        let mut baseline = GenericPrefillCadenceProcedure {
            model: Rc::clone(model),
            prompt_chunk: Rc::clone(prompt_chunk),
            procedure_label: base_label,
            submission_interval: base_interval,
            decoder_state: None,
        };
        let mut candidate = GenericPrefillCadenceProcedure {
            model: Rc::clone(model),
            prompt_chunk: Rc::clone(prompt_chunk),
            procedure_label: cand_label,
            submission_interval: cand_interval,
            decoder_state: None,
        };
        warmup_and_compare_procedures(
            audit_tag,
            &format!("prefill_{base_label}_vs_{cand_label}"),
            "Prefill submission cadence",
            report_directory,
            cand_label,
            &mut baseline,
            &mut candidate,
        );
    }
    model
        .borrow_mut()
        .hybrid_kernels_mut()
        .prefill_layer_submission_interval = saved_interval;
}

struct GenericDFlashRoundProcedure<M: ProfilableHybridModel> {
    model: Rc<RefCell<M>>,
    draft_runtime: Rc<SpeculativeDraftRuntime>,
    seed_tokens: Vec<u32>,
    procedure_label: &'static str,
    enable_gpu_picked: bool,
    decode_interval: usize,
    temperature_thousandths: u16,
    stored_state: Rc<StoredPromptState>,
    seed_taps: Vec<mlx_bridge::MlxArray>,
    draft_session: Option<DraftSession>,
    bonus_token_id: u32,
}

impl<M: ProfilableHybridModel> MeasuredProcedure for GenericDFlashRoundProcedure<M> {
    fn name(&self) -> &str {
        self.procedure_label
    }

    fn prepare(&mut self) -> Result<(), String> {
        self.stored_state.restore()?;
        let mut model = self.model.borrow_mut();
        model
            .hybrid_kernels_mut()
            .use_gpu_keyed_draft_verification_sampling = self.enable_gpu_picked;
        model.hybrid_kernels_mut().decode_layer_submission_interval = self.decode_interval;
        let mut session = DraftSession::new(42);
        if self.enable_gpu_picked
            && let Some(lookup) = model.optional_static_shortlist_lookup()
        {
            session.configure_dynamic_shortlist(lookup, &self.seed_tokens);
        }
        let runtime = HybridLayerForwardModel::runtime(&*model);
        session
            .append_tap_rows(runtime, Some(4_096), &self.seed_taps, 0)
            .and_then(|()| session.evaluate_pending_tap_rows(runtime))
            .map_err(|err| err.to_string())?;
        self.draft_session = Some(session);
        Ok(())
    }

    fn run(&mut self) -> Result<(), String> {
        let model = self.model.borrow();
        let mut decoder_state = self.stored_state.decoder_state.borrow_mut();
        let session = self.draft_session.as_mut().expect("draft session prepared");
        let request = DraftTreeRoundRequest {
            bonus_token_id: self.bonus_token_id,
            context_length_tokens: self.seed_tokens.len() as u32,
            target_token_choice: VerificationTokenChoice::TopKTopP {
                temperature_thousandths: self.temperature_thousandths,
                top_k: 20,
                top_p_thousandths: 950,
            },
            renewal_reward_cost_model: None,
            policy_input: None,
            logit_constraints: None,
            copied_chain: None,
        };
        let _ = run_draft_tree_round(
            &*model,
            &mut decoder_state,
            &self.draft_runtime,
            session,
            &request,
        )
        .map_err(|err| err.to_string())?;
        Ok(())
    }
}

/// Races legacy raw-logit single-graph `DFlash2` verification against GPU-picked
/// keyed sampling + two-tier shortlist + `configured_decode_interval`.
pub fn run_generic_dflash2_round_race<M: ProfilableHybridModel + 'static>(
    audit_tag: &str,
    model: &Rc<RefCell<M>>,
    draft_runtime: &Rc<SpeculativeDraftRuntime>,
    seed_tokens: &[u32],
    configured_decode_interval: usize,
    temperature_thousandths: u16,
    report_directory: &Path,
) {
    let (stored_state, seed_taps, bonus_token_id) =
        capture_generic_dflash2_seed(model, draft_runtime, seed_tokens);
    let legacy_taps = seed_taps
        .iter()
        .map(|tap| tap.retain().expect("tap retains"))
        .collect();
    let mut legacy = GenericDFlashRoundProcedure {
        model: Rc::clone(model),
        draft_runtime: Rc::clone(draft_runtime),
        seed_tokens: seed_tokens.to_vec(),
        procedure_label: "legacy_raw_logits_c0",
        enable_gpu_picked: false,
        decode_interval: 0,
        temperature_thousandths,
        stored_state: Rc::clone(&stored_state),
        seed_taps: legacy_taps,
        draft_session: None,
        bonus_token_id,
    };
    let mut optimized = GenericDFlashRoundProcedure {
        model: Rc::clone(model),
        draft_runtime: Rc::clone(draft_runtime),
        seed_tokens: seed_tokens.to_vec(),
        procedure_label: "opt_gpu_picked_shortlist",
        enable_gpu_picked: true,
        decode_interval: configured_decode_interval,
        temperature_thousandths,
        stored_state,
        seed_taps,
        draft_session: None,
        bonus_token_id,
    };
    warmup_and_compare_procedures(
        audit_tag,
        "dflash2_legacy_vs_gpu_picked_shortlist",
        "DFlash2 legacy vs GPU picked+shortlist",
        report_directory,
        "dflash2_round",
        &mut legacy,
        &mut optimized,
    );
    let mut m = model.borrow_mut();
    m.hybrid_kernels_mut()
        .use_gpu_keyed_draft_verification_sampling = true;
    m.hybrid_kernels_mut().decode_layer_submission_interval = configured_decode_interval;
}

fn capture_generic_dflash2_seed<M: ProfilableHybridModel>(
    model: &Rc<RefCell<M>>,
    draft_runtime: &SpeculativeDraftRuntime,
    seed_tokens: &[u32],
) -> (Rc<StoredPromptState>, Vec<mlx_bridge::MlxArray>, u32) {
    let borrowed = model.borrow();
    let tap_ids = resolve_capture_tap_layer_ids(false, &draft_runtime.drafter_configuration);
    let mut seed_state = borrowed
        .new_empty_decoder_state(256)
        .expect("seed decoder state");
    let embedded =
        text_generation::layers::hybrid_model::embed_hybrid_tokens(&*borrowed, seed_tokens)
            .expect("seed tokens embed");
    let outcome = forward_hybrid_serving_stretch(
        &*borrowed,
        embedded,
        seed_tokens.len(),
        0,
        &mut seed_state,
        None,
        Some(HybridTapCaptureSpec {
            tap_layer_ids: &tap_ids,
            keep_from_token_offset: 0,
        }),
        true,
        &mut PerformanceAttribution::disabled(),
    )
    .expect("seed prefill succeeds");
    let logits = outcome.final_logits.expect("seed logits present");
    let bonus = HybridLayerForwardModel::runtime(&*borrowed)
        .argmax_axis(&logits, -1)
        .and_then(|arr| arr.to_vec_u32())
        .expect("seed argmax")[0];
    (
        Rc::new(StoredPromptState::after_the_prompt(seed_state)),
        outcome.captured_layer_taps,
        bonus,
    )
}
