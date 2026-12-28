//! Same-sitting real-model A–B–A (`Baseline -> Optimized -> Baseline`) benchmark
//! for Qwen 4 (`Qwen4-35B-A3B`) + `DFlash2` speculative decoding at native
//! `temperature = 1.0` (`#3573, #3574, #3575, #3576`).
//!
//! 1. Everyday coding speculative generation (`2,100`-token coding prompt from
//!    `synthetic_coding_fixture.txt`, filling the `2,047`-token `DFlash2` ring
//!    and passing Qwen 4's `2,048`-token QSA budget) over `40` rounds per leg at
//!    `temperature = 1.0, top_k = 20, top_p = 0.95` in `A1 -> B -> A2` order,
//!    reporting `ms/verify-round` (`draft_ms`, `verify_ms`, `keep_ms`),
//!    `emitted_tokens/round`, and `tok/s`.
//! 2. Long-context (`131,072` tokens = `32,768` blocks, `128K` codebase context
//!    built from real prefilled `Qwen4-35B-A3B` `synthetic_coding_fixture.txt`
//!    states) steady-state 8-row `DFlash2` draft + target verify + commit round
//!    via 12-round `mlx-performance-profiler` `compare_procedures`.
//!
//! Run via:
//! `cargo measure qwen4-zero-weight-dflash2-aba --configuration PATH`

use std::time::Instant;

use mlx_bridge::{MlxArray, MlxDtype};
use mlx_performance_profiler::{MeasuredProcedure, ReportLocation, compare_procedures};
use model_primitives::drafter_ring_gqa::DrafterRingGqaKernels;
use model_serving::DraftTreeTarget as _;
use model_serving::qwen3_5_core::draft_tree_decode::draft_round_target::{
    DraftRoundTarget as _, RoundTree,
};
use model_serving::qwen3_5_core::draft_tree_decode::draft_tree_round::{
    DraftSession, DraftTreeRoundRequest, capture_tap_layer_ids, run_draft_tree_round,
};
use model_serving::qwen3_5_core::draft_tree_decode::engine_draft_runtime::Qwen3_5SpeculativeDraftRuntime;
use model_serving::qwen3_5_core::draft_tree_decode::speculation_session_admission::VerificationTokenChoice;
use model_serving::qwen4_exp::accelerators::FlashNextModelAcceleratorsExt as _;
use model_serving::qwen4_exp::growing_sequence::GrowingSequence;
use model_serving::qwen4_exp::request_state::{IndexerLayerState, Qwen4ExpRequestState};
use model_serving::speculative_decoding::dflash_drafter::{
    DrafterContextStates, drafted_hidden_rows,
};
use model_serving::speculative_decoding::tree_rows::TreeRows;
use model_serving::{
    AstroDecoderStateCacheState, PerformanceAttribution, Qwen3_5TextModel, RequestDecoderStateStack,
};
use serial_test::serial;

use super::qwen4_dflash2_payoff::load_paired_dflash2_runtime;
use super::qwen4_profiling_context::{
    coding_fixture_token_ids, load_qwen4_profiling_model, prepare_qwen4_decoder_state,
    profiler_report_directory,
};
use super::support::pack_directory;

const CODING_PROMPT_TOKENS: usize = 2_100;
const SAMPLED_DECODE_ROUNDS: usize = 40;
const WARMUP_DECODE_ROUNDS: usize = 4;
const REAL_SEED_CHUNK_TOKENS: usize = 4_096;
const LONG_CONTEXT_CHUNK_REPEATS: i32 = 32; // 32 * 4,096 = 131,072 tokens (128K)
const QWEN4_NATIVE_SAMPLING: VerificationTokenChoice = VerificationTokenChoice::TopKTopP {
    temperature_thousandths: 1_000,
    top_k: 20,
    top_p_thousandths: 950,
};

#[derive(Default)]
struct ParkedZeroWeightKernels {
    drafter_ring_gqa: Option<DrafterRingGqaKernels>,
}

impl ParkedZeroWeightKernels {
    fn set_optimized_enabled(
        &mut self,
        model: &mut Qwen3_5TextModel,
        draft_runtime: &mut Qwen3_5SpeculativeDraftRuntime,
        enabled: bool,
    ) {
        if enabled {
            if let Some(ring_kernels) = self.drafter_ring_gqa.take() {
                draft_runtime.drafter_weights.drafter_ring_gqa_kernels = Some(ring_kernels);
            }
        } else if let Some(ring_kernels) = draft_runtime
            .drafter_weights
            .drafter_ring_gqa_kernels
            .take()
        {
            self.drafter_ring_gqa = Some(ring_kernels);
        }
        if let Some(sparse_kernels) = model
            .base
            .flash_next_accelerators_mut()
            .and_then(|acc| acc.sparse_attention_kernels.as_mut())
        {
            sparse_kernels.branch_and_bound.set_enabled(enabled);
        }
    }
}

struct SampledLegSummary {
    label: &'static str,
    round_ms: f64,
    draft_ms: f64,
    verify_ms: f64,
    keep_ms: f64,
    emitted_per_round: f64,
    tok_per_second: f64,
}

#[test]
#[ignore = "loads a real Qwen 4 model and paired DFlash2 drafter for same-sitting A-B-A at temperature=1.0"]
#[serial]
fn should_measure_same_sitting_qwen4_dflash2_aba_at_native_temperature_and_long_context() {
    let mut loaded = load_qwen4_profiling_model();
    if loaded.model.config.qwen4_exp_architecture().is_none() {
        println!("[qwen4-aba] skipping non-Qwen4 pack");
        return;
    }
    let model_directory = pack_directory();
    let mut draft_runtime = load_paired_dflash2_runtime(
        &mut loaded.model,
        loaded.active_memory_limit_bytes as usize,
        &model_directory,
    );
    let prompt_tokens = coding_fixture_token_ids(CODING_PROMPT_TOKENS);
    let mut parked = ParkedZeroWeightKernels::default();

    let _ = run_sampled_dflash2_leg(
        "warmup",
        &loaded.model,
        &draft_runtime,
        &prompt_tokens,
        WARMUP_DECODE_ROUNDS,
    );

    parked.set_optimized_enabled(&mut loaded.model, &mut draft_runtime, false);
    let leg_a1 = run_sampled_dflash2_leg(
        "A1_baseline",
        &loaded.model,
        &draft_runtime,
        &prompt_tokens,
        SAMPLED_DECODE_ROUNDS,
    );
    parked.set_optimized_enabled(&mut loaded.model, &mut draft_runtime, true);
    let leg_b = run_sampled_dflash2_leg(
        "B_optimized",
        &loaded.model,
        &draft_runtime,
        &prompt_tokens,
        SAMPLED_DECODE_ROUNDS,
    );
    parked.set_optimized_enabled(&mut loaded.model, &mut draft_runtime, false);
    let leg_a2 = run_sampled_dflash2_leg(
        "A2_baseline",
        &loaded.model,
        &draft_runtime,
        &prompt_tokens,
        SAMPLED_DECODE_ROUNDS,
    );
    parked.set_optimized_enabled(&mut loaded.model, &mut draft_runtime, true);
    print_sampled_aba_summary(&leg_a1, &leg_b, &leg_a2);

    run_long_context_128k_verify_round_profiler(&mut loaded.model, &mut draft_runtime, &mut parked);
}

fn print_sampled_aba_summary(
    leg_a1: &SampledLegSummary,
    leg_b: &SampledLegSummary,
    leg_a2: &SampledLegSummary,
) {
    for leg in [leg_a1, leg_b, leg_a2] {
        println!(
            "[qwen4-dflash2-aba] leg={} temp=1.0 round_ms={:.2} (draft={:.2} verify={:.2} keep={:.2}) emitted_per_round={:.2} tok_s={:.2}",
            leg.label,
            leg.round_ms,
            leg.draft_ms,
            leg.verify_ms,
            leg.keep_ms,
            leg.emitted_per_round,
            leg.tok_per_second,
        );
    }
    let baseline_mean_round_ms = 0.5 * (leg_a1.round_ms + leg_a2.round_ms);
    let baseline_mean_draft_ms = 0.5 * (leg_a1.draft_ms + leg_a2.draft_ms);
    let baseline_mean_tps = 0.5 * (leg_a1.tok_per_second + leg_a2.tok_per_second);
    println!(
        "[qwen4-dflash2-aba] summary_temp1.0 draft_ms: {:.2} -> {:.2} ({:+.1}%) | round_ms: {:.2} -> {:.2} ({:+.1}%) | tok/s: {:.2} -> {:.2} ({:+.1}%)",
        baseline_mean_draft_ms,
        leg_b.draft_ms,
        100.0 * (leg_b.draft_ms - baseline_mean_draft_ms) / baseline_mean_draft_ms,
        baseline_mean_round_ms,
        leg_b.round_ms,
        100.0 * (leg_b.round_ms - baseline_mean_round_ms) / baseline_mean_round_ms,
        baseline_mean_tps,
        leg_b.tok_per_second,
        100.0 * (leg_b.tok_per_second - baseline_mean_tps) / baseline_mean_tps,
    );
}

fn run_sampled_dflash2_leg(
    label: &'static str,
    model: &Qwen3_5TextModel,
    draft_runtime: &Qwen3_5SpeculativeDraftRuntime,
    prompt_tokens: &[u32],
    round_count: usize,
) -> SampledLegSummary {
    let mut decoder_state =
        prepare_qwen4_decoder_state(model, None, None).expect("decoder state prepares");
    let capture_ids = capture_tap_layer_ids(&model.config, &draft_runtime.drafter_configuration);
    let context_limit = draft_runtime.drafter_configuration.sliding_window;
    model.begin_draft_tap_capture(&capture_ids, prompt_tokens.len());
    let prefill_logits = model
        .forward_chunk_with_performance_attribution(
            prompt_tokens,
            0,
            &mut decoder_state,
            &mut PerformanceAttribution::disabled(),
        )
        .expect("prefill runs");
    let (_, prompt_taps) = model
        .take_draft_taps()
        .expect("take taps")
        .expect("taps captured");
    model
        .runtime()
        .evaluate_arrays(&[&prefill_logits])
        .expect("eval prefill");
    let bonus_token_id = greedy_top1(model, &prefill_logits);

    let mut session = DraftSession::new(1234);
    session
        .append_tap_rows(model, context_limit, &prompt_taps, 0)
        .expect("append prompt taps");
    session.evaluate_pending_tap_rows(model).expect("eval taps");

    let mut current_bonus = bonus_token_id;
    let mut context_len = prompt_tokens.len() as u32;
    let mut total_emitted = 0_usize;
    let mut draft_sec = 0.0_f64;
    let mut verify_sec = 0.0_f64;
    let mut keep_sec = 0.0_f64;
    let wall_start = Instant::now();
    for _ in 0..round_count {
        let outcome = run_draft_tree_round(
            model,
            &mut decoder_state,
            draft_runtime,
            &mut session,
            &DraftTreeRoundRequest {
                bonus_token_id: current_bonus,
                context_length_tokens: context_len,
                target_token_choice: QWEN4_NATIVE_SAMPLING,
                renewal_reward_cost_model: None,
                policy_input: None,
                logit_constraints: None,
                copied_chain: None,
            },
        )
        .expect("draft-tree round succeeds");
        let newly_generated = outcome.emitted_token_ids.len().saturating_sub(1);
        total_emitted += newly_generated;
        current_bonus = *outcome
            .emitted_token_ids
            .last()
            .expect("round emits new bonus");
        context_len = outcome.context_length_after_round;
        draft_sec += outcome.stages.draft.elapsed.as_secs_f64();
        verify_sec += outcome.stages.verify.elapsed.as_secs_f64();
        keep_sec += outcome.stages.keep.elapsed.as_secs_f64();
    }
    let elapsed_sec = wall_start.elapsed().as_secs_f64();
    let rounds_f = round_count as f64;
    SampledLegSummary {
        label,
        round_ms: (elapsed_sec * 1_000.0) / rounds_f,
        draft_ms: (draft_sec * 1_000.0) / rounds_f,
        verify_ms: (verify_sec * 1_000.0) / rounds_f,
        keep_ms: (keep_sec * 1_000.0) / rounds_f,
        emitted_per_round: total_emitted as f64 / rounds_f,
        tok_per_second: total_emitted as f64 / elapsed_sec,
    }
}

fn greedy_top1(model: &Qwen3_5TextModel, logits: &MlxArray) -> u32 {
    let f32_logits = model
        .runtime()
        .astype(logits, MlxDtype::Float32)
        .expect("f32");
    model
        .runtime()
        .evaluate_arrays(&[&f32_logits])
        .expect("eval");
    let values = f32_logits.to_vec_f32().expect("vec");
    let vocab = model.config.vocabulary_size() as usize;
    let last_row = &values[values.len() - vocab..];
    last_row
        .iter()
        .enumerate()
        .max_by(|lhs, rhs| lhs.1.total_cmp(rhs.1))
        .map(|(token_index, _)| token_index as u32)
        .expect("vocab non-empty")
}

/// Prefills `4,096` real coding-fixture tokens through `Qwen4-35B-A3B` so all
/// 30 GDN layers + PLE n-gram layer hold real states, then expands each of the
/// 10 full-attention layers to `131,072` tokens (`32,768` blocks: `31` damped
/// real-code distractor files + `1` full-strength active tail file).
fn build_real_128k_template_state(model: &Qwen3_5TextModel) -> RequestDecoderStateStack {
    let runtime = model.runtime();
    let seed_tokens = coding_fixture_token_ids(REAL_SEED_CHUNK_TOKENS);
    let mut state = prepare_qwen4_decoder_state(model, None, None).expect("empty state");
    let logits = model
        .forward_chunk_with_performance_attribution(
            &seed_tokens,
            0,
            &mut state,
            &mut PerformanceAttribution::disabled(),
        )
        .expect("4096 real prefill");
    runtime
        .evaluate_arrays(&[&logits])
        .expect("eval seed prefill");

    let total_tokens = (REAL_SEED_CHUNK_TOKENS as i32) * LONG_CONTEXT_CHUNK_REPEATS;
    for layer_index in model.config.full_attention_decoder_layer_indexes() {
        expand_layer_kv_to_128k(runtime, &mut state, layer_index);
        expand_layer_indexer_to_128k(runtime, &mut state, layer_index, total_tokens);
    }
    let mut eval_list = Vec::new();
    for layer in state.layers() {
        if let AstroDecoderStateCacheState::AppendOnlyAttention { attention } = layer {
            eval_list.extend(attention.keys_state());
            eval_list.extend(attention.values_state());
        }
    }
    state.append_family_state_evaluation_arrays(&mut eval_list);
    runtime
        .evaluate_arrays(&eval_list)
        .expect("eval 128k state");
    state
}

fn expand_layer_kv_to_128k(
    runtime: &runtime_integration::MlxRuntime,
    state: &mut RequestDecoderStateStack,
    layer_index: usize,
) {
    let Some(AstroDecoderStateCacheState::AppendOnlyAttention { attention }) =
        state.layer_mut(layer_index)
    else {
        return;
    };
    let used_tokens = REAL_SEED_CHUNK_TOKENS as i32;
    let total_tokens = used_tokens * LONG_CONTEXT_CHUNK_REPEATS;
    let k_src = attention.keys_state().expect("k slab");
    let v_src = attention.values_state().expect("v slab");
    let shape = k_src.shape();
    let k_chunk = runtime
        .slice(
            k_src,
            &[0, 0, 0, 0],
            &[1, shape[1], used_tokens, shape[3]],
            &[1, 1, 1, 1],
        )
        .expect("slice k");
    let v_chunk = runtime
        .slice(
            v_src,
            &[0, 0, 0, 0],
            &[1, shape[1], used_tokens, shape[3]],
            &[1, 1, 1, 1],
        )
        .expect("slice v");
    // Over-allocate 16 headroom tokens and truncate back to `131,072` so
    // `verify_round_tree` writes 8 tree rows in-place without triggering a
    // 2.68 GiB KV-slab reallocation inside the timed `run()` pass.
    let k_headroom = runtime
        .slice(
            k_src,
            &[0, 0, 0, 0],
            &[1, shape[1], 16, shape[3]],
            &[1, 1, 1, 1],
        )
        .expect("slice k headroom");
    let v_headroom = runtime
        .slice(
            v_src,
            &[0, 0, 0, 0],
            &[1, shape[1], 16, shape[3]],
            &[1, 1, 1, 1],
        )
        .expect("slice v headroom");
    let mut k_refs: Vec<&MlxArray> = vec![&k_chunk; LONG_CONTEXT_CHUNK_REPEATS as usize];
    let mut v_refs: Vec<&MlxArray> = vec![&v_chunk; LONG_CONTEXT_CHUNK_REPEATS as usize];
    k_refs.push(&k_headroom);
    v_refs.push(&v_headroom);
    let k_128k = runtime.concatenate_axis(&k_refs, 2).expect("cat k");
    let v_128k = runtime.concatenate_axis(&v_refs, 2).expect("cat v");
    attention.truncate_to_offset(0).expect("reset kv");
    attention
        .update_and_fetch(runtime, &k_128k, &v_128k, 0)
        .expect("install 128k kv");
    attention
        .truncate_to_offset(total_tokens)
        .expect("truncate to 128k logical offset");
}

fn rewind_kv_layers_to_128k(state: &mut RequestDecoderStateStack) -> Result<(), String> {
    let total_tokens = (REAL_SEED_CHUNK_TOKENS as i32) * LONG_CONTEXT_CHUNK_REPEATS;
    for layer_index in 0..state.layers().len() {
        if let Some(AstroDecoderStateCacheState::AppendOnlyAttention { attention }) =
            state.layer_mut(layer_index)
        {
            attention
                .truncate_to_offset(total_tokens)
                .map_err(|err| err.to_string())?;
        }
    }
    Ok(())
}

fn expand_layer_indexer_to_128k(
    runtime: &runtime_integration::MlxRuntime,
    state: &mut RequestDecoderStateStack,
    layer_index: usize,
    total_tokens: i32,
) {
    let qwen4 = state
        .family_state_mut::<Qwen4ExpRequestState>()
        .expect("qwen4 state");
    let old_indexer = qwen4.indexer_by_layer[layer_index]
        .take()
        .expect("indexer present");
    let chunk_blocks = old_indexer.block_keys.used(runtime).expect("used blocks");
    let damped_blocks = runtime
        .astype(
            &runtime
                .multiply_scalar(
                    &runtime.astype(&chunk_blocks, MlxDtype::Float32).unwrap(),
                    0.55,
                )
                .unwrap(),
            chunk_blocks.dtype(),
        )
        .unwrap();
    let mut parts: Vec<&MlxArray> = vec![&damped_blocks; (LONG_CONTEXT_CHUNK_REPEATS - 1) as usize];
    parts.push(&chunk_blocks);
    let blocks_128k = runtime.concatenate_axis(&parts, 2).expect("cat blocks");
    let seq = GrowingSequence::starting_with(runtime, &blocks_128k, 2).expect("seq");
    let synced = IndexerLayerState::with_synced_superblocks(
        runtime,
        seq,
        old_indexer.tail_keys,
        0,
        total_tokens,
    )
    .expect("sync 128k pyramid");
    qwen4.indexer_by_layer[layer_index] = Some(synced);
}

struct LongContext128kRoundProcedure {
    name: &'static str,
    optimized: bool,
    model: *mut Qwen3_5TextModel,
    draft_runtime: *mut Qwen3_5SpeculativeDraftRuntime,
    parked: *mut ParkedZeroWeightKernels,
    shared_state: *mut RequestDecoderStateStack,
    chain_tree: TreeRows,
    tap_layer_ids: Vec<i32>,
    block_ids: MlxArray,
    tap_rows: MlxArray,
    prepared_drafter_ctx: Option<DrafterContextStates>,
}

impl MeasuredProcedure for LongContext128kRoundProcedure {
    fn name(&self) -> &str {
        self.name
    }

    fn prepare(&mut self) -> Result<(), String> {
        let (model, draft_runtime, parked, shared_state) = unsafe {
            (
                &mut *self.model,
                &mut *self.draft_runtime,
                &mut *self.parked,
                &mut *self.shared_state,
            )
        };
        parked.set_optimized_enabled(model, draft_runtime, self.optimized);
        rewind_kv_layers_to_128k(shared_state)?;
        let mut drafter_ctx = DrafterContextStates::new(&draft_runtime.drafter_configuration, 0);
        let warmup_taps = model
            .runtime()
            .zeros(
                &[1, 2_050, draft_runtime.drafter_configuration.tap_width()],
                MlxDtype::BFloat16,
            )
            .map_err(|err| err.to_string())?;
        let _ = drafted_hidden_rows(
            model.runtime(),
            &draft_runtime.drafter_weights,
            &draft_runtime.drafter_configuration,
            model.draft_tree_model_base(),
            &mut drafter_ctx,
            &self.block_ids,
            &warmup_taps,
        )
        .map_err(|err| err.to_string())?;
        model
            .runtime()
            .synchronize_gpu_stream()
            .map_err(|err| err.to_string())?;
        self.prepared_drafter_ctx = Some(drafter_ctx);
        Ok(())
    }

    fn run(&mut self) -> Result<(), String> {
        let (model, draft_runtime, shared_state) =
            unsafe { (&*self.model, &*self.draft_runtime, &mut *self.shared_state) };
        let mut drafter_ctx = self
            .prepared_drafter_ctx
            .take()
            .ok_or("missing drafter_ctx")?;
        let drafted = drafted_hidden_rows(
            model.runtime(),
            &draft_runtime.drafter_weights,
            &draft_runtime.drafter_configuration,
            model.draft_tree_model_base(),
            &mut drafter_ctx,
            &self.block_ids,
            &self.tap_rows,
        )
        .map_err(|err| err.to_string())?;
        model
            .runtime()
            .evaluate_arrays(&[&drafted])
            .map_err(|err| err.to_string())?;
        let total_tokens = (REAL_SEED_CHUNK_TOKENS as u32) * (LONG_CONTEXT_CHUNK_REPEATS as u32);
        let verified = model
            .verify_round_tree(
                RoundTree {
                    tree_rows: &self.chain_tree,
                    anchor_position: total_tokens,
                    tap_layer_ids: &self.tap_layer_ids,
                    target_token_choice: VerificationTokenChoice::HighestLogit,
                    retain_raw_logits_for_constraints: false,
                },
                shared_state,
            )
            .map_err(|err| err.to_string())?;
        let _ = verified.hidden_state_taps;
        Ok(())
    }
}

fn run_long_context_128k_verify_round_profiler(
    model: &mut Qwen3_5TextModel,
    draft_runtime: &mut Qwen3_5SpeculativeDraftRuntime,
    parked: &mut ParkedZeroWeightKernels,
) {
    let mut template_state = build_real_128k_template_state(model);
    let report_dir = profiler_report_directory("qwen4-zero-weight-dflash2-aba");
    std::fs::create_dir_all(&report_dir).expect("report dir creates");
    let tokens = coding_fixture_token_ids(REAL_SEED_CHUNK_TOKENS + 16);
    let tail_tokens = &tokens[REAL_SEED_CHUNK_TOKENS..REAL_SEED_CHUNK_TOKENS + 8];
    let chain_tree = TreeRows::from_linear_chain(tail_tokens[0], &tail_tokens[1..]);
    let tap_layer_ids = draft_runtime
        .drafter_configuration
        .target_tap_layer_ids
        .clone();
    let cfg = &draft_runtime.drafter_configuration;
    let mut block_token_ids = vec![cfg.mask_token_id; cfg.block_size as usize];
    block_token_ids[0] = tail_tokens[0];
    let block_ids = model
        .runtime()
        .array_from_u32(&block_token_ids, &[1, cfg.block_size])
        .expect("block ids");
    let tap_rows = model
        .runtime()
        .zeros(&[1, 5, cfg.tap_width()], MlxDtype::BFloat16)
        .expect("taps");
    model
        .runtime()
        .evaluate_arrays(&[&block_ids, &tap_rows])
        .expect("eval inputs");

    let shared_state: *mut RequestDecoderStateStack = &mut template_state;
    let mut baseline = LongContext128kRoundProcedure {
        name: "baseline_128k_dflash2_round",
        optimized: false,
        model,
        draft_runtime,
        parked,
        shared_state,
        chain_tree: chain_tree.clone(),
        tap_layer_ids: tap_layer_ids.clone(),
        block_ids: block_ids.retain().expect("retain"),
        tap_rows: tap_rows.retain().expect("retain"),
        prepared_drafter_ctx: None,
    };
    let mut candidate = LongContext128kRoundProcedure {
        name: "optimized_128k_dflash2_round",
        optimized: true,
        model,
        draft_runtime,
        parked,
        shared_state,
        chain_tree,
        tap_layer_ids,
        block_ids,
        tap_rows,
        prepared_drafter_ctx: None,
    };
    let comparison = compare_procedures(
        &mut baseline,
        &mut candidate,
        ReportLocation {
            title: "qwen4-128k-dflash2-round",
            directory: &report_dir,
            file_base: "qwen4-128k-dflash2-round",
        },
    )
    .expect("128K DFlash2 round comparison succeeds");
    parked.set_optimized_enabled(model, draft_runtime, true);
    let base_ms = comparison.duration.baseline_median_microseconds / 1_000.0;
    let cand_ms = comparison.duration.candidate_median_microseconds / 1_000.0;
    let base_gpu_ms = comparison.gpu_busy.baseline_median_microseconds / 1_000.0;
    let cand_gpu_ms = comparison.gpu_busy.candidate_median_microseconds / 1_000.0;
    println!(
        "[qwen4-dflash2-aba] long_ctx_128k_round wall_ms: {:.2} -> {:.2} ({:+.1}%) | gpu_busy_ms: {:.2} -> {:.2} ({:+.1}%) | launches: {} -> {}",
        base_ms,
        cand_ms,
        100.0 * (cand_ms - base_ms) / base_ms,
        base_gpu_ms,
        cand_gpu_ms,
        100.0 * (cand_gpu_ms - base_gpu_ms) / base_gpu_ms,
        comparison.baseline.kernel_launch_count,
        comparison.candidate.kernel_launch_count,
    );
}
