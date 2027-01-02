//! Portable Qwen4-35B-A3B checkpoint loading, coding-fixture tokenization,
//! real-checkpoint activation statistics, and weight dequantization helpers for
//! Phase 0 of Dual ANE + GPU prompt prefill (#3626).

use std::time::{Duration, Instant};

use engine_core::AstroDecoderStateCacheState;
use mlx_bridge::{MlxArray, MlxCompiledSwiGlu};
use model_primitives::PerformanceAttribution;
use qwen4_hybrid::qwen3_5_core::model_math::decoder_layer_weights::{
    Qwen3_5AffineWeights, Qwen3_5AttentionWeights, Qwen3_5DecoderFeedForwardWeights,
    Qwen3_5DecoderLayerWeights,
};
use qwen4_hybrid::qwen3_5_core::model_math::dense_projection::Qwen3_5DenseProjection;
use qwen4_hybrid::qwen3_5_text::model::feed_forward_weights::Qwen3_5MoEFeedForwardWeights;
use qwen4_hybrid::qwen4_exp::layer_weights::{FlashNextLayerWeights, flash_next_layer_weights};
use qwen4_hybrid::qwen4_exp::request_state::layer_and_qwen4_exp_state;
use qwen4_hybrid::qwen4_exp::sparse_attention::SparseAttentionIndexerForwardOptions;
use qwen4_hybrid::{
    Qwen3_5ArtifactValidator, Qwen3_5MoEPagedExecutionMode, Qwen3_5TextModel, Qwen3_5Tokenizer,
    Qwen4ExpModelBaseExt as _, RequestDecoderStateStack, TextModelChunkingConfiguration,
};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use test_harness::test_run::TestRunContext;

use super::parity_harness::read_mlx_reference_f32;
use super::qwen4_phase0_stats::{ActivationStats, stats_from_mlx};

const BYTES_PER_GIB: u64 = 1_073_741_824;
const ACTIVE_MEMORY_LIMIT_GIB: u64 = 32;
const MLX_BUFFER_CACHE_LIMIT_GIB: u64 = 2;
const MAXIMUM_OUTPUT_TOKENS: u32 = 4_096;
const KV_GROWTH_TOKENS: u32 = 512;
const GRAPH_SUBMISSION_INTERVAL: u32 = 3;
const PROGRESS_INTERVAL: Duration = Duration::from_secs(5);
const CODING_FIXTURE_TEXT: &str =
    include_str!("../../../../acceptance/tests/fixtures/synthetic_coding_fixture.txt");

/// Real activations and statistics captured for one Qwen4 decoder layer.
pub(super) struct Qwen4LayerSnapshot {
    pub(super) layer_index: usize,
    pub(super) is_full_attention: bool,
    pub(super) lanes_stats: ActivationStats,
    pub(super) attn_input_stats: ActivationStats,
    pub(super) attn_output_stats: ActivationStats,
    pub(super) ffn_input_stats: ActivationStats,
    pub(super) shared_inter_stats: ActivationStats,
    pub(super) shared_out_stats: ActivationStats,
    pub(super) attn_block_input: MlxArray,
    pub(super) ffn_block_input: MlxArray,
}

/// Complete pure-GPU capture across all 40 Qwen4 layers plus final tail logits.
pub(super) struct RealQwen4GpuCapture {
    pub(super) layer_snapshots: Vec<Qwen4LayerSnapshot>,
    pub(super) final_mixed_hidden_f32: Vec<f32>,
    pub(super) tail_logits_f32: Vec<f32>,
    pub(super) tail_token_count: usize,
    pub(super) vocab_size: usize,
}

/// Loaded real Qwen4-35B-A3B model and tokenizer resolved via test configuration.
pub(super) struct LoadedQwen4AuditModel {
    pub(super) model: Qwen3_5TextModel,
    pub(super) tokenizer: Qwen3_5Tokenizer,
}

/// Loads the real Qwen4 pack configured via `TestRunContext`, keeping dense
/// projections unfused so each projection's exact 8-bit weights can be audited.
pub(super) fn load_qwen4_audit_model() -> LoadedQwen4AuditModel {
    let model_directory = TestRunContext::current().required_model_directory();
    let active_limit_bytes = TestRunContext::current()
        .configuration
        .paging_experiment
        .maximum_mlx_memory_bytes()
        .unwrap_or(ACTIVE_MEMORY_LIMIT_GIB * BYTES_PER_GIB);
    let buffer_cache_limit_bytes =
        (MLX_BUFFER_CACHE_LIMIT_GIB * BYTES_PER_GIB).min(active_limit_bytes);
    let runtime = MlxRuntime::initialize(
        MlxMemoryLimits::new(
            active_limit_bytes as usize,
            buffer_cache_limit_bytes as usize,
        )
        .expect("valid MLX memory limits"),
    )
    .expect("initialize MLX runtime");
    let validated_artifact = Qwen3_5ArtifactValidator::new()
        .validate(&model_directory, MAXIMUM_OUTPUT_TOKENS)
        .expect("validate Qwen4 checkpoint artifact");
    let tokenizer =
        Qwen3_5Tokenizer::from_validated_artifact(&validated_artifact).expect("load tokenizer");
    let chunking =
        TextModelChunkingConfiguration::new(KV_GROWTH_TOKENS, 0, GRAPH_SUBMISSION_INTERVAL)
            .expect("valid chunking config");
    let mut attribution = PerformanceAttribution::disabled();
    let keep_weights_resident_when_possible = true;
    let mut model = Qwen3_5TextModel::load_with_performance_attribution(
        runtime,
        validated_artifact,
        &model_directory,
        keep_weights_resident_when_possible,
        chunking,
        &mut attribution,
    )
    .expect("load Qwen4 checkpoint");
    configure_qwen4_audit_residency(&mut model, active_limit_bytes);
    LoadedQwen4AuditModel { model, tokenizer }
}

fn configure_qwen4_audit_residency(model: &mut Qwen3_5TextModel, active_limit_bytes: u64) {
    let fits_whole_in_memory = model
        .expert_pager
        .as_ref()
        .and_then(|pager| pager.complete_expert_payload_byte_count().ok())
        .is_some_and(|expert_bytes| {
            expert_bytes.saturating_add(4 * BYTES_PER_GIB) <= active_limit_bytes
        });
    if !(fits_whole_in_memory
        && model
            .hold_every_layer_in_memory()
            .expect("seat resident Qwen4 layers in astro_expert_cache"))
    {
        model
            .materialize_target_weights_with(
                qwen4_hybrid::qwen3_5_core::model_math::weights::DecoderLayerResidency::BoundWeights,
            )
            .expect("materialize target weights");
        model.open_memory_governor();
        let _ = model.bound_mlx_buffer_cache_to_measured_working_buffers();
        if model.expert_pager.is_some() {
            model.set_in_graph_table_serving(true);
        }
    }
    // Keep `fuse_shared_input_projections()` off so every individual dense
    // projection (`in_proj_qkv`, `in_proj_z`, `q/k/v_proj`, `index_qk_proj`)
    // remains directly readable for exact weight extraction and auditing.
    model.base.flash_next_mut().enable_fused_lane_mixing();
    model.base.enable_fused_moe_decode();
}

/// Encodes the repository coding fixture and returns `token_count` IDs
/// (repeating the fixture deterministically when `token_count` exceeds one
/// pass of the fixture).
pub(super) fn encode_coding_fixture_tokens(
    tokenizer: &Qwen3_5Tokenizer,
    token_count: usize,
) -> Vec<u32> {
    let encoded = tokenizer
        .encode_prompt(CODING_FIXTURE_TEXT)
        .expect("encode synthetic coding fixture");
    assert!(!encoded.is_empty(), "coding fixture produced no tokens");
    encoded.into_iter().cycle().take(token_count).collect()
}

/// Initializes an empty `RequestDecoderStateStack` with Qwen4 family state and
/// recorded forward token IDs (required by the second-layer PLE N-gram module).
pub(super) fn prepare_fresh_qwen4_state(
    model: &Qwen3_5TextModel,
    token_ids: &[u32],
) -> RequestDecoderStateStack {
    let mut decoder_state =
        RequestDecoderStateStack::empty_from_astro_decoder_state_cache_layout_with_full_attention_kv_state_growth_tokens(
            model.astro_decoder_state_cache_layout(),
            KV_GROWTH_TOKENS as i32,
        )
        .expect("allocate decoder state");
    model
        .flash_next()
        .record_qwen4_exp_forward_tokens(&mut decoder_state, token_ids.to_vec())
        .expect("record Qwen4 forward token IDs");
    decoder_state
}

/// Embeds `token_ids` into Qwen4's initial multi-lane residual tensor `[1, T, 4*H]`.
pub(super) fn embed_initial_lanes(model: &Qwen3_5TextModel, token_ids: &[u32]) -> MlxArray {
    let signed_ids: Vec<i32> = token_ids
        .iter()
        .map(|id| i32::try_from(*id).expect("token id fits i32"))
        .collect();
    let token_indices = model
        .runtime()
        .array_from_i32(&signed_ids, &[1, signed_ids.len() as i32])
        .expect("upload token IDs");
    let embeddings = model
        .context_free_token_meanings(&token_indices)
        .expect("embed tokens");
    let lanes = model
        .flash_next()
        .decoder_layer_input(embeddings)
        .expect("widen embeddings into Qwen4 residual lanes");
    model
        .runtime()
        .evaluate_arrays(&[&lanes])
        .expect("evaluate initial lanes");
    lanes
}

/// Computes exact GPU Shared Expert intermediate (`SiLU(gate) * up`) and gated
/// output (`sigmoid(gate_logit) * down(inter)`).
pub(super) fn gpu_shared_expert_breakdown(
    model: &Qwen3_5TextModel,
    compiled_swiglu: &MlxCompiledSwiGlu,
    ffn_block_input: &MlxArray,
    moe_weights: &Qwen3_5MoEFeedForwardWeights,
) -> (MlxArray, MlxArray) {
    let runtime = model.runtime();
    let gate_proj = model
        .bound_linear(ffn_block_input, &moe_weights.shared_expert_gate_projection)
        .expect("shared gate proj");
    let up_proj = model
        .bound_linear(ffn_block_input, &moe_weights.shared_expert_up_projection)
        .expect("shared up proj");
    let intermediate = runtime
        .apply_compiled_swiglu(compiled_swiglu, &gate_proj, &up_proj)
        .expect("shared swiglu");
    let down_proj = model
        .bound_linear(&intermediate, &moe_weights.shared_expert_down_projection)
        .expect("shared down proj");
    let gate_logits = model
        .bound_linear(
            ffn_block_input,
            &moe_weights.shared_expert_output_gate_projection,
        )
        .expect("shared output gate proj");
    let gate_scale = runtime.sigmoid(&gate_logits).expect("shared gate sigmoid");
    let gated_output = runtime
        .multiply(&down_proj, &gate_scale)
        .expect("apply shared gate");
    (intermediate, gated_output)
}

/// Runs one Qwen4 layer's attention + hyper-connection prefix on GPU, returning
/// `(attention_block_input, attention_output, feed_forward_read)`.
pub(super) fn run_qwen4_layer_attention_prefix(
    model: &Qwen3_5TextModel,
    lanes: &MlxArray,
    layer_weights: &Qwen3_5DecoderLayerWeights,
    flash_next: &FlashNextLayerWeights,
    decoder_state: &mut RequestDecoderStateStack,
    layer_index: usize,
    token_count: i32,
) -> (
    MlxArray,
    MlxArray,
    qwen4_hybrid::qwen4_exp::hyper_connection::LaneRead,
) {
    let architecture = model
        .config
        .qwen4_exp_architecture()
        .expect("Qwen4 architecture config");
    let (layer_state, qwen4_exp_state) =
        layer_and_qwen4_exp_state(decoder_state, layer_index).expect("layer state");
    let qwen4_state = qwen4_exp_state.expect("Qwen4 request state");
    let lanes_after_ngram = match &flash_next.ngram_layer {
        Some(ngram_layer) => model
            .flash_next()
            .add_ngram_contribution(lanes, ngram_layer, qwen4_state, &architecture, None)
            .expect("apply Layer-1 PLE n-gram"),
        None => lanes.retain().expect("retain lanes"),
    };
    let attention_read = model
        .flash_next()
        .read_lanes_for_block(
            &lanes_after_ngram,
            &layer_weights.input_normalization_weight,
            &flash_next.lane_connections.attention,
            &architecture,
        )
        .expect("read attention hyper-connection");
    let attention_output = dispatch_qwen4_attention_block(
        model,
        &attention_read.block_input,
        layer_weights,
        flash_next,
        layer_state,
        qwen4_state,
        &architecture,
        layer_index,
        token_count,
    );
    let attn_block_input = attention_read.block_input.retain().expect("retain attn in");
    let feed_forward_read = model
        .flash_next()
        .read_lanes_for_block_after_write_back(
            &attention_output,
            &attention_read,
            &layer_weights.post_attention_normalization_weight,
            &flash_next.lane_connections.feed_forward,
            &architecture,
        )
        .expect("read FFN hyper-connection");
    (attn_block_input, attention_output, feed_forward_read)
}

#[allow(clippy::too_many_arguments)]
fn dispatch_qwen4_attention_block(
    model: &Qwen3_5TextModel,
    block_input: &MlxArray,
    layer_weights: &Qwen3_5DecoderLayerWeights,
    flash_next: &FlashNextLayerWeights,
    layer_state: &mut AstroDecoderStateCacheState,
    qwen4_state: &mut qwen4_hybrid::qwen4_exp::request_state::Qwen4ExpRequestState,
    architecture: &qwen4_hybrid::qwen3_5_core::configuration::Qwen4ExpArchitecture,
    layer_index: usize,
    token_count: i32,
) -> MlxArray {
    let mut attribution = PerformanceAttribution::disabled();
    match (&layer_weights.attention_weights, layer_state) {
        (
            Qwen3_5AttentionWeights::Linear(linear_weights),
            AstroDecoderStateCacheState::Composite {
                convolution,
                recurrent,
            },
        ) => model
            .forward_linear_attention(
                block_input,
                token_count,
                layer_index,
                linear_weights,
                convolution,
                recurrent,
                None,
                &mut attribution,
            )
            .expect("linear attention forward"),
        (
            Qwen3_5AttentionWeights::Full(full_weights),
            AstroDecoderStateCacheState::AppendOnlyAttention { attention },
        ) => {
            let indexer = flash_next
                .sparse_attention_indexer
                .as_ref()
                .expect("sparse indexer weights");
            let indexer_state = qwen4_state
                .indexer_by_layer
                .get_mut(layer_index)
                .expect("indexer state slot");
            model
                .flash_next()
                .forward_sparse_full_attention(
                    block_input,
                    token_count,
                    0,
                    full_weights,
                    indexer,
                    attention,
                    indexer_state,
                    architecture,
                    SparseAttentionIndexerForwardOptions::plain(layer_index),
                )
                .expect("full attention forward")
        }
        _ => panic!("mismatched attention weights and state at layer {layer_index}"),
    }
}

/// Runs all 40 real Qwen4 layers on GPU, capturing activation statistics for
/// every candidate ANE slice plus exact reference hidden states and tail logits.
pub(super) fn capture_real_qwen4_gpu_reference(
    model: &Qwen3_5TextModel,
    compiled_swiglu: &MlxCompiledSwiGlu,
    token_ids: &[u32],
    tail_token_count: usize,
) -> RealQwen4GpuCapture {
    let layer_count = model.config.layer_count() as usize;
    let token_count = token_ids.len();
    let mut decoder_state = prepare_fresh_qwen4_state(model, token_ids);
    let mut lanes = embed_initial_lanes(model, token_ids);
    let mut snapshots = Vec::with_capacity(layer_count);
    let mut progress = LayerProgressTracker::start("Part A GPU capture", layer_count);

    for layer_index in 0..layer_count {
        let layer_weights_guard = model
            .forward_layer_weights(layer_index)
            .expect("load layer weights");
        let layer_weights = layer_weights_guard.decoder_layer_weights();
        let flash_next = flash_next_layer_weights(layer_weights).expect("Flash-Next layer");
        lanes = capture_one_layer_snapshot(
            model,
            compiled_swiglu,
            &lanes,
            layer_weights,
            flash_next,
            &mut decoder_state,
            layer_index,
            token_count,
            &mut snapshots,
        );
        progress.advance(layer_index + 1);
    }

    let (final_mixed_hidden_f32, tail_logits_f32, vocab_size) =
        compute_final_mixed_and_tail_logits(model, &lanes, token_count, tail_token_count);
    RealQwen4GpuCapture {
        layer_snapshots: snapshots,
        final_mixed_hidden_f32,
        tail_logits_f32,
        tail_token_count,
        vocab_size,
    }
}

#[allow(clippy::too_many_arguments)]
fn capture_one_layer_snapshot(
    model: &Qwen3_5TextModel,
    compiled_swiglu: &MlxCompiledSwiGlu,
    lanes: &MlxArray,
    layer_weights: &Qwen3_5DecoderLayerWeights,
    flash_next: &FlashNextLayerWeights,
    decoder_state: &mut RequestDecoderStateStack,
    layer_index: usize,
    token_count: usize,
    snapshots: &mut Vec<Qwen4LayerSnapshot>,
) -> MlxArray {
    let runtime = model.runtime();
    let (attn_block_input, attention_output, feed_forward_read) = run_qwen4_layer_attention_prefix(
        model,
        lanes,
        layer_weights,
        flash_next,
        decoder_state,
        layer_index,
        token_count as i32,
    );
    let Qwen3_5DecoderFeedForwardWeights::MixtureOfExperts(moe_weights) =
        &layer_weights.mlp_weights;
    let (moe_output, shared_inter, shared_out) = run_gpu_moe_with_shared_breakdown(
        model,
        compiled_swiglu,
        &feed_forward_read.block_input,
        moe_weights,
        layer_index,
    );
    let next_lanes = model
        .flash_next()
        .write_back_to_lanes(&moe_output, &feed_forward_read)
        .expect("write back FFN to lanes");
    runtime
        .evaluate_arrays(&[
            &next_lanes,
            &attn_block_input,
            &attention_output,
            &feed_forward_read.block_input,
            &shared_inter,
            &shared_out,
        ])
        .expect("evaluate captured layer tensors");
    let hidden_size = model.config.hidden_size() as usize;
    let shared_inter_width = model.config.shared_expert_intermediate_size() as usize;
    snapshots.push(Qwen4LayerSnapshot {
        layer_index,
        is_full_attention: model.config.decoder_layer_is_full_attention(layer_index),
        lanes_stats: stats_from_mlx(runtime, lanes, hidden_size * 4, token_count),
        attn_input_stats: stats_from_mlx(runtime, &attn_block_input, hidden_size, token_count),
        attn_output_stats: stats_from_mlx(runtime, &attention_output, hidden_size, token_count),
        ffn_input_stats: stats_from_mlx(
            runtime,
            &feed_forward_read.block_input,
            hidden_size,
            token_count,
        ),
        shared_inter_stats: stats_from_mlx(runtime, &shared_inter, shared_inter_width, token_count),
        shared_out_stats: stats_from_mlx(runtime, &shared_out, hidden_size, token_count),
        attn_block_input,
        ffn_block_input: feed_forward_read.block_input,
    });
    next_lanes
}

/// Computes `[1, T, H]` final mixed hidden states and `[1, tail_token_count, V]`
/// raw float32 vocabulary logits from final multi-lane residual `lanes`.
pub(super) fn compute_final_mixed_and_tail_logits(
    model: &Qwen3_5TextModel,
    lanes: &MlxArray,
    token_count: usize,
    tail_token_count: usize,
) -> (Vec<f32>, Vec<f32>, usize) {
    let runtime = model.runtime();
    let final_mixed = model
        .flash_next()
        .mix_final_lanes(lanes)
        .expect("mix final lanes");
    let lane_width = lanes.shape()[2];
    let tail_start = (token_count - tail_token_count) as i32;
    let tail_lanes = runtime
        .slice(
            lanes,
            &[0, tail_start, 0],
            &[1, token_count as i32, lane_width],
            &[1, 1, 1],
        )
        .expect("slice tail lanes");
    let tail_logits = model
        .flash_next()
        .lane_mixed_vocabulary_logits_for_every_row(&tail_lanes)
        .expect("compute tail float32 logits");
    runtime
        .evaluate_arrays(&[&final_mixed, &tail_logits])
        .expect("evaluate final mixed and logits");
    let vocab_size = *tail_logits.shape().last().expect("vocab dim") as usize;
    (
        read_mlx_reference_f32(runtime, &final_mixed),
        read_mlx_reference_f32(runtime, &tail_logits),
        vocab_size,
    )
}

/// Dequantizes a `Qwen3_5AffineWeights` matrix into row-major `[out, in]` f32.
pub(super) fn dequantize_affine_f32(
    runtime: &MlxRuntime,
    weights: &Qwen3_5AffineWeights,
) -> (Vec<f32>, usize, usize) {
    let matrix = if let Some(q) = weights.as_quantized() {
        runtime
            .dequantize_affine(q.packed_weight, q.scales, q.biases, q.group_size, q.bits)
            .expect("dequantize affine weight")
    } else if let Qwen3_5AffineWeights::Unquantized { weight } = weights {
        weight.retain().expect("retain unquantized weight")
    } else {
        panic!("unsupported codebook weight in dense Qwen4 projection");
    };
    let shape = matrix.shape();
    let values = read_mlx_reference_f32(runtime, &matrix);
    (values, shape[0] as usize, shape[1] as usize)
}

/// Dequantizes a `Qwen3_5DenseProjection` matrix into row-major `[out, in]` f32.
pub(super) fn dequantize_projection_f32(
    runtime: &MlxRuntime,
    projection: &Qwen3_5DenseProjection,
) -> (Vec<f32>, usize, usize) {
    let matrix = projection
        .dequantized(runtime)
        .expect("dense projection supports dequantization")
        .expect("dequantize dense projection");
    let shape = matrix.shape();
    let values = read_mlx_reference_f32(runtime, &matrix);
    (values, shape[0] as usize, shape[1] as usize)
}

/// Runs Qwen4's GPU MoE forward and also captures the Shared Expert's
/// intermediate and gated output for per-layer auditing or ANE replacement.
pub(super) fn run_gpu_moe_with_shared_breakdown(
    model: &Qwen3_5TextModel,
    compiled_swiglu: &MlxCompiledSwiGlu,
    ffn_input: &MlxArray,
    moe_weights: &Qwen3_5MoEFeedForwardWeights,
    layer_index: usize,
) -> (MlxArray, MlxArray, MlxArray) {
    let expert_pager = model.expert_pager.as_ref().expect("Qwen4 expert pager");
    let mut attribution = PerformanceAttribution::disabled();
    let moe_output = model
        .forward_qwen3_5_moe(
            ffn_input,
            moe_weights,
            expert_pager,
            layer_index,
            true,
            Qwen3_5MoEPagedExecutionMode::ProductionDefault,
            &mut attribution,
        )
        .expect("GPU MoE forward");
    let (shared_inter, shared_out) =
        gpu_shared_expert_breakdown(model, compiled_swiglu, ffn_input, moe_weights);
    (moe_output, shared_inter, shared_out)
}

/// Periodic ETA/progress logger for 40-layer Qwen4 Phase 0 passes.
pub(super) struct LayerProgressTracker<'a> {
    phase_label: &'a str,
    total_layers: usize,
    started_at: Instant,
    last_log_at: Instant,
}

impl<'a> LayerProgressTracker<'a> {
    pub(super) fn start(phase_label: &'a str, total_layers: usize) -> Self {
        let now = Instant::now();
        Self {
            phase_label,
            total_layers,
            started_at: now,
            last_log_at: now,
        }
    }

    pub(super) fn advance(&mut self, completed: usize) {
        if self.last_log_at.elapsed() >= PROGRESS_INTERVAL || completed == self.total_layers {
            let elapsed = self.started_at.elapsed().as_secs_f64();
            let eta = elapsed / completed as f64 * (self.total_layers - completed) as f64;
            eprintln!(
                "[qwen4-phase0] {}: {completed}/{} ({:.0}%) | elapsed {elapsed:.1}s | ETA {eta:.1}s",
                self.phase_label,
                self.total_layers,
                100.0 * completed as f64 / self.total_layers as f64,
            );
            self.last_log_at = Instant::now();
        }
    }
}
