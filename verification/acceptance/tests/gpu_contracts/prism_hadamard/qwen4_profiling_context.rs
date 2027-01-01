//! Model loading, coding-fixture tokenization, pre-populated long-context
//! sparse-attention state synthesis, kernel coverage auditing, and profiler
//! JSON roofline reporting for the Qwen 4 profiling baseline (#3100).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use mlx_bridge::{MlxArray, MlxDtype};
use model_serving::qwen4_exp::growing_sequence::GrowingSequence;
use model_serving::qwen4_exp::request_state::{
    IndexerLayerState, Qwen4ExpRequestState, layer_and_qwen4_exp_state,
};
use model_serving::{
    AstroDecoderStateCacheState, PerformanceAttribution, Qwen3_5ArtifactValidator,
    Qwen3_5MoEPagedExecutionMode, Qwen3_5TextModel, Qwen4ExpModelBaseExt as _,
    RequestDecoderStateStack, TextModelChunkingConfiguration,
};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use test_harness::test_run::TestRunContext;

use super::shared_core::empty_qwen3_5_state as empty_shared_core_state;
use super::support::{PREFILL_CHUNK_TOKENS, pack_directory, pack_tokenizer};

const BYTES_PER_GIGABYTE: u64 = 1_073_741_824;
const DEFAULT_ACTIVE_MEMORY_LIMIT_GB: u64 = 32;
const DEFAULT_MLX_BUFFER_CACHE_LIMIT_GB: u64 = 2;
const RESIDENCY_HEADROOM_BYTES: u64 = 4 * BYTES_PER_GIGABYTE;
const MAXIMUM_OUTPUT_TOKENS: u32 = 4_096;
const CODING_FIXTURE_SOURCE: &str = include_str!("../../fixtures/synthetic_coding_fixture.txt");

/// Placement mode selected for the loaded Qwen 4 profiling model.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Qwen4ResidencyMode {
    ResidentWholeModel,
    StreamedExperts,
}

/// Loaded Qwen 4 model with its configured memory ceiling and placement mode.
pub(super) struct LoadedQwen4ProfilingModel {
    pub(super) model: Qwen3_5TextModel,
    pub(super) residency_mode: Qwen4ResidencyMode,
    pub(super) active_memory_limit_bytes: u64,
}

/// Loads the configured Qwen 4 pack using the test-run configuration's MLX
/// memory ceiling, seating every expert layer complete in `astro_expert_cache`
/// when the pack fits with headroom and streaming otherwise.
pub(super) fn load_qwen4_profiling_model() -> LoadedQwen4ProfilingModel {
    let model_directory = pack_directory();
    let active_memory_limit_bytes = configured_memory_limit_bytes();
    let mlx_buffer_cache_limit_bytes =
        (DEFAULT_MLX_BUFFER_CACHE_LIMIT_GB * BYTES_PER_GIGABYTE).min(active_memory_limit_bytes);
    let runtime = MlxRuntime::initialize(
        MlxMemoryLimits::new(
            active_memory_limit_bytes as usize,
            mlx_buffer_cache_limit_bytes as usize,
        )
        .expect("MLX memory limits are valid"),
    )
    .expect("MLX runtime initializes");
    let validated_artifact = Qwen3_5ArtifactValidator::new()
        .validate(&model_directory, MAXIMUM_OUTPUT_TOKENS)
        .expect("Qwen 4 pack artifact validates");
    let chunking = TextModelChunkingConfiguration::new(
        PREFILL_CHUNK_TOKENS as u32,
        0,
        config::DEFAULT_EXPERIMENTAL_SSD_PAGING_GENERATION_GRAPH_SUBMISSION_LAYER_INTERVAL,
    )
    .expect("chunking configuration is valid");
    let mut model = Qwen3_5TextModel::load_with_performance_attribution(
        runtime,
        validated_artifact,
        &model_directory,
        true,
        chunking,
        &mut PerformanceAttribution::disabled(),
    )
    .expect("Qwen 4 pack loads");
    let residency_mode =
        configure_residency_and_accelerators(&mut model, active_memory_limit_bytes);
    LoadedQwen4ProfilingModel {
        model,
        residency_mode,
        active_memory_limit_bytes,
    }
}

fn configured_memory_limit_bytes() -> u64 {
    let test_run_config = TestRunContext::current().configuration;
    test_run_config
        .paging_experiment
        .maximum_mlx_memory_bytes()
        .unwrap_or(DEFAULT_ACTIVE_MEMORY_LIMIT_GB * BYTES_PER_GIGABYTE)
}

fn configure_residency_and_accelerators(
    model: &mut Qwen3_5TextModel,
    active_memory_limit_bytes: u64,
) -> Qwen4ResidencyMode {
    let fits_whole_in_memory = model
        .expert_pager
        .as_ref()
        .and_then(|pager| pager.complete_expert_payload_byte_count().ok())
        .is_some_and(|expert_bytes| {
            expert_bytes.saturating_add(RESIDENCY_HEADROOM_BYTES) <= active_memory_limit_bytes
        });
    let residency_mode = if fits_whole_in_memory
        && model
            .hold_every_layer_in_memory()
            .expect("resident Qwen 4 layers seat")
    {
        Qwen4ResidencyMode::ResidentWholeModel
    } else {
        model
            .materialize_target_weights_with(
                model_serving::qwen3_5_core::model_math::weights::DecoderLayerResidency::BoundWeights,
            )
            .expect("streamed Qwen 4 target weights materialize");
        model.open_memory_governor();
        let _ = model.bound_mlx_buffer_cache_to_measured_working_buffers();
        if model.expert_pager.is_some() {
            model.set_in_graph_table_serving(true);
        }
        Qwen4ResidencyMode::StreamedExperts
    };
    model.base.flash_next_mut().enable_fused_lane_mixing();
    model.base.enable_fused_moe_decode();
    model.base.fuse_shared_input_projections();
    residency_mode
}

/// Encodes the repository coding fixture (`synthetic_coding_fixture.txt`) and
/// returns exactly `token_count` token IDs, repeating cleanly only if a caller
/// asks for more tokens than the fixture's ~7,000 tokens.
pub(super) fn coding_fixture_token_ids(token_count: usize) -> Vec<u32> {
    let tokenizer = pack_tokenizer();
    let encoded_fixture: Vec<u32> = tokenizer
        .encode_prompt(CODING_FIXTURE_SOURCE)
        .expect("synthetic coding fixture encodes");
    assert!(
        !encoded_fixture.is_empty(),
        "synthetic coding fixture must encode to at least one token"
    );
    encoded_fixture
        .into_iter()
        .cycle()
        .take(token_count)
        .collect()
}

/// Evaluates embedded lane inputs `[1, token_count, lane_width]` once so single-
/// layer profiler jobs share evaluated inputs across every measurement pass.
pub(super) fn evaluated_lane_inputs(model: &Qwen3_5TextModel, token_ids: &[u32]) -> MlxArray {
    let signed_token_ids: Vec<i32> = token_ids
        .iter()
        .map(|token_id| i32::try_from(*token_id).expect("token id fits i32"))
        .collect();
    let token_indices = model
        .runtime()
        .array_from_i32(&signed_token_ids, &[1, signed_token_ids.len() as i32])
        .expect("token indices upload");
    let embedded_lanes = model
        .context_free_token_meanings(&token_indices)
        .and_then(|embeddings| model.flash_next().decoder_layer_input(embeddings))
        .expect("coding fixture tokens embed into residual lanes");
    model
        .runtime()
        .evaluate_arrays(&[&embedded_lanes])
        .expect("embedded lane inputs evaluate");
    embedded_lanes
}

/// Evaluates a reusable synthetic long-context snapshot (`past_token_count`
/// tokens) for either one full-attention layer or every full-attention layer.
///
/// Using deterministic pseudo-random bfloat16 KV slabs and compressed indexer
/// `block_keys` lets single-layer and whole-model profiling enter the past-
/// budget sparse-attention regime (`16,384`+ tokens) in milliseconds without
/// prefilling 16K tokens through all 40-48 layers first.
pub(super) struct SyntheticLongContextFixture {
    pub(super) past_token_count: i32,
    key_slab: MlxArray,
    value_slab: MlxArray,
    block_keys: MlxArray,
    compress_ratio: i32,
    indexer_head_dimension: i32,
}

impl SyntheticLongContextFixture {
    pub(super) fn build(model: &Qwen3_5TextModel, past_token_count: i32) -> Self {
        let runtime = model.runtime();
        let architecture = model
            .config
            .qwen4_exp_architecture()
            .expect("Qwen 4 profiling seam requires a Qwen 4 / Flash-Next model");
        let compress_ratio = architecture.indexer_compress_ratio as i32;
        assert_eq!(
            past_token_count % compress_ratio,
            0,
            "past_token_count must be a multiple of indexer_compress_ratio"
        );
        let kv_heads = model.config.key_value_head_count() as i32;
        let head_dim = model.config.head_dimension() as i32;
        let indexer_head_dimension = architecture.indexer_head_dimension as i32;
        let complete_blocks = past_token_count / compress_ratio;

        let key_slab =
            random_bf16_tensor(runtime, 3100, &[1, kv_heads, past_token_count, head_dim]);
        let value_slab =
            random_bf16_tensor(runtime, 3101, &[1, kv_heads, past_token_count, head_dim]);
        let block_keys = random_bf16_tensor(
            runtime,
            3102,
            &[1, 1, complete_blocks, indexer_head_dimension],
        );
        runtime
            .evaluate_arrays(&[&key_slab, &value_slab, &block_keys])
            .expect("synthetic long-context tensors evaluate");
        Self {
            past_token_count,
            key_slab,
            value_slab,
            block_keys,
            compress_ratio,
            indexer_head_dimension,
        }
    }

    /// Creates a fresh `RequestDecoderStateStack` populated at
    /// `self.past_token_count` for `target_layer` (or every full-attention
    /// layer when `target_layer` is `None`).
    pub(super) fn build_decoder_state(
        &self,
        model: &Qwen3_5TextModel,
        target_layer: Option<usize>,
    ) -> Result<RequestDecoderStateStack, String> {
        let runtime = model.runtime();
        let mut decoder_state = empty_shared_core_state(model);
        model
            .flash_next()
            .install_empty_qwen4_exp_state_if_needed(&mut decoder_state)
            .map_err(|state_error| state_error.to_string())?;
        let full_attention_layers: Vec<usize> = match target_layer {
            Some(layer_index) if model.config.decoder_layer_is_full_attention(layer_index) => {
                vec![layer_index]
            }
            Some(_) => Vec::new(),
            None => model.config.full_attention_decoder_layer_indexes(),
        };
        for layer_index in full_attention_layers {
            self.populate_full_attention_layer(runtime, &mut decoder_state, layer_index)?;
        }
        // Materialize all populated KV slabs and indexer buffers before the
        // timed pass so setup `SliceUpdate` operations never leak into the
        // profiled layer or procedure graph.
        let mut setup_arrays = Vec::new();
        for layer_state in decoder_state.layers() {
            if let AstroDecoderStateCacheState::AppendOnlyAttention { attention } = layer_state {
                if let Some(keys) = attention.keys_state() {
                    setup_arrays.push(keys);
                }
                if let Some(values) = attention.values_state() {
                    setup_arrays.push(values);
                }
            }
        }
        decoder_state.append_family_state_evaluation_arrays(&mut setup_arrays);
        runtime
            .evaluate_arrays(&setup_arrays)
            .map_err(|eval_error| eval_error.to_string())?;
        Ok(decoder_state)
    }

    fn populate_full_attention_layer(
        &self,
        runtime: &MlxRuntime,
        decoder_state: &mut RequestDecoderStateStack,
        layer_index: usize,
    ) -> Result<(), String> {
        if let Some(AstroDecoderStateCacheState::AppendOnlyAttention { attention }) =
            decoder_state.layer_mut(layer_index)
        {
            attention
                .update_and_fetch(runtime, &self.key_slab, &self.value_slab, 0)
                .map_err(|kv_error| kv_error.to_string())?;
        }
        let block_keys_sequence = GrowingSequence::starting_with(runtime, &self.block_keys, 2)
            .map_err(|seq_error| seq_error.to_string())?;
        let tail_keys = runtime
            .zeros(
                &[1, self.compress_ratio, self.indexer_head_dimension],
                MlxDtype::BFloat16,
            )
            .map_err(|tail_error| tail_error.to_string())?;
        let qwen4_state = decoder_state
            .family_state_mut::<Qwen4ExpRequestState>()
            .ok_or_else(|| "Qwen 4 family state missing".to_owned())?;
        qwen4_state.indexer_by_layer[layer_index] = Some(
            IndexerLayerState::with_synced_superblocks(
                runtime,
                block_keys_sequence,
                tail_keys,
                0,
                self.past_token_count,
            )
            .map_err(|sync_error| sync_error.to_string())?,
        );
        Ok(())
    }
}

/// Builds a fresh `RequestDecoderStateStack`, either populated from
/// `long_context` or initialized empty with Qwen 4 family state installed.
pub(super) fn prepare_qwen4_decoder_state(
    model: &Qwen3_5TextModel,
    long_context: Option<&SyntheticLongContextFixture>,
    target_layer: Option<usize>,
) -> Result<RequestDecoderStateStack, String> {
    if let Some(long_context_fixture) = long_context {
        return long_context_fixture.build_decoder_state(model, target_layer);
    }
    let mut decoder_state = empty_shared_core_state(model);
    model
        .flash_next()
        .install_empty_qwen4_exp_state_if_needed(&mut decoder_state)
        .map_err(|state_error| state_error.to_string())?;
    Ok(decoder_state)
}

/// Runs one decoder layer for single-layer profiling jobs with Qwen 4 family
/// state wired in and production default paged execution.
pub(super) fn forward_one_profiled_decoder_layer(
    model: &Qwen3_5TextModel,
    decoder_state: &mut RequestDecoderStateStack,
    layer_index: usize,
    embedded_rows: &MlxArray,
    token_count: i32,
    rope_offset_tokens: i32,
) -> Result<MlxArray, model_serving::TextExecutionError> {
    let forward_layer_weights = model.forward_layer_weights(layer_index)?;
    let (layer_model_state, qwen4_exp_state) =
        layer_and_qwen4_exp_state(decoder_state, layer_index)?;
    model.forward_decoder_layer(
        embedded_rows,
        token_count,
        rope_offset_tokens,
        layer_index,
        forward_layer_weights.decoder_layer_weights(),
        layer_model_state,
        None,
        None,
        Qwen3_5MoEPagedExecutionMode::ProductionDefault,
        qwen4_exp_state,
        &mut PerformanceAttribution::disabled(),
    )
}

/// Returns `<repo-root>/target/tmp/<subdirectory>` for profiler HTML/JSON output.
pub(super) fn profiler_report_directory(subdirectory: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tmp")
        .join(subdirectory)
}

fn random_bf16_tensor(runtime: &MlxRuntime, seed: u64, shape: &[i32]) -> MlxArray {
    let random_key = runtime.random_key(seed).expect("random key builds");
    runtime
        .random_normal(shape, MlxDtype::BFloat16, 0.0, 0.1, &random_key)
        .expect("synthetic bfloat16 tensor builds")
}

/// Prints model geometry, residency placement, `custom_metal_kernels_in_use`,
/// and expert-projection quantization bit-width counts for audit visibility.
pub(super) fn print_kernel_coverage_audit(loaded: &LoadedQwen4ProfilingModel) {
    let model = &loaded.model;
    let kernels_in_use = model.custom_metal_kernels_in_use();
    let limit_gb = loaded.active_memory_limit_bytes as f64 / BYTES_PER_GIGABYTE as f64;
    let architecture = model.config.qwen4_exp_architecture();
    println!(
        "[qwen4-baseline] audit residency={:?} mlx_limit_gb={limit_gb:.1} layers={} hidden={} q_heads={} kv_heads={} head_dim={} experts={} top_k={} moe_inter={} shared_inter={} qwen4_arch={:?}",
        loaded.residency_mode,
        model.config.layer_count(),
        model.config.hidden_size(),
        model.config.query_head_count(),
        model.config.key_value_head_count(),
        model.config.head_dimension(),
        model.config.expert_count(),
        model.config.experts_per_token(),
        model.config.expert_intermediate_size(),
        model.config.shared_expert_intermediate_size(),
        architecture.as_ref().map(|arch| (
            arch.variant,
            arch.residual_lane_count,
            arch.hyper_connection_low_rank,
            arch.indexer_token_budget,
            arch.indexer_compress_ratio,
        )),
    );
    println!(
        "[qwen4-baseline] custom_metal_kernels_in_use ({}): {:?}",
        kernels_in_use.len(),
        kernels_in_use,
    );
    print_quantization_mix_audit(model);
}

fn print_quantization_mix_audit(model: &Qwen3_5TextModel) {
    let mut bit_group_counts: BTreeMap<(i32, i32), usize> = BTreeMap::new();
    for layer_index in 0..model.config.layer_count() as usize {
        for projection_suffix in [
            "mlp.switch_mlp.gate_proj",
            "mlp.switch_mlp.up_proj",
            "mlp.switch_mlp.down_proj",
        ] {
            let module_name = format!("model.layers.{layer_index}.{projection_suffix}");
            let profile = model.config.quantization_profile_for_module(&module_name);
            *bit_group_counts
                .entry((profile.bits as i32, profile.group_size as i32))
                .or_insert(0) += 1;
        }
    }
    println!("[qwen4-baseline] routed_expert_quantization_mix={bit_group_counts:?}");
}

/// Prints the top GPU-time nodes from a profiler JSON report with `compute_us`,
/// `serial_us`, roofline ceilings, and `limited_by` classification.
pub(super) fn print_top_roofline_nodes(report_path: &Path, label: &str, top_count: usize) {
    let Ok(report_text) = std::fs::read_to_string(report_path) else {
        return;
    };
    let Ok(document) = serde_json::from_str::<serde_json::Value>(&report_text) else {
        return;
    };
    let Some(nodes) = document["nodes"].as_array() else {
        return;
    };
    let mut ranked_nodes: Vec<&serde_json::Value> = nodes
        .iter()
        .filter(|node| {
            node["compute_us"].as_f64().unwrap_or(0.0) > 1.0
                || node["serial_duration_us"].as_f64().unwrap_or(0.0) > 1.0
        })
        .collect();
    ranked_nodes.sort_by(|left, right| {
        let left_time = left["compute_us"].as_f64().unwrap_or(0.0);
        let right_time = right["compute_us"].as_f64().unwrap_or(0.0);
        right_time.total_cmp(&left_time)
    });
    for node in ranked_nodes.into_iter().take(top_count) {
        let work = &node["data_and_arithmetic"];
        let kernel_name = node["kernel_name"]
            .as_str()
            .or_else(|| node["op_name"].as_str())
            .unwrap_or("unknown");
        let compute_us = node["compute_us"].as_f64().unwrap_or(0.0);
        let serial_us = node["serial_duration_us"].as_f64().unwrap_or(0.0);
        let data_ceil_us = work["data_movement_at_ceiling_us"].as_f64().unwrap_or(0.0);
        let arith_ceil_us = work["arithmetic_at_ceiling_us"].as_f64().unwrap_or(0.0);
        let limited_by = work["limited_by"].as_str().unwrap_or("unclassified");
        let work_source = work["work_source"].as_str().unwrap_or("none");
        println!(
            "[qwen4-baseline]   {label} kernel={kernel_name} compute_us={compute_us:.1} serial_us={serial_us:.1} data_ceil_us={data_ceil_us:.1} arith_ceil_us={arith_ceil_us:.1} limited_by={limited_by} source={work_source}"
        );
    }
}
