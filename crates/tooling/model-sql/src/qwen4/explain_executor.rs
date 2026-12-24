//! Zero-hot-path-cost GPU `EXPLAIN ANALYZE` + Logit Lens executor for Qwen 4.
//!
//! Runs completely outside `astronomicald` and `astronomical-inference-worker`
//! using `qwen35`'s existing public forward primitives, evaluating operator
//! boundaries on demand so normal serving never drains GPU pipelines (#3451).

use std::path::Path;
use std::time::Instant;

use mlx_bridge::MlxArray;
use qwen35::qwen3_5_core::configuration::Qwen4ExpArchitecture;
use qwen35::qwen3_5_text::Qwen3_5TextModel;
use qwen35::qwen4_exp::Qwen4ExpModelBaseExt;
use qwen35::{
    Qwen3_5ArtifactValidator, Qwen3_5Tokenizer, TextModelChunkingConfiguration,
    request_decoder_state_from_qwen3_5_config,
};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};

use crate::backend::ModelSqlError;
use crate::binary_units::{BYTES_PER_BINARY_GB, effective_bandwidth_binary_gb_per_second};
use crate::explain::{
    ExplainAnalyzeOptions, ExplainAnalyzeReport, LogitLensLayerSnapshot, OperatorKind,
    PredictedTokenCandidate, QueryPlanNode,
};

use super::explain_layer_steps::execute_instrumented_layer;
use super::explain_metrics::{
    decode_single_token, extract_top_k_predictions, map_execution_error, sum_array_bytes,
};
use super::schema_inspector::architecture_family_label;

const EXPLAIN_MAX_OUTPUT_TOKENS: u32 = 4_096;
const FULL_ATTENTION_KV_GROWTH_TOKENS: u32 = 256;
const PREFILL_GRAPH_SUBMISSION_LAYER_INTERVAL: u32 = 0;
const SSD_PAGING_GENERATION_LAYER_INTERVAL: u32 = 3;
const LOGIT_LENS_TOP_K: usize = 3;

/// Loads a Qwen 4 checkpoint and executes an instrumented, layer-by-layer
/// `EXPLAIN ANALYZE` pass over `options.prompt`.
pub fn execute_qwen4_explain_analyze(
    model_directory: &Path,
    options: &ExplainAnalyzeOptions,
) -> Result<ExplainAnalyzeReport, ModelSqlError> {
    if !model_directory.is_dir() {
        return Err(ModelSqlError::MissingModelDirectory {
            path: model_directory.display().to_string(),
        });
    }
    if options.prompt.is_empty() {
        return Err(ModelSqlError::InvalidQuery {
            detail: "EXPLAIN ANALYZE requires a non-empty prompt".to_owned(),
        });
    }
    let (model, tokenizer, architecture, model_name) =
        load_qwen4_for_explain(model_directory, options.memory_limit_binary_gb)?;
    let prompt_token_ids = tokenizer
        .encode_prompt(&options.prompt)
        .map_err(map_execution_error)?;
    if prompt_token_ids.is_empty() {
        return Err(ModelSqlError::InvalidQuery {
            detail: "prompt encoded to zero tokens".to_owned(),
        });
    }
    let prompt_token_texts: Vec<String> = prompt_token_ids
        .iter()
        .map(|&token_id| decode_single_token(&tokenizer, token_id))
        .collect();
    // Run one minimal 1-token warmup pass so Metal kernel compilation and cold
    // page faults do not skew Layer 0 timings or effective GB/s measurements.
    run_minimal_warmup_pass(&model, architecture, prompt_token_ids[0])?;
    run_instrumented_forward(
        &model,
        &tokenizer,
        architecture,
        model_name,
        options,
        prompt_token_ids,
        prompt_token_texts,
    )
}

fn run_minimal_warmup_pass(
    model: &Qwen3_5TextModel,
    architecture: Qwen4ExpArchitecture,
    warmup_token_id: u32,
) -> Result<(), ModelSqlError> {
    let warmup_tokens = vec![warmup_token_id];
    let mut warmup_state = request_decoder_state_from_qwen3_5_config(
        &model.config,
        FULL_ATTENTION_KV_GROWTH_TOKENS as i32,
    )
    .map_err(map_execution_error)?;
    model
        .flash_next()
        .record_qwen4_exp_forward_tokens(&mut warmup_state, warmup_tokens.clone())
        .map_err(map_execution_error)?;
    let (mut lanes, _embed_node) = execute_pk_lookup(model, &warmup_tokens)?;
    let mut discarded_nodes = Vec::new();
    for layer_index in 0..model.weights.decoder_layer_weights.len() {
        lanes = execute_instrumented_layer(
            model,
            layer_index,
            1,
            &architecture,
            lanes,
            &mut warmup_state,
            false,
            &mut discarded_nodes,
        )?;
    }
    let logits = model
        .final_vocabulary_logits(&lanes, 1)
        .map_err(map_execution_error)?;
    model
        .runtime
        .evaluate_arrays(&[&logits])
        .map_err(map_execution_error)?;
    Ok(())
}

fn load_qwen4_for_explain(
    model_directory: &Path,
    memory_limit_binary_gb: u64,
) -> Result<
    (
        Qwen3_5TextModel,
        Qwen3_5Tokenizer,
        Qwen4ExpArchitecture,
        String,
    ),
    ModelSqlError,
> {
    let validated_artifact = Qwen3_5ArtifactValidator::new()
        .validate(model_directory, EXPLAIN_MAX_OUTPUT_TOKENS)
        .map_err(|validation_error| ModelSqlError::ArtifactValidation {
            detail: validation_error.to_string(),
        })?;
    let architecture = validated_artifact
        .config()
        .qwen4_exp_architecture()
        .ok_or_else(|| ModelSqlError::UnsupportedArchitecture {
            detail: "EXPLAIN ANALYZE currently supports Qwen 4 MoE checkpoints".to_owned(),
        })?;
    let tokenizer = Qwen3_5Tokenizer::from_validated_artifact(&validated_artifact)
        .map_err(map_execution_error)?;
    let model_name = model_directory
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| validated_artifact.model_id().to_owned());
    let active_limit_bytes = usize::try_from(
        memory_limit_binary_gb
            .max(1)
            .saturating_mul(BYTES_PER_BINARY_GB),
    )
    .unwrap_or(usize::MAX);
    let memory_limits = MlxMemoryLimits::new(active_limit_bytes, active_limit_bytes)
        .map_err(map_execution_error)?;
    let runtime = MlxRuntime::initialize(memory_limits).map_err(map_execution_error)?;
    let chunking = TextModelChunkingConfiguration::new(
        FULL_ATTENTION_KV_GROWTH_TOKENS,
        PREFILL_GRAPH_SUBMISSION_LAYER_INTERVAL,
        SSD_PAGING_GENERATION_LAYER_INTERVAL,
    )
    .map_err(map_execution_error)?;
    let mut model = Qwen3_5TextModel::load(runtime, validated_artifact, model_directory, chunking)
        .map_err(map_execution_error)?;
    let _held_whole = model
        .hold_every_layer_in_memory()
        .map_err(map_execution_error)?;
    Ok((model, tokenizer, architecture, model_name))
}

#[allow(clippy::too_many_arguments)]
fn run_instrumented_forward(
    model: &Qwen3_5TextModel,
    tokenizer: &Qwen3_5Tokenizer,
    architecture: Qwen4ExpArchitecture,
    model_name: String,
    options: &ExplainAnalyzeOptions,
    prompt_token_ids: Vec<u32>,
    prompt_token_texts: Vec<String>,
) -> Result<ExplainAnalyzeReport, ModelSqlError> {
    let token_count = i32::try_from(prompt_token_ids.len()).map_err(map_execution_error)?;
    let mut request_decoder_state = request_decoder_state_from_qwen3_5_config(
        &model.config,
        FULL_ATTENTION_KV_GROWTH_TOKENS as i32,
    )
    .map_err(map_execution_error)?;
    model
        .flash_next()
        .record_qwen4_exp_forward_tokens(&mut request_decoder_state, prompt_token_ids.clone())
        .map_err(map_execution_error)?;
    let mut plan_nodes = Vec::new();
    let mut logit_lens = Vec::new();
    let (mut lanes, embed_node) = execute_pk_lookup(model, &prompt_token_ids)?;
    plan_nodes.push(embed_node);
    let layer_count = model.weights.decoder_layer_weights.len();
    for layer_index in 0..layer_count {
        let should_emit_layer_nodes = layer_matches_filter(layer_index, options);
        lanes = execute_instrumented_layer(
            model,
            layer_index,
            token_count,
            &architecture,
            lanes,
            &mut request_decoder_state,
            should_emit_layer_nodes,
            &mut plan_nodes,
        )?;
        if options.enable_logit_lens && should_emit_layer_nodes {
            let lens_logits = model
                .final_vocabulary_logits(&lanes, token_count)
                .map_err(map_execution_error)?;
            let top_candidates =
                extract_top_k_predictions(&lens_logits, LOGIT_LENS_TOP_K, tokenizer)?;
            logit_lens.push(LogitLensLayerSnapshot {
                layer_index,
                top_candidates,
            });
        }
    }
    let (final_predictions, final_node) =
        execute_final_catalog_rank(model, tokenizer, &lanes, token_count, options.top_k_tokens)?;
    plan_nodes.push(final_node);
    let total_elapsed_millis: f64 = plan_nodes.iter().map(|node| node.elapsed_millis).sum();
    let total_weight_bytes_scanned: u64 = plan_nodes
        .iter()
        .map(|node| node.weight_bytes_scanned)
        .sum();
    Ok(ExplainAnalyzeReport {
        model_name,
        architecture_family: architecture_family_label(architecture.variant),
        prompt: options.prompt.clone(),
        inspected_token_position: prompt_token_ids.len().saturating_sub(1),
        prompt_token_ids,
        prompt_token_texts,
        total_elapsed_millis,
        total_weight_bytes_scanned,
        aggregate_bandwidth_gb_per_second: effective_bandwidth_binary_gb_per_second(
            total_weight_bytes_scanned,
            total_elapsed_millis,
        ),
        plan_nodes,
        final_predictions,
        logit_lens,
    })
}

fn execute_pk_lookup(
    model: &Qwen3_5TextModel,
    prompt_token_ids: &[u32],
) -> Result<(MlxArray, QueryPlanNode), ModelSqlError> {
    let started_at = Instant::now();
    let token_indices = model
        .token_indices_without_validation(prompt_token_ids)
        .map_err(map_execution_error)?;
    let embeddings = model
        .context_free_token_meanings(&token_indices)
        .map_err(map_execution_error)?;
    let lanes = model
        .flash_next()
        .decoder_layer_input(embeddings)
        .map_err(map_execution_error)?;
    model
        .runtime
        .evaluate_arrays(&[&lanes])
        .map_err(map_execution_error)?;
    let elapsed_millis = started_at.elapsed().as_secs_f64() * 1_000.0;
    let bytes_scanned = estimate_embedding_lookup_bytes(model, prompt_token_ids.len());
    let node = QueryPlanNode::new(
        OperatorKind::PkLookup,
        None,
        "catalog.embed_tokens",
        elapsed_millis,
        bytes_scanned,
        format!(
            "Fetched {} token rows into 4 residual lanes",
            prompt_token_ids.len()
        ),
    );
    Ok((lanes, node))
}

fn execute_final_catalog_rank(
    model: &Qwen3_5TextModel,
    tokenizer: &Qwen3_5Tokenizer,
    lanes: &MlxArray,
    token_count: i32,
    top_k_tokens: usize,
) -> Result<(Vec<PredictedTokenCandidate>, QueryPlanNode), ModelSqlError> {
    let started_at = Instant::now();
    let final_logits = model
        .final_vocabulary_logits(lanes, token_count)
        .map_err(map_execution_error)?;
    model
        .runtime
        .evaluate_arrays(&[&final_logits])
        .map_err(map_execution_error)?;
    let elapsed_millis = started_at.elapsed().as_secs_f64() * 1_000.0;
    let predictions = extract_top_k_predictions(&final_logits, top_k_tokens, tokenizer)?;
    let mut head_arrays = Vec::new();
    model
        .weights
        .language_model_head_weights
        .append_array_references(&mut head_arrays);
    if let Some(final_mixer) = model.weights.final_lane_mixer.as_deref() {
        final_mixer.append_array_references(&mut head_arrays);
    }
    let bytes_scanned = sum_array_bytes(&head_arrays);
    let node = QueryPlanNode::new(
        OperatorKind::FullCatalogRank,
        None,
        "catalog.lm_head",
        elapsed_millis,
        bytes_scanned,
        format!(
            "Final bus merge + full {}-row vocabulary rank",
            model.config.vocabulary_size()
        ),
    );
    Ok((predictions, node))
}

fn estimate_embedding_lookup_bytes(model: &Qwen3_5TextModel, token_count: usize) -> u64 {
    let mut embedding_arrays = Vec::new();
    model
        .weights
        .embedding_weights
        .append_array_references(&mut embedding_arrays);
    let total_table_bytes = sum_array_bytes(&embedding_arrays);
    let vocab_size = u64::from(model.config.vocabulary_size()).max(1);
    (total_table_bytes / vocab_size).saturating_mul(token_count as u64)
}

fn layer_matches_filter(layer_index: usize, options: &ExplainAnalyzeOptions) -> bool {
    let above_min = options
        .layer_filter_start
        .is_none_or(|start| layer_index >= start);
    let below_max = options
        .layer_filter_end
        .is_none_or(|end| layer_index <= end);
    above_min && below_max
}
