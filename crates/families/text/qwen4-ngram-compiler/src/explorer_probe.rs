//! 360-degree Phrase & Fact X-Ray Explorer over Qwen4's physical N-gram shards and Layer-1 PLE projections.

use std::collections::BTreeSet;

use mlx_bridge::{MlxArray, MlxDtype};
use ngram_database_contract::{
    HeadNgramHit, NgramAblationReport, PhraseXrayReport, TokenPhraseXray,
    TokenProbabilityCandidate, XrayHeadSummary,
};
use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;
use qwen4_ngram_store::tokenizer::encode_tiktoken_checked;

use crate::error::Qwen4NgramCompilerError;
use crate::forward::norms_and_lanes::lanes_from_embeddings;
use crate::forward::ple_ngram::compute_ple_gated_values;
use crate::inference::{
    GenerationSettings, Qwen4ExecutionContext, extract_top_candidates, generate_qwen4_reply,
};

struct PleProjectedSignals {
    lane_gates_by_token: Vec<[f32; 4]>,
    value_norms: Vec<f32>,
    top_lexical_by_token: Vec<Vec<TokenProbabilityCandidate>>,
}

/// Runs a 360-degree Layer-1 N-gram X-Ray on `phrase`.
pub fn probe_phrase_360(
    exec: &Qwen4ExecutionContext<'_>,
    phrase: &str,
) -> Result<PhraseXrayReport, Qwen4NgramCompilerError> {
    let normalized_phrase = if phrase.starts_with(' ') || phrase.is_empty() {
        phrase.to_owned()
    } else {
        format!(" {}", phrase.trim())
    };
    let token_ids = encode_tiktoken_checked(exec.tokenizer, &normalized_phrase, false)?;
    if token_ids.is_empty() {
        return Ok(PhraseXrayReport {
            phrase: phrase.to_owned(),
            tokens: Vec::new(),
        });
    }
    let traces = exec
        .ngram_store
        .hash_tables()
        .trace_sequence(&token_ids, exec.ngram_store.geometry());
    let flat_row_ids = exec.ngram_store.hash_tables().row_ids(
        &exec.ngram_store.hash_tables().initial_context(),
        &token_ids,
    );
    let scaled_floats = exec
        .ngram_store
        .gather_scaled_token_embeddings(&flat_row_ids)?;
    let projected = project_ple_lexical_signals(exec, &token_ids, &scaled_floats)?;
    let emb_width = exec.config.ngram_embedding_width as usize;
    let mut token_reports = Vec::with_capacity(traces.len());
    for (pos, trace) in traces.into_iter().enumerate() {
        let emb_slice = &scaled_floats[pos * emb_width..(pos + 1) * emb_width];
        let emb_norm = l2_norm_of(emb_slice);
        let heads = inspect_token_heads(exec.ngram_store, &trace.head_hits, exec.modified_row_ids)?;
        token_reports.push(TokenPhraseXray {
            token_position: pos,
            token_id: trace.token_id,
            token_text: exec.tokenizer.decode_single_token(trace.token_id),
            bigram_text: exec.tokenizer.decode(&trace.bigram_tokens, false),
            trigram_text: exec.tokenizer.decode(&trace.trigram_tokens, false),
            combined_embedding_l2_norm: emb_norm,
            value_projection_l2_norm: projected.value_norms[pos],
            lane_gates: projected.lane_gates_by_token[pos],
            top_lexical_projections: projected.top_lexical_by_token[pos].clone(),
            heads,
        });
    }
    Ok(PhraseXrayReport {
        phrase: phrase.to_owned(),
        tokens: token_reports,
    })
}

/// Compares Qwen4's live answer with Layer-1 N-gram shards enabled vs. ablated (zeroed).
pub fn probe_prompt_ngram_ablation(
    exec: &Qwen4ExecutionContext<'_>,
    question: &str,
    max_new_tokens: usize,
) -> Result<NgramAblationReport, Qwen4NgramCompilerError> {
    let with_ngram = generate_qwen4_reply(
        exec,
        question,
        GenerationSettings {
            max_new_tokens,
            enable_thinking: false,
            ablate_ngram: false,
        },
    )?;
    let ablated_ngram = generate_qwen4_reply(
        exec,
        question,
        GenerationSettings {
            max_new_tokens,
            enable_thinking: false,
            ablate_ngram: true,
        },
    )?;
    Ok(NgramAblationReport {
        question: question.to_owned(),
        with_ngram,
        ablated_ngram,
    })
}

fn project_ple_lexical_signals(
    exec: &Qwen4ExecutionContext<'_>,
    token_ids: &[u32],
    scaled_floats: &[f32],
) -> Result<PleProjectedSignals, Qwen4NgramCompilerError> {
    let (gates_flat, proj_vals_f32, lex_logits) =
        evaluate_ple_probe_tensors(exec, token_ids, scaled_floats)?;
    let hidden = exec.config.hidden_size as usize;
    let vocab = exec.config.vocabulary_size as i32;
    let mut lane_gates_by_token = Vec::with_capacity(token_ids.len());
    let mut value_norms = Vec::with_capacity(token_ids.len());
    let mut top_lexical_by_token = Vec::with_capacity(token_ids.len());
    for pos in 0..token_ids.len() {
        let g = &gates_flat[pos * 4..(pos + 1) * 4];
        lane_gates_by_token.push([g[0], g[1], g[2], g[3]]);
        value_norms.push(l2_norm_of(&proj_vals_f32[pos * hidden..(pos + 1) * hidden]));
        let row_logits = exec.context.slice(
            &lex_logits,
            &[0, pos as i32, 0],
            &[1, (pos + 1) as i32, vocab],
            &[1, 1, 1],
        )?;
        top_lexical_by_token.push(extract_top_candidates(
            exec.context,
            exec.tokenizer,
            &row_logits,
            8,
        )?);
    }
    Ok(PleProjectedSignals {
        lane_gates_by_token,
        value_norms,
        top_lexical_by_token,
    })
}

fn evaluate_ple_probe_tensors(
    exec: &Qwen4ExecutionContext<'_>,
    token_ids: &[u32],
    scaled_floats: &[f32],
) -> Result<(Vec<f32>, Vec<f32>, MlxArray), Qwen4NgramCompilerError> {
    let tok_count = token_ids.len() as i32;
    let emb_width = exec.config.ngram_embedding_width as i32;
    let i32_ids: Vec<i32> = token_ids.iter().map(|&id| id as i32).collect();
    let tok_arr = MlxArray::from_i32(&i32_ids, &[1, tok_count])?;
    let tok_emb = exec
        .weights
        .embed_tokens
        .embed_tokens(exec.context, &tok_arr)?;
    let lanes = lanes_from_embeddings(
        exec.context,
        &tok_emb,
        exec.config.residual_lane_count as usize,
    )?;
    let ple_weights = exec.weights.layers[exec.config.ngram_layer_index]
        .ple
        .as_ref()
        .ok_or_else(|| Qwen4NgramCompilerError::InvalidInput {
            reason: "missing PLE weights on configured ngram_layer_index".to_owned(),
        })?;
    let ngram_arr = exec.context.astype(
        &MlxArray::from_f32(scaled_floats, &[1, tok_count, emb_width])?,
        lanes.dtype(),
    )?;
    let ple_projection =
        compute_ple_gated_values(exec.context, exec.config, ple_weights, &lanes, &ngram_arr)?;
    let gates_flat = exec
        .context
        .astype(&ple_projection.lane_gates, MlxDtype::Float32)?
        .to_vec_f32()?;
    let proj_vals = ple_weights
        .value_projection
        .apply(exec.context, &ngram_arr)?;
    let proj_vals_f32 = exec
        .context
        .astype(&proj_vals, MlxDtype::Float32)?
        .to_vec_f32()?;
    let lex_logits = exec.context.astype(
        &exec.weights.lm_head.apply(exec.context, &proj_vals)?,
        MlxDtype::Float32,
    )?;
    Ok((gates_flat, proj_vals_f32, lex_logits))
}

fn inspect_token_heads(
    ngram_store: &NgramShardFileStore,
    hits: &[HeadNgramHit],
    modified_row_ids: &BTreeSet<u64>,
) -> Result<Vec<XrayHeadSummary>, Qwen4NgramCompilerError> {
    let mut summaries = Vec::with_capacity(hits.len());
    for hit in hits {
        let inspected = ngram_store.inspect_head_row(hit.global_row_id)?;
        summaries.push(XrayHeadSummary {
            hit: hit.clone(),
            shard_file_name: inspected.shard_file_name,
            weight_file_offset: inspected.weight_file_offset,
            l2_norm: inspected.l2_norm,
            min_value: inspected.min_value,
            max_value: inspected.max_value,
            is_modified: modified_row_ids.contains(&hit.global_row_id),
        });
    }
    Ok(summaries)
}

fn l2_norm_of(values: &[f32]) -> f32 {
    values.iter().map(|&v| v * v).sum::<f32>().sqrt()
}
