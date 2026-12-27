//! Zero-hint standalone Qwen4 chat generation reading Layer-1 N-gram shards directly from storage.

use std::collections::BTreeSet;
use std::time::Instant;

use mlx_bridge::{MlxArray, MlxBindingsContext, MlxCompiledElementwiseGraphs};
use ngram_database_contract::{
    InferenceReplyReport, PromptTokenTelemetry, TokenProbabilityCandidate,
};
use qwen4_ngram_store::config::Qwen4CheckpointConfig;
use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;
use qwen4_ngram_store::tokenizer::{Qwen4PromptEncoder, TiktokenBpe};

use crate::error::Qwen4NgramCompilerError;
use crate::forward::model_pass::{StatefulForwardEnv, StatefulForwardOptions};
use crate::forward::{Qwen4SessionState, forward_tokens_stateful};
use crate::weights::Qwen4LanguageWeights;

/// Parameters controlling standalone Qwen4 zero-hint generation.
#[derive(Clone, Copy, Debug)]
pub struct GenerationSettings {
    pub max_new_tokens: usize,
    pub enable_thinking: bool,
    pub ablate_ngram: bool,
}

/// Borrowed execution environment for standalone Qwen4 inference and probing.
pub struct Qwen4ExecutionContext<'a> {
    pub context: &'a MlxBindingsContext,
    pub compiled_graphs: &'a MlxCompiledElementwiseGraphs,
    pub config: &'a Qwen4CheckpointConfig,
    pub weights: &'a Qwen4LanguageWeights,
    pub tokenizer: &'a TiktokenBpe,
    pub ngram_store: &'a NgramShardFileStore,
    pub modified_row_ids: &'a BTreeSet<u64>,
}

/// Runs standalone Qwen4 chat generation with zero hidden prompt injection.
pub fn generate_qwen4_reply(
    exec: &Qwen4ExecutionContext<'_>,
    user_question: &str,
    settings: GenerationSettings,
) -> Result<InferenceReplyReport, Qwen4NgramCompilerError> {
    let started_at = Instant::now();
    let (raw_wire_prompt, prompt_tokens) = Qwen4PromptEncoder::encode_single_user_prompt(
        exec.tokenizer,
        user_question,
        settings.enable_thinking,
    )?;
    let mut session = Qwen4SessionState::new(exec.config, exec.ngram_store);
    let forward_env = StatefulForwardEnv {
        context: exec.context,
        compiled_graphs: exec.compiled_graphs,
        config: exec.config,
        weights: exec.weights,
        ngram_store: exec.ngram_store,
    };
    let (first_logits, ple_diag) = forward_tokens_stateful(
        &forward_env,
        &prompt_tokens,
        &mut session,
        StatefulForwardOptions {
            ablate_ngram: settings.ablate_ngram,
            capture_ple_diagnostics: true,
        },
    )?;
    let first_candidates = extract_top_candidates(exec.context, exec.tokenizer, &first_logits, 8)?;
    let prompt_telemetry = build_prompt_telemetry(
        exec.tokenizer,
        exec.ngram_store,
        &prompt_tokens,
        exec.modified_row_ids,
        ple_diag
            .as_ref()
            .map_or(&[], |diag| diag.lane_gates_by_token.as_slice()),
    );
    let (generated_ids, stopped_on_eos, decode_tps) =
        greedy_decode_loop(exec, &mut session, &first_logits, settings)?;
    let reply_text = exec
        .tokenizer
        .decode(&generated_ids, true)
        .trim()
        .to_owned();
    Ok(InferenceReplyReport {
        user_question: user_question.to_owned(),
        raw_wire_prompt,
        reply_text,
        generated_token_ids: generated_ids,
        stopped_on_eos,
        prompt_token_count: prompt_tokens.len(),
        decode_tokens_per_second: decode_tps,
        total_elapsed_ms: started_at.elapsed().as_secs_f64() * 1000.0,
        first_token_top_candidates: first_candidates,
        prompt_telemetry,
    })
}

fn greedy_decode_loop(
    exec: &Qwen4ExecutionContext<'_>,
    session: &mut Qwen4SessionState,
    first_logits: &MlxArray,
    settings: GenerationSettings,
) -> Result<(Vec<u32>, bool, f32), Qwen4NgramCompilerError> {
    let mut emitted = Vec::with_capacity(settings.max_new_tokens);
    let mut stopped_on_eos = false;
    let mut next_token = argmax_token_id(exec.context, first_logits)?;
    let decode_started = Instant::now();
    for step_index in 0..settings.max_new_tokens {
        if exec.config.stop_token_ids.contains(&next_token) {
            stopped_on_eos = true;
            break;
        }
        emitted.push(next_token);
        if step_index + 1 >= settings.max_new_tokens {
            break;
        }
        let forward_env = StatefulForwardEnv {
            context: exec.context,
            compiled_graphs: exec.compiled_graphs,
            config: exec.config,
            weights: exec.weights,
            ngram_store: exec.ngram_store,
        };
        let (step_logits, _) = forward_tokens_stateful(
            &forward_env,
            &[next_token],
            session,
            StatefulForwardOptions {
                ablate_ngram: settings.ablate_ngram,
                capture_ple_diagnostics: false,
            },
        )?;
        next_token = argmax_token_id(exec.context, &step_logits)?;
    }
    let decode_secs = decode_started.elapsed().as_secs_f32().max(1e-4);
    let decode_steps = emitted.len().saturating_sub(1) as f32;
    Ok((emitted, stopped_on_eos, decode_steps / decode_secs))
}

fn argmax_token_id(
    context: &MlxBindingsContext,
    logits: &MlxArray,
) -> Result<u32, Qwen4NgramCompilerError> {
    let flat = context.reshape(logits, &[-1])?;
    let max_idx = context.argmax(&flat, false)?;
    Ok(max_idx.item_u32()?)
}

/// Extracts the highest-probability `top_k` vocabulary candidates from `[1, 1, vocab]` Float32 logits.
pub fn extract_top_candidates(
    context: &MlxBindingsContext,
    tokenizer: &TiktokenBpe,
    logits: &MlxArray,
    top_k: usize,
) -> Result<Vec<TokenProbabilityCandidate>, Qwen4NgramCompilerError> {
    let flat_logits = context.reshape(logits, &[-1])?;
    let probs = context.softmax_axis(&flat_logits, -1)?;
    let logit_vals = flat_logits.to_vec_f32()?;
    let prob_vals = probs.to_vec_f32()?;
    let mut indexed: Vec<(usize, f32)> = logit_vals.iter().copied().enumerate().collect();
    indexed.sort_unstable_by(|left, right| right.1.total_cmp(&left.1));
    Ok(indexed
        .into_iter()
        .take(top_k)
        .map(|(tok_idx, logit)| TokenProbabilityCandidate {
            token_id: tok_idx as u32,
            token_text: tokenizer.decode_single_token(tok_idx as u32),
            logit,
            probability: prob_vals[tok_idx],
        })
        .collect())
}

fn build_prompt_telemetry(
    tokenizer: &TiktokenBpe,
    ngram_store: &NgramShardFileStore,
    prompt_tokens: &[u32],
    modified_row_ids: &BTreeSet<u64>,
    lane_gates: &[[f32; 4]],
) -> Vec<PromptTokenTelemetry> {
    let traces = ngram_store
        .hash_tables()
        .trace_sequence(prompt_tokens, ngram_store.geometry());
    traces
        .into_iter()
        .map(|trace| {
            let touched: Vec<u64> = trace
                .head_hits
                .iter()
                .map(|hit| hit.global_row_id)
                .filter(|row_id| modified_row_ids.contains(row_id))
                .collect();
            let gates = lane_gates
                .get(trace.token_position)
                .copied()
                .unwrap_or([0.0; 4]);
            PromptTokenTelemetry {
                position: trace.token_position,
                token_id: trace.token_id,
                token_text: tokenizer.decode_single_token(trace.token_id),
                touched_modified_rows: touched,
                lane_gates: gates,
            }
        })
        .collect()
}
