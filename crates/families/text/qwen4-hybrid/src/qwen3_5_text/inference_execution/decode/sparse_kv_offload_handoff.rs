//! Prefill-to-decode sparse `astro_decoder_state_cache` offload handoff and
//! prefill-tail warm-up activation for Qwen 4 / Flash-Next (issue #3102).
//!
//! Uses `memory_policy::ledger::plan_sparse_kv_offload_budget` so short and
//! moderate prompts remain in zero-overhead `FullRetention`, while long
//! contexts that would displace `astro_expert_cache` or exceed resident
//! headroom transition into a bounded global `OffloadedSparseKvSession`,
//! release full-history KV slabs immediately, and return the reclaimed bytes
//! to `MemoryGovernor` before decode expert seating runs.

use std::path::PathBuf;
use std::sync::Arc;

use crate::Qwen4ExpModelBaseExt as _;
use std::sync::atomic::{AtomicU64, Ordering};

use engine_core::async_storage_io::PosixPreadPool;
use ipc_protocol::RequestId;
use memory_policy::kv_cache_format::AstroDecoderStateCacheKvFormat;
use memory_policy::ledger::{
    LedgerAccounts, SparseKvOffloadBudgetInputs, SparseKvOffloadGeometry, SparseKvRetentionMode,
    plan_sparse_kv_offload_budget,
};
use text_generation::RequestDecoderStateStack;

use crate::qwen3_5_text::model::Qwen3_5Model;
use crate::qwen4_exp::sparse_kv_offload::SparseKvOffloadSessionOptions;

use crate::qwen3_5_text::inference_execution::engine_request::Qwen3_5EngineRequest;

/// Minimum projected unified-memory savings (`512 MiB`) required before
/// offloading sparse KV blocks to SSD. Below this threshold (for example,
/// 5K-token prompts occupying ~100–125 MiB of KV), per-layer host slot
/// planning costs more than the tiny `astro_expert_cache` gain.
pub(in crate::qwen3_5_text::inference_execution) const MINIMUM_SPARSE_KV_OFFLOAD_SAVINGS_BYTES:
    u64 = 512 * 1_024 * 1_024;
/// Target unified-memory budget (`128 MiB`) for the bounded global sparse KV
/// pool when a streamed model offloads cold KV blocks to preserve
/// `astro_expert_cache` capacity (`~16,384` 8 KiB blocks across sparse layers).
const TARGET_OFFLOADED_SPARSE_KV_POOL_BYTES: u64 = 128 * 1_024 * 1_024;
const SPARSE_KV_OFFLOAD_READER_THREADS: usize = 4;
const BF16_ELEMENT_BYTES: u64 = 2;
/// Lookahead depth for current Qwen 4 / Flash-Next checkpoints (`0` = bypass).
const DEFAULT_QWEN4_LOOKAHEAD_LAYERS: u8 = 0;

static EPHEMERAL_OFFLOAD_FILE_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// Pure offload decision returned by [`decide_qwen4_sparse_kv_offload`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::qwen3_5_text::inference_execution) struct SparseKvOffloadDecision {
    pub(in crate::qwen3_5_text::inference_execution) pool_slot_count: usize,
    pub(in crate::qwen3_5_text::inference_execution) pool_bytes: u64,
    pub(in crate::qwen3_5_text::inference_execution) projected_saved_bytes: u64,
    pub(in crate::qwen3_5_text::inference_execution) preserved_expert_cache_bytes: u64,
    pub(in crate::qwen3_5_text::inference_execution) lookahead_layers: u8,
}

/// Static model and memory-ledger inputs for deciding whether a prompt should
/// transition into an offloaded sparse KV pool at decode handoff.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::qwen3_5_text::inference_execution) struct SparseKvOffloadPlanInputs {
    pub(in crate::qwen3_5_text::inference_execution) prompt_token_count: u64,
    pub(in crate::qwen3_5_text::inference_execution) sparse_attention_budget: u32,
    pub(in crate::qwen3_5_text::inference_execution) sparse_layer_count: u32,
    pub(in crate::qwen3_5_text::inference_execution) kv_heads: u32,
    pub(in crate::qwen3_5_text::inference_execution) head_dim: u32,
    pub(in crate::qwen3_5_text::inference_execution) compress_ratio: u32,
    pub(in crate::qwen3_5_text::inference_execution) limit_bytes: u64,
    pub(in crate::qwen3_5_text::inference_execution) reply_accounts: LedgerAccounts,
    pub(in crate::qwen3_5_text::inference_execution) streamable_weight_bytes: u64,
    pub(in crate::qwen3_5_text::inference_execution) lookahead_layers: u8,
    pub(in crate::qwen3_5_text::inference_execution) kv_format: AstroDecoderStateCacheKvFormat,
}

/// Evaluates whether a Qwen 4 prompt should offload sparse KV blocks after
/// prefill, returning `None` when full retention fits or savings are below
/// [`MINIMUM_SPARSE_KV_OFFLOAD_SAVINGS_BYTES`].
#[must_use]
pub(in crate::qwen3_5_text::inference_execution) fn decide_qwen4_sparse_kv_offload(
    inputs: SparseKvOffloadPlanInputs,
) -> Option<SparseKvOffloadDecision> {
    let geometry = build_sparse_kv_offload_geometry(inputs)?;
    let non_sparse_committed_bytes = non_sparse_committed_reply_bytes(inputs.reply_accounts);
    let total_headroom_bytes = inputs
        .limit_bytes
        .saturating_sub(non_sparse_committed_bytes);
    let required_floor_bytes = geometry.minimum_offloaded_bytes();
    if total_headroom_bytes < required_floor_bytes {
        return None;
    }
    let desired_sparse_pool_bytes = required_floor_bytes
        .saturating_mul(2)
        .max(TARGET_OFFLOADED_SPARSE_KV_POOL_BYTES)
        .min(total_headroom_bytes);
    let streamed_expert_floor_bytes =
        total_headroom_bytes.saturating_sub(desired_sparse_pool_bytes);
    let expert_cache_floor_bytes = inputs
        .streamable_weight_bytes
        .min(streamed_expert_floor_bytes);
    let retention = plan_sparse_kv_offload_budget(SparseKvOffloadBudgetInputs {
        limit_bytes: inputs.limit_bytes,
        non_sparse_committed_bytes,
        streamable_weight_bytes: inputs.streamable_weight_bytes,
        expert_cache_floor_bytes,
        maximum_offloaded_pool_bytes: Some(desired_sparse_pool_bytes),
        geometry,
    })
    .ok()?;
    match retention {
        SparseKvRetentionMode::FullRetention { .. } => None,
        SparseKvRetentionMode::OffloadedGlobalPool {
            pool_slot_count,
            pool_bytes,
            projected_saved_bytes,
            preserved_expert_cache_bytes,
            ..
        } if projected_saved_bytes >= MINIMUM_SPARSE_KV_OFFLOAD_SAVINGS_BYTES => {
            Some(SparseKvOffloadDecision {
                pool_slot_count: pool_slot_count as usize,
                pool_bytes,
                projected_saved_bytes,
                preserved_expert_cache_bytes,
                lookahead_layers: inputs.lookahead_layers,
            })
        }
        SparseKvRetentionMode::OffloadedGlobalPool { .. } => None,
    }
}

fn build_sparse_kv_offload_geometry(
    inputs: SparseKvOffloadPlanInputs,
) -> Option<SparseKvOffloadGeometry> {
    if inputs.sparse_layer_count == 0
        || inputs.compress_ratio == 0
        || inputs.kv_heads == 0
        || inputs.head_dim == 0
        || inputs.prompt_token_count <= u64::from(inputs.sparse_attention_budget)
    {
        return None;
    }
    let blocks_per_layer = inputs.prompt_token_count / u64::from(inputs.compress_ratio);
    let projected_total_blocks =
        blocks_per_layer.saturating_mul(u64::from(inputs.sparse_layer_count));
    if projected_total_blocks == 0 {
        return None;
    }
    let per_head_kv_bytes = inputs.kv_format.kv_bytes_per_token(
        1,
        1,
        inputs.head_dim as usize,
        BF16_ELEMENT_BYTES as usize,
    )?;
    let block_payload_bytes = u64::from(inputs.kv_heads)
        .saturating_mul(u64::from(inputs.compress_ratio))
        .saturating_mul(per_head_kv_bytes);
    let pinned_tail_and_sink_bytes =
        block_payload_bytes.saturating_mul(u64::from(inputs.sparse_layer_count));
    let selected_blocks_per_row = (inputs.sparse_attention_budget / inputs.compress_ratio).max(1);
    let worst_case_in_flight_working_set_blocks = selected_blocks_per_row
        .saturating_mul(u32::from(inputs.lookahead_layers).saturating_add(1));
    Some(SparseKvOffloadGeometry {
        sparse_layer_count: inputs.sparse_layer_count,
        block_payload_bytes,
        projected_total_blocks,
        worst_case_in_flight_working_set_blocks,
        pinned_tail_and_sink_bytes,
    })
}

fn non_sparse_committed_reply_bytes(accounts: LedgerAccounts) -> u64 {
    accounts
        .core_weight_bytes
        .saturating_add(accounts.context_bytes)
        .saturating_add(accounts.mlx_working_buffer_bytes)
        .saturating_add(accounts.mlx_buffer_cache_bytes)
        .saturating_add(accounts.system_wired_reserve_bytes)
        .saturating_add(accounts.stream_slot_bytes)
        .saturating_add(accounts.lease_bytes)
        .saturating_add(accounts.margin_bytes)
}

/// Enables prefill-tail Top-k warm-up tracking at request start only when the
/// prompt is projected to transition into `OffloadedSparseKvSession` after
/// prefill, leaving non-offloaded prompts with zero tracking overhead.
pub(in crate::qwen3_5_text::inference_execution) fn maybe_enable_qwen4_prefill_tail_warmup_tracking(
    model: &Qwen3_5Model,
    request_decoder_state: &mut RequestDecoderStateStack,
    prompt_token_count: usize,
) {
    if plan_offload_for_model(model, prompt_token_count as u64).is_none() {
        return;
    }
    let Ok(prompt_tokens_u32) = u32::try_from(prompt_token_count) else {
        return;
    };
    if let Err(warmup_error) = model
        .flash_next()
        .enable_qwen4_prefill_tail_warmup_tracking(request_decoder_state, prompt_tokens_u32)
    {
        tracing::warn!(
            error = %warmup_error,
            prompt_token_count,
            "skipped Qwen4 prefill-tail warm-up tracking; full KV retention remains active"
        );
    }
}

/// Transitions a prefilled Qwen 4 request into `OffloadedSparseKvSession` when
/// the memory ledger projects significant unified-memory savings, releases the
/// full-history KV slabs immediately, and settles the reduced context bytes
/// into `MemoryGovernor` so `astro_expert_cache` receives the reclaimed room.
pub(in crate::qwen3_5_text::inference_execution) fn maybe_offload_qwen4_sparse_kv_after_prefill(
    request_id: RequestId,
    model: &Qwen3_5Model,
    active_request: &mut Qwen3_5EngineRequest,
) {
    let prompt_token_count = active_request.input_token_ids.len() as u64;
    let Some(decision) = plan_offload_for_model(model, prompt_token_count) else {
        return;
    };
    let store_path = ephemeral_paged_kv_store_path(request_id);
    let pread_pool = Arc::new(PosixPreadPool::new(SPARSE_KV_OFFLOAD_READER_THREADS));
    let options = SparseKvOffloadSessionOptions {
        remove_store_file_on_drop: true,
        lookahead_layers: decision.lookahead_layers,
    };
    // Lease room for the bounded pool slabs and flush `mlx_buffer_cache` before
    // allocating them alongside full-history slabs (#3604).
    let _ = model.govern_sparse_kv_offload_workspace(decision.pool_bytes);
    let offload_result = model
        .flash_next()
        .offload_qwen4_sparse_kv_after_prefill_with_options(
            &mut active_request.request_decoder_state,
            decision.pool_slot_count,
            &store_path,
            pread_pool,
            true,
            options,
        );
    model.govern_sparse_kv_offload_workspace_end();
    match offload_result {
        Ok(summary) => {
            // Release freed full-history KV slabs from `mlx_buffer_cache`
            // before seating experts into the newly reclaimed room.
            let _ = model
                .runtime
                .synchronize_gpu_stream_and_clear_mlx_buffer_cache();
            let settled_context_bytes = active_request
                .request_decoder_state
                .payload_byte_count()
                .saturating_add(model.retained_idle_context_bytes());
            model.govern_settle_context_bytes(settled_context_bytes);
            tracing::info!(
                request_id = request_id.value(),
                prompt_token_count,
                offloaded_layer_count = summary.offloaded_layer_count,
                total_offloaded_blocks = summary.total_offloaded_blocks,
                seeded_warmup_blocks = summary.seeded_warmup_blocks,
                pool_slot_count = decision.pool_slot_count,
                full_kv_bytes_before = summary.full_kv_bytes_before,
                offloaded_pool_bytes_after = summary.offloaded_pool_bytes_after,
                settled_context_bytes,
                projected_saved_bytes = decision.projected_saved_bytes,
                preserved_expert_cache_bytes = decision.preserved_expert_cache_bytes,
                "offloaded Qwen4 sparse astro_decoder_state_cache after prefill and reclaimed memory for decode"
            );
        }
        Err(offload_error) => {
            let _ = std::fs::remove_file(&store_path);
            tracing::warn!(
                request_id = request_id.value(),
                error = %offload_error,
                prompt_token_count,
                "continued decode with full sparse astro_decoder_state_cache retention after offload failed"
            );
        }
    }
}

fn plan_offload_for_model(
    model: &Qwen3_5Model,
    prompt_token_count: u64,
) -> Option<SparseKvOffloadDecision> {
    let architecture = model.config.qwen4_exp_architecture()?;
    crate::qwen4_exp::accelerators::FlashNextModelAcceleratorsExt::sparse_attention_kernels(
        &model.base,
    )?;
    let (limit_bytes, reply_accounts, streamable_weight_bytes) =
        model.sparse_kv_offload_ledger_snapshot()?;
    let sparse_layer_count = (0..model.config.layer_count() as usize)
        .filter(|&layer_index| model.config.decoder_layer_is_full_attention(layer_index))
        .count() as u32;
    decide_qwen4_sparse_kv_offload(SparseKvOffloadPlanInputs {
        prompt_token_count,
        sparse_attention_budget: architecture.indexer_token_budget,
        sparse_layer_count,
        kv_heads: model.config.key_value_head_count(),
        head_dim: model.config.head_dimension(),
        compress_ratio: architecture.indexer_compress_ratio,
        limit_bytes,
        reply_accounts,
        streamable_weight_bytes,
        lookahead_layers: DEFAULT_QWEN4_LOOKAHEAD_LAYERS,
        kv_format: model.active_kv_cache_format(),
    })
}

fn ephemeral_paged_kv_store_path(request_id: RequestId) -> PathBuf {
    let sequence = EPHEMERAL_OFFLOAD_FILE_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "astronomical-sparse-kv-{}-req{}-{sequence}.pkv",
        std::process::id(),
        request_id.value(),
    ))
}

#[cfg(test)]
#[path = "sparse_kv_offload_handoff_tests.rs"]
mod sparse_kv_offload_handoff_tests;
