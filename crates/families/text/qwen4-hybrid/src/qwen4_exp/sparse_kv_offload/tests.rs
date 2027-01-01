use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use engine_core::astro_decoder_state_cache::FullAttentionKeyValueState;
use engine_core::async_storage_io::PosixPreadPool;
use memory_policy::kv_cache_format::AstroDecoderStateCacheKvFormat;
use mlx_bridge::MlxDtype;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::{
    OffloadedSparseKvConfig, OffloadedSparseKvSession, PREFILL_TAIL_WARMUP_WINDOW_TOKENS,
    PrefillTailWarmupTracker,
};
use crate::qwen4_exp::sparse_attention_kernels::{SparseAttentionKernels, SparseBlockSdpaInputs};
use crate::qwen4_exp::sparse_attention_paged_kernels::PagedSparseBlockSdpaInputs;
use crate::qwen4_exp::sparse_attention_proof::{deterministic_proof_bf16, float_arrays_agree};

static SESSION_TEST_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_store_path(label: &str) -> std::path::PathBuf {
    let unique = SESSION_TEST_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "astro_offloaded_sparse_session_{label}_{}_{unique}.pkv",
        std::process::id()
    ))
}

fn test_runtime() -> MlxRuntime {
    let limits = MlxMemoryLimits::new(2 * 1_073_741_824, 256 * 1_048_576).expect("valid limits");
    MlxRuntime::initialize(limits).expect("MLX runtime initializes")
}

#[test]
fn should_track_prefill_tail_warmup_blocks_inside_window_and_order_by_recency() {
    let mut tracker = PrefillTailWarmupTracker::with_default_window();
    assert_eq!(tracker.window_tokens(), PREFILL_TAIL_WARMUP_WINDOW_TOKENS);

    // Tokens before the final 512-token window (0..488 of a 1000-token prompt) are ignored.
    tracker.record_token_selections(0, 100, 1_000, &[1, 2, 3]);
    tracker.record_token_selections(0, 487, 1_000, &[4, 5]);
    assert!(tracker.warmup_blocks_for_layer(0, 10).is_empty());

    // Tokens inside [488..1000) are tracked by their latest selecting token.
    tracker.record_token_selections(0, 488, 1_000, &[10, 20]);
    tracker.record_token_selections(0, 900, 1_000, &[30, 10]);
    tracker.record_token_selections(0, 999, 1_000, &[40]);
    // Out-of-bounds token (>= prompt length) is ignored.
    tracker.record_token_selections(0, 1_000, 1_000, &[99]);

    // Recency order: 40 (pos 999), 30 (pos 900, higher block id), 10 (pos 900), 20 (pos 488).
    assert_eq!(tracker.warmup_blocks_for_layer(0, 10), vec![40, 30, 10, 20]);
    assert_eq!(tracker.warmup_blocks_for_layer(0, 2), vec![40, 30]);
    assert!(tracker.warmup_blocks_for_layer(0, 0).is_empty());
    assert!(tracker.warmup_blocks_for_layer(7, 10).is_empty());
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_full_memory_sparse_sdpa_bit_exact_across_evictions_and_ssd_rehydration() {
    let runtime = test_runtime();
    let kernels = SparseAttentionKernels::declare().expect("kernels declare");
    let store_path = temp_store_path("parity");

    // 16 complete blocks (64 tokens) + 2 tail tokens = 66 prefilled tokens.
    // Pool holds only 6 slots -> forces LRU evictions and real 4 KiB SSD re-hydrations.
    let config = OffloadedSparseKvConfig {
        pool_slot_count: 6,
        sparse_layer_count: 2,
        kv_heads: 2,
        tokens_per_block: 4,
        head_dim: 64,
        dtype: MlxDtype::BFloat16,
        kv_format: AstroDecoderStateCacheKvFormat::Unquantized,
    };
    let mut session = OffloadedSparseKvSession::new(
        &runtime,
        config,
        &store_path,
        Arc::new(PosixPreadPool::new(4)),
    )
    .expect("session");
    let prefill_keys = deterministic_proof_bf16(&runtime, &[1, 2, 66, 64], 0.4).unwrap();
    let prefill_values = deterministic_proof_bf16(&runtime, &[1, 2, 66, 64], 1.1).unwrap();
    let mut full_kv = FullAttentionKeyValueState::empty_with_growth_tokens(128).unwrap();
    full_kv
        .update_and_fetch(&runtime, &prefill_keys, &prefill_values, 0)
        .unwrap();
    let mut reference_kv = FullAttentionKeyValueState::empty_with_growth_tokens(128).unwrap();
    reference_kv
        .update_and_fetch(&runtime, &prefill_keys, &prefill_values, 0)
        .unwrap();

    let offloaded_blocks = session
        .offload_layer_from_full_kv(&runtime, 0, &mut full_kv, &[0, 3, 7, 11])
        .unwrap();
    assert_eq!(offloaded_blocks, 16);
    assert_eq!(full_kv.payload_byte_count(), 0);
    assert_eq!(full_kv.offset_tokens(), 66);
    session.flush_background_writes().unwrap();

    // Step 1: 1-row decode selecting warm blocks [0, 3, 7, 11] -> 0 SSD misses, 0.00e0 diff.
    let step1_misses = run_and_verify_parity_step(
        &runtime,
        &kernels,
        &mut session,
        &mut reference_kv,
        66,
        &[0, 3, 7, 11],
        &[67],
        &[16],
        [2.1, 2.2, 2.3],
    );
    assert_eq!(
        step1_misses.0, 0,
        "warmup blocks must yield 100% hit on step 1"
    );

    // Step 2: 3-row verify straddling block 16->17 selecting cold blocks -> evictions + SSD
    // re-hydration + cross-row deduplication, still 0.00e0 bit-exact.
    let step2_misses = run_and_verify_parity_step(
        &runtime,
        &kernels,
        &mut session,
        &mut reference_kv,
        67,
        &[1, 5, 9, 13, 5, 9, 14, 16, 1, 5, 14, 16],
        &[68, 69, 70],
        &[17, 17, 17],
        [3.1, 3.2, 3.3],
    );
    assert!(
        step2_misses.0 >= 5,
        "cold blocks must hydrate from 4 KiB SSD store"
    );
    assert_eq!(
        step2_misses.1, 6,
        "12 raw selections deduplicate to 6 unique blocks"
    );

    drop(session);
    let _ = std::fs::remove_file(&store_path);
}

#[allow(clippy::too_many_arguments)]
fn run_and_verify_parity_step(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionKernels,
    session: &mut OffloadedSparseKvSession,
    reference_kv: &mut FullAttentionKeyValueState,
    past_tokens: i32,
    kept_flat: &[i32],
    query_ends: &[i32],
    complete_counts: &[i32],
    seeds: [f32; 3],
) -> (usize, usize) {
    let query_count = query_ends.len() as i32;
    let kept_per_row = (kept_flat.len() as i32) / query_count;
    let queries = deterministic_proof_bf16(runtime, &[1, 4, query_count, 64], seeds[0]).unwrap();
    let new_k = deterministic_proof_bf16(runtime, &[1, 2, query_count, 64], seeds[1]).unwrap();
    let new_v = deterministic_proof_bf16(runtime, &[1, 2, query_count, 64], seeds[2]).unwrap();
    reference_kv
        .update_and_fetch(runtime, &new_k, &new_v, past_tokens)
        .unwrap();
    let tail_window = session
        .ingest_new_kv(runtime, 0, past_tokens, &new_k, &new_v)
        .unwrap();
    let kept_blocks = runtime
        .astype(
            &runtime
                .array_from_i32(kept_flat, &[1, query_count, kept_per_row])
                .unwrap(),
            MlxDtype::UInt32,
        )
        .unwrap();
    let ends_arr = runtime.array_from_i32(query_ends, &[query_count]).unwrap();
    let comp_arr = runtime
        .array_from_i32(complete_counts, &[query_count])
        .unwrap();
    let hydrated = session
        .plan_and_hydrate_layer_step(runtime, 0, &kept_blocks, &ends_arr, &comp_arr, &tail_window)
        .unwrap();
    let scale = (64.0_f32).sqrt().recip();
    let paged = kernels
        .sparse_block_sdpa_paged(
            runtime,
            &PagedSparseBlockSdpaInputs {
                queries: &queries,
                key_pool: session.key_pool(),
                value_pool: session.value_pool().unwrap(),
                tail_key_slab: &tail_window.tail_key_slab,
                tail_value_slab: &tail_window.tail_value_slab,
                kept_physical_slots: &hydrated.kept_physical_slots,
                tail_counts: &hydrated.tail_counts,
                tail_offsets: &hydrated.tail_offsets,
                attention_scale: scale,
            },
        )
        .unwrap()
        .unwrap();
    let reference = kernels
        .sparse_block_sdpa(
            runtime,
            &SparseBlockSdpaInputs {
                queries: &queries,
                key_slab: reference_kv.keys_state().unwrap(),
                value_slab: reference_kv.values_state().unwrap(),
                kept_blocks: &kept_blocks,
                query_ends: &ends_arr,
                complete_counts: &comp_arr,
                compress_ratio: 4,
                attention_scale: scale,
            },
        )
        .unwrap()
        .unwrap();
    let paged_f32 = runtime.astype(&paged, MlxDtype::Float32).unwrap();
    let ref_f32 = runtime.astype(&reference, MlxDtype::Float32).unwrap();
    runtime.evaluate_arrays(&[&paged_f32, &ref_f32]).unwrap();
    assert!(float_arrays_agree(&paged_f32, &ref_f32, 0.0).unwrap());
    (hydrated.miss_count, hydrated.deduplicated_selection_count)
}

#[test]
#[file_serial]
fn should_remove_ephemeral_paged_store_file_when_session_drops() {
    let runtime = test_runtime();
    let store_path = temp_store_path("ephemeral_drop");
    let config = OffloadedSparseKvConfig {
        pool_slot_count: 4,
        sparse_layer_count: 1,
        kv_heads: 2,
        tokens_per_block: 4,
        head_dim: 64,
        dtype: MlxDtype::BFloat16,
        kv_format: AstroDecoderStateCacheKvFormat::Unquantized,
    };
    let session = OffloadedSparseKvSession::new(
        &runtime,
        config,
        &store_path,
        Arc::new(PosixPreadPool::new(2)),
    )
    .unwrap()
    .with_remove_store_file_on_drop(true);
    assert!(store_path.exists());
    drop(session);
    assert!(
        !store_path.exists(),
        "ephemeral PagedKvStore file should be unlinked when session drops"
    );
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_rewind_offloaded_sparse_kv_tail_bit_exact_after_drafted_rejection() {
    let runtime = test_runtime();
    let kernels = SparseAttentionKernels::declare().unwrap();
    let store_path = temp_store_path("drafted_rewind");
    let config = OffloadedSparseKvConfig {
        pool_slot_count: 8,
        sparse_layer_count: 1,
        kv_heads: 2,
        tokens_per_block: 4,
        head_dim: 64,
        dtype: MlxDtype::BFloat16,
        kv_format: AstroDecoderStateCacheKvFormat::Unquantized,
    };
    let mut session = OffloadedSparseKvSession::new(
        &runtime,
        config,
        &store_path,
        Arc::new(PosixPreadPool::new(2)),
    )
    .unwrap()
    .with_remove_store_file_on_drop(true);
    // Negative case: negative kept token count is rejected.
    assert!(session.rewind_to_kept_tokens(&runtime, -1).is_err());

    let prefill_k = deterministic_proof_bf16(&runtime, &[1, 2, 66, 64], 0.5).unwrap();
    let prefill_v = deterministic_proof_bf16(&runtime, &[1, 2, 66, 64], 1.2).unwrap();
    let mut full_kv = FullAttentionKeyValueState::empty_with_growth_tokens(128).unwrap();
    full_kv
        .update_and_fetch(&runtime, &prefill_k, &prefill_v, 0)
        .unwrap();
    let mut ref_kv = FullAttentionKeyValueState::empty_with_growth_tokens(128).unwrap();
    ref_kv
        .update_and_fetch(&runtime, &prefill_k, &prefill_v, 0)
        .unwrap();

    session
        .offload_layer_from_full_kv(&runtime, 0, &mut full_kv, &[0, 4])
        .unwrap();
    session.flush_background_writes().unwrap();

    // Negative cases: negative rewind target and rewinding onto a non-block
    // boundary without a retained drafted tail window both return InvalidInput.
    assert!(session.rewind_to_kept_tokens(&runtime, -1).is_err());
    assert!(session.rewind_to_kept_tokens(&runtime, 65).is_err());

    // Forward 4 drafted tokens at offset 66..70 (crosses block 16 boundary at 68),
    // then reject the trailing 3 rows back to 67 (1 kept row, tail len = 3).
    let draft_k = deterministic_proof_bf16(&runtime, &[1, 2, 4, 64], 2.4).unwrap();
    let draft_v = deterministic_proof_bf16(&runtime, &[1, 2, 4, 64], 2.9).unwrap();
    let _ = session
        .ingest_new_kv_for_step(&runtime, 0, 66, &draft_k, &draft_v, true)
        .unwrap();
    session.rewind_to_kept_tokens(&runtime, 67).unwrap();

    // Advance reference KV by only the single kept drafted row (position 66).
    let kept_k = runtime
        .slice(&draft_k, &[0, 0, 0, 0], &[1, 2, 1, 64], &[1, 1, 1, 1])
        .unwrap();
    let kept_v = runtime
        .slice(&draft_v, &[0, 0, 0, 0], &[1, 2, 1, 64], &[1, 1, 1, 1])
        .unwrap();
    ref_kv
        .update_and_fetch(&runtime, &kept_k, &kept_v, 66)
        .unwrap();

    // Subsequent real decode token at offset 67..68 completes block 16 with real
    // data and must match full-memory sparse SDPA bit for bit.
    run_and_verify_parity_step(
        &runtime,
        &kernels,
        &mut session,
        &mut ref_kv,
        67,
        &[0, 4, 8, 12],
        &[68],
        &[17],
        [4.1, 4.2, 4.3],
    );
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_bypass_lookahead_at_zero_and_match_full_memory_with_lookahead_ring() {
    let runtime = test_runtime();
    let kernels = SparseAttentionKernels::declare().unwrap();
    let store_path = temp_store_path("lookahead_ring");
    let config = OffloadedSparseKvConfig {
        pool_slot_count: 12,
        sparse_layer_count: 3,
        kv_heads: 2,
        tokens_per_block: 4,
        head_dim: 64,
        dtype: MlxDtype::BFloat16,
        kv_format: AstroDecoderStateCacheKvFormat::Unquantized,
    };
    let mut session = OffloadedSparseKvSession::new(
        &runtime,
        config,
        &store_path,
        Arc::new(PosixPreadPool::new(2)),
    )
    .unwrap()
    .with_remove_store_file_on_drop(true);
    // Zero-overhead bypass when lookahead_layers == 0.
    assert_eq!(session.lookahead_layers(), 0);
    assert_eq!(
        session
            .issue_lookahead_layer_if_enabled(2, &[&[0, 1]], &[])
            .unwrap(),
        0
    );

    // Enable lookahead_layers = 2 and verify target layer 2 matches full memory bit-exact.
    let mut session = session.with_lookahead_layers(2);
    assert_eq!(session.lookahead_layers(), 2);
    let prefill_k = deterministic_proof_bf16(&runtime, &[1, 2, 64, 64], 0.7).unwrap();
    let prefill_v = deterministic_proof_bf16(&runtime, &[1, 2, 64, 64], 1.5).unwrap();
    let mut full_kv = FullAttentionKeyValueState::empty_with_growth_tokens(128).unwrap();
    full_kv
        .update_and_fetch(&runtime, &prefill_k, &prefill_v, 0)
        .unwrap();
    let mut ref_kv = FullAttentionKeyValueState::empty_with_growth_tokens(128).unwrap();
    ref_kv
        .update_and_fetch(&runtime, &prefill_k, &prefill_v, 0)
        .unwrap();
    session
        .offload_layer_from_full_kv(&runtime, 2, &mut full_kv, &[])
        .unwrap();
    session.flush_background_writes().unwrap();

    let dispatched = session
        .issue_lookahead_layer_if_enabled(2, &[&[1, 5, 9, 13]], &[])
        .unwrap();
    assert_eq!(dispatched, 4);

    let queries = deterministic_proof_bf16(&runtime, &[1, 4, 1, 64], 5.1).unwrap();
    let new_k = deterministic_proof_bf16(&runtime, &[1, 2, 1, 64], 5.2).unwrap();
    let new_v = deterministic_proof_bf16(&runtime, &[1, 2, 1, 64], 5.3).unwrap();
    ref_kv
        .update_and_fetch(&runtime, &new_k, &new_v, 64)
        .unwrap();
    let tail_window = session
        .ingest_new_kv(&runtime, 2, 64, &new_k, &new_v)
        .unwrap();
    let kept_blocks = runtime
        .astype(
            &runtime.array_from_i32(&[1, 5, 9, 13], &[1, 1, 4]).unwrap(),
            MlxDtype::UInt32,
        )
        .unwrap();
    let ends_arr = runtime.array_from_i32(&[65], &[1]).unwrap();
    let comp_arr = runtime.array_from_i32(&[16], &[1]).unwrap();
    let hydrated = session
        .plan_or_finish_lookahead_layer_step(
            &runtime,
            2,
            &kept_blocks,
            &ends_arr,
            &comp_arr,
            &tail_window,
        )
        .unwrap();
    assert_eq!(hydrated.miss_count, 4);

    let scale = (64.0_f32).sqrt().recip();
    let paged = kernels
        .sparse_block_sdpa_paged(
            &runtime,
            &PagedSparseBlockSdpaInputs {
                queries: &queries,
                key_pool: session.key_pool(),
                value_pool: session.value_pool().unwrap(),
                tail_key_slab: &tail_window.tail_key_slab,
                tail_value_slab: &tail_window.tail_value_slab,
                kept_physical_slots: &hydrated.kept_physical_slots,
                tail_counts: &hydrated.tail_counts,
                tail_offsets: &hydrated.tail_offsets,
                attention_scale: scale,
            },
        )
        .unwrap()
        .unwrap();
    let reference = kernels
        .sparse_block_sdpa(
            &runtime,
            &SparseBlockSdpaInputs {
                queries: &queries,
                key_slab: ref_kv.keys_state().unwrap(),
                value_slab: ref_kv.values_state().unwrap(),
                kept_blocks: &kept_blocks,
                query_ends: &ends_arr,
                complete_counts: &comp_arr,
                compress_ratio: 4,
                attention_scale: scale,
            },
        )
        .unwrap()
        .unwrap();
    let paged_f32 = runtime.astype(&paged, MlxDtype::Float32).unwrap();
    let ref_f32 = runtime.astype(&reference, MlxDtype::Float32).unwrap();
    runtime.evaluate_arrays(&[&paged_f32, &ref_f32]).unwrap();
    assert!(float_arrays_agree(&paged_f32, &ref_f32, 0.0).unwrap());
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_offload_and_hydrate_quantized_k8v5_asymmetric_blocks_bit_exact() {
    use crate::qwen3_5_core::model_math::quantized_kv_attention::QuantizedKvAttentionKernels;
    use crate::qwen4_exp::sparse_attention_quantized_kernels::{
        QuantizedPagedSparseBlockSdpaInputs, QuantizedSparseAttentionKernels,
        QuantizedSparseBlockSdpaInputs,
    };

    let runtime = test_runtime();
    let quant_kernels = QuantizedKvAttentionKernels::declare().unwrap();
    let sparse_quant = QuantizedSparseAttentionKernels::declare().unwrap();
    let kv_format = AstroDecoderStateCacheKvFormat::K8V5;
    let store_path = temp_store_path("quantized_k8v5_parity");
    let config = OffloadedSparseKvConfig {
        pool_slot_count: 4,
        sparse_layer_count: 1,
        kv_heads: 2,
        tokens_per_block: 4,
        head_dim: 64,
        dtype: MlxDtype::UInt8,
        kv_format,
    };
    let mut session = OffloadedSparseKvSession::new(
        &runtime,
        config,
        &store_path,
        Arc::new(PosixPreadPool::new(2)),
    )
    .unwrap()
    .with_remove_store_file_on_drop(true);
    assert_eq!(
        session.paged_store().header().kv_format_id,
        kv_format.metal_format_id() as u32
    );

    let prefill_k = deterministic_proof_bf16(&runtime, &[1, 2, 34, 64], 0.3).unwrap();
    let prefill_v = deterministic_proof_bf16(&runtime, &[1, 2, 34, 64], 0.9).unwrap();
    let packed_k = quant_kernels
        .quantize_pack(&runtime, &prefill_k, kv_format, false)
        .unwrap();
    let packed_v = quant_kernels
        .quantize_pack(&runtime, &prefill_v, kv_format, true)
        .unwrap();
    let mut full_kv = FullAttentionKeyValueState::empty_with_growth_tokens(64).unwrap();
    full_kv
        .update_and_fetch(&runtime, &packed_k, &packed_v, 0)
        .unwrap();
    let mut ref_kv = FullAttentionKeyValueState::empty_with_growth_tokens(64).unwrap();
    ref_kv
        .update_and_fetch(&runtime, &packed_k, &packed_v, 0)
        .unwrap();
    assert_eq!(
        session
            .offload_layer_from_full_kv(&runtime, 0, &mut full_kv, &[0, 2])
            .unwrap(),
        8
    );
    session.flush_background_writes().unwrap();

    let step_k = deterministic_proof_bf16(&runtime, &[1, 2, 1, 64], 1.7).unwrap();
    let step_v = deterministic_proof_bf16(&runtime, &[1, 2, 1, 64], 2.1).unwrap();
    let packed_step_k = quant_kernels
        .quantize_pack(&runtime, &step_k, kv_format, false)
        .unwrap();
    let packed_step_v = quant_kernels
        .quantize_pack(&runtime, &step_v, kv_format, true)
        .unwrap();
    let tail_window = session
        .ingest_new_kv(&runtime, 0, 34, &packed_step_k, &packed_step_v)
        .unwrap();
    ref_kv
        .update_and_fetch(&runtime, &packed_step_k, &packed_step_v, 34)
        .unwrap();

    let queries = deterministic_proof_bf16(&runtime, &[1, 4, 1, 64], 3.3).unwrap();
    let kept_blocks = runtime.array_from_i32(&[0, 3, 5, 7], &[1, 1, 4]).unwrap();
    let ends_arr = runtime.array_from_i32(&[35], &[1]).unwrap();
    let comp_arr = runtime.array_from_i32(&[8], &[1]).unwrap();
    let hydrated = session
        .plan_and_hydrate_layer_step(
            &runtime,
            0,
            &kept_blocks,
            &ends_arr,
            &comp_arr,
            &tail_window,
        )
        .unwrap();
    assert_eq!(hydrated.miss_count, 3);

    let scale = (64.0_f32).sqrt().recip();
    let paged = sparse_quant
        .attend_paged(
            &runtime,
            &quant_kernels,
            &QuantizedPagedSparseBlockSdpaInputs {
                queries: &queries,
                key_pool: session.key_pool(),
                value_pool: session.value_pool().unwrap(),
                tail_key_slab: &tail_window.tail_key_slab,
                tail_value_slab: &tail_window.tail_value_slab,
                kept_physical_slots: &hydrated.kept_physical_slots,
                tail_counts: &hydrated.tail_counts,
                tail_offsets: &hydrated.tail_offsets,
                attention_scale: scale,
                compress_ratio: 4,
                kv_format,
            },
        )
        .unwrap();
    let reference = sparse_quant
        .attend_contiguous(
            &runtime,
            &quant_kernels,
            &QuantizedSparseBlockSdpaInputs {
                queries: &queries,
                key_slab: ref_kv.keys_state().unwrap(),
                value_slab: ref_kv.values_state().unwrap(),
                kept_blocks: &kept_blocks,
                query_ends: &ends_arr,
                complete_counts: &comp_arr,
                compress_ratio: 4,
                attention_scale: scale,
                kv_format,
            },
        )
        .unwrap();
    let paged_f32 = runtime.astype(&paged, MlxDtype::Float32).unwrap();
    let ref_f32 = runtime.astype(&reference, MlxDtype::Float32).unwrap();
    runtime.evaluate_arrays(&[&paged_f32, &ref_f32]).unwrap();
    assert!(float_arrays_agree(&paged_f32, &ref_f32, 0.0).unwrap());
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_single_chunk_extraction_bit_exact_when_streaming_offload_across_multiple_chunks() {
    let runtime = test_runtime();
    let store_path = temp_store_path("chunked_offload_parity");
    let config = OffloadedSparseKvConfig {
        pool_slot_count: 8,
        sparse_layer_count: 1,
        kv_heads: 2,
        tokens_per_block: 4,
        head_dim: 64,
        dtype: MlxDtype::BFloat16,
        kv_format: AstroDecoderStateCacheKvFormat::Unquantized,
    };
    let mut session = OffloadedSparseKvSession::new(
        &runtime,
        config,
        &store_path,
        Arc::new(PosixPreadPool::new(2)),
    )
    .expect("session");
    // 16 blocks (64 tokens) written in chunks of 5 blocks -> chunks [5, 5, 5, 1]
    // exercise multi-chunk boundary + partial final chunk + buffer-cache clears.
    let keys = deterministic_proof_bf16(&runtime, &[1, 2, 64, 64], 0.3).unwrap();
    let values = deterministic_proof_bf16(&runtime, &[1, 2, 64, 64], 1.7).unwrap();
    let expected_payloads = super::block_packing::extract_contiguous_block_payloads(
        &runtime, &keys, &values, 16, config,
    )
    .unwrap();

    // Boundary: zero complete blocks is a no-op.
    super::block_packing::write_full_kv_blocks_with_chunk_size(
        &runtime,
        &mut session.paged_store,
        0,
        &keys,
        &values,
        0,
        config,
        5,
    )
    .unwrap();
    assert_eq!(session.paged_store.stored_block_count(), 0);

    super::block_packing::write_full_kv_blocks_with_chunk_size(
        &runtime,
        &mut session.paged_store,
        0,
        &keys,
        &values,
        16,
        config,
        5,
    )
    .unwrap();
    assert_eq!(session.paged_store.stored_block_count(), 16);

    let fetches: Vec<_> = (0..16_u32)
        .map(
            |block_id| engine_core::astro_decoder_state_cache::sparse_kv_pool::ColdBlockFetch {
                block_key:
                    engine_core::astro_decoder_state_cache::sparse_kv_pool::SparseKvBlockKey {
                        request_generation: 1,
                        layer_index: 0,
                        block_id,
                    },
                physical_slot_id: block_id,
            },
        )
        .collect();
    let reader = PosixPreadPool::new(2);
    let pending = session.paged_store.issue_reads(&reader, &fetches).unwrap();
    let completed = session.paged_store.finish_reads(&reader, pending).unwrap();
    for (block_index, actual_slice) in completed.payload_slices().iter().enumerate() {
        assert_eq!(*actual_slice, expected_payloads[block_index].as_slice());
    }

    drop(session);
    let _ = std::fs::remove_file(&store_path);
}
