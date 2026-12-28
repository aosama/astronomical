use memory_policy::kv_cache_format::AstroDecoderStateCacheKvFormat;
use memory_policy::ledger::LedgerAccounts;

use super::{
    MINIMUM_SPARSE_KV_OFFLOAD_SAVINGS_BYTES, SparseKvOffloadPlanInputs,
    decide_qwen4_sparse_kv_offload,
};

const BYTES_PER_GB: u64 = 1_073_741_824;

fn flash_next_streamed_inputs(prompt_token_count: u64, limit_gb: u64) -> SparseKvOffloadPlanInputs {
    SparseKvOffloadPlanInputs {
        prompt_token_count,
        sparse_attention_budget: 2_048,
        sparse_layer_count: 12,
        kv_heads: 2,
        head_dim: 256,
        compress_ratio: 4,
        limit_bytes: limit_gb * BYTES_PER_GB,
        reply_accounts: LedgerAccounts {
            limit_bytes: limit_gb * BYTES_PER_GB,
            core_weight_bytes: 5 * BYTES_PER_GB,
            context_bytes: 0,
            mlx_working_buffer_bytes: 128 * 1_024 * 1_024,
            mlx_working_buffers_are_measured: true,
            mlx_buffer_cache_bytes: 128 * 1_024 * 1_024,
            system_wired_reserve_bytes: 0,
            stream_slot_bytes: 256 * 1_024 * 1_024,
            lease_bytes: 0,
            margin_bytes: 512 * 1_024 * 1_024,
            kept_weight_capacity_bytes: 26 * BYTES_PER_GB,
            unassigned_bytes: 0,
            shortfall_bytes: 0,
        },
        streamable_weight_bytes: 64 * BYTES_PER_GB,
        lookahead_layers: 0,
        kv_format: AstroDecoderStateCacheKvFormat::Unquantized,
    }
}

#[test]
fn should_keep_full_retention_for_short_and_moderate_prompts_below_savings_floor() {
    // Negative case: below sparse attention budget -> never offloads.
    assert_eq!(
        decide_qwen4_sparse_kv_offload(flash_next_streamed_inputs(2_048, 32)),
        None
    );
    // Negative case: 5K prompt (~123 MiB full astro_decoder_state_cache) stays
    // in full retention because projected savings are below the 512 MiB floor.
    assert_eq!(
        decide_qwen4_sparse_kv_offload(flash_next_streamed_inputs(5_007, 32)),
        None
    );
    // Negative case: zero geometry inputs are safely rejected.
    let mut zero_layers = flash_next_streamed_inputs(65_536, 32);
    zero_layers.sparse_layer_count = 0;
    assert_eq!(decide_qwen4_sparse_kv_offload(zero_layers), None);
    // Negative/edge case: exhausted limit headroom below working-set floor returns None cleanly.
    let mut exhausted_headroom = flash_next_streamed_inputs(65_536, 32);
    exhausted_headroom.reply_accounts.core_weight_bytes = 32 * BYTES_PER_GB;
    assert_eq!(decide_qwen4_sparse_kv_offload(exhausted_headroom), None);
}

#[test]
fn should_keep_full_retention_on_resident_model_with_abundant_headroom() {
    // Resident 35B model (20 GB total weights, 32 GB limit -> ~10 GB free headroom):
    // 32K prompt (~640 MiB full astro_decoder_state_cache across 10 layers) fits
    // without displacing `astro_expert_cache`.
    let resident_32k = SparseKvOffloadPlanInputs {
        prompt_token_count: 32_768,
        sparse_attention_budget: 2_048,
        sparse_layer_count: 10,
        kv_heads: 2,
        head_dim: 256,
        compress_ratio: 4,
        limit_bytes: 32 * BYTES_PER_GB,
        reply_accounts: LedgerAccounts {
            limit_bytes: 32 * BYTES_PER_GB,
            core_weight_bytes: 3 * BYTES_PER_GB,
            context_bytes: 0,
            mlx_working_buffer_bytes: 128 * 1_024 * 1_024,
            mlx_working_buffers_are_measured: true,
            mlx_buffer_cache_bytes: 128 * 1_024 * 1_024,
            system_wired_reserve_bytes: 0,
            stream_slot_bytes: 0,
            lease_bytes: 0,
            margin_bytes: 512 * 1_024 * 1_024,
            kept_weight_capacity_bytes: 18 * BYTES_PER_GB,
            unassigned_bytes: 0,
            shortfall_bytes: 0,
        },
        streamable_weight_bytes: 18 * BYTES_PER_GB,
        lookahead_layers: 0,
        kv_format: AstroDecoderStateCacheKvFormat::Unquantized,
    };
    assert_eq!(decide_qwen4_sparse_kv_offload(resident_32k), None);
}

#[test]
fn should_activate_offloaded_global_pool_when_long_context_exceeds_savings_floor() {
    // Positive case: 64K prompt on streamed Flash-Next (~1.5 GB full
    // astro_decoder_state_cache) saves well over 512 MiB for `astro_expert_cache`.
    let decision = decide_qwen4_sparse_kv_offload(flash_next_streamed_inputs(65_536, 32))
        .expect("64K streamed prompt should activate sparse KV offload");
    assert!(decision.projected_saved_bytes >= MINIMUM_SPARSE_KV_OFFLOAD_SAVINGS_BYTES);
    assert!(decision.pool_slot_count >= 1_024);
    assert_eq!(decision.lookahead_layers, 0);

    // Boundary case: resident model with ~10.25 GB free headroom above its
    // 18 GB experts keeps 512K (10.0 GB) in full retention, and activates
    // bounded offload at 600K (~11.4 GB) once savings cross 512 MiB.
    let mut resident_long = SparseKvOffloadPlanInputs {
        prompt_token_count: 524_288,
        sparse_attention_budget: 2_048,
        sparse_layer_count: 10,
        kv_heads: 2,
        head_dim: 256,
        compress_ratio: 4,
        limit_bytes: 32 * BYTES_PER_GB,
        reply_accounts: LedgerAccounts {
            limit_bytes: 32 * BYTES_PER_GB,
            core_weight_bytes: 3 * BYTES_PER_GB,
            context_bytes: 0,
            mlx_working_buffer_bytes: 128 * 1_024 * 1_024,
            mlx_working_buffers_are_measured: true,
            mlx_buffer_cache_bytes: 128 * 1_024 * 1_024,
            system_wired_reserve_bytes: 0,
            stream_slot_bytes: 0,
            lease_bytes: 0,
            margin_bytes: 512 * 1_024 * 1_024,
            kept_weight_capacity_bytes: 18 * BYTES_PER_GB,
            unassigned_bytes: 0,
            shortfall_bytes: 0,
        },
        streamable_weight_bytes: 18 * BYTES_PER_GB,
        lookahead_layers: 2,
        kv_format: AstroDecoderStateCacheKvFormat::Unquantized,
    };
    assert_eq!(decide_qwen4_sparse_kv_offload(resident_long), None);
    resident_long.prompt_token_count = 600_000;
    let resident_decision = decide_qwen4_sparse_kv_offload(resident_long)
        .expect("600K resident prompt exceeding free headroom should activate sparse KV offload");
    assert!(resident_decision.projected_saved_bytes >= MINIMUM_SPARSE_KV_OFFLOAD_SAVINGS_BYTES);
    // Pool must stay bounded at the 128 MiB target rather than claiming all ~10 GB
    // of free headroom above experts (#3604).
    assert!(resident_decision.pool_bytes <= super::TARGET_OFFLOADED_SPARSE_KV_POOL_BYTES);
    assert!(resident_decision.projected_saved_bytes > 10 * BYTES_PER_GB);
    assert_eq!(resident_decision.lookahead_layers, 2);

    // Under K8V5 (~55% smaller blocks), the same 600K prompt fits in unified
    // memory without needing SSD offload at all!
    resident_long.kv_format = AstroDecoderStateCacheKvFormat::K8V5;
    assert_eq!(decide_qwen4_sparse_kv_offload(resident_long), None);
}

#[test]
fn should_account_for_retained_idle_context_bytes_when_planning_sparse_kv_offload() {
    // When 4 GB of idle retained context occupies `reply_accounts.context_bytes`,
    // a 400K prompt (~7.6 GB full KV) exceeds the remaining ~6.25 GB headroom above
    // 18 GB experts and must activate a bounded 128 MiB offload pool (#3604).
    let with_retained_idle_context = SparseKvOffloadPlanInputs {
        prompt_token_count: 400_000,
        sparse_attention_budget: 2_048,
        sparse_layer_count: 10,
        kv_heads: 2,
        head_dim: 256,
        compress_ratio: 4,
        limit_bytes: 32 * BYTES_PER_GB,
        reply_accounts: LedgerAccounts {
            limit_bytes: 32 * BYTES_PER_GB,
            core_weight_bytes: 3 * BYTES_PER_GB,
            context_bytes: 4 * BYTES_PER_GB,
            mlx_working_buffer_bytes: 128 * 1_024 * 1_024,
            mlx_working_buffers_are_measured: true,
            mlx_buffer_cache_bytes: 128 * 1_024 * 1_024,
            system_wired_reserve_bytes: 0,
            stream_slot_bytes: 0,
            lease_bytes: 0,
            margin_bytes: 512 * 1_024 * 1_024,
            kept_weight_capacity_bytes: 18 * BYTES_PER_GB,
            unassigned_bytes: 0,
            shortfall_bytes: 0,
        },
        streamable_weight_bytes: 18 * BYTES_PER_GB,
        lookahead_layers: 0,
        kv_format: AstroDecoderStateCacheKvFormat::Unquantized,
    };
    let decision = decide_qwen4_sparse_kv_offload(with_retained_idle_context)
        .expect("retained idle context must reduce available headroom and trigger bounded offload");
    assert!(decision.pool_bytes <= super::TARGET_OFFLOADED_SPARSE_KV_POOL_BYTES);
    assert!(decision.projected_saved_bytes > 7 * BYTES_PER_GB);
}
