#[cfg(feature = "performance-measurement")]
mod agent_prefix_latency;
mod agent_prefix_latency_support;
#[cfg(feature = "performance-measurement")]
mod causal_prefill_sdpa_d256_verdict;
#[cfg(feature = "performance-measurement")]
mod draft_output_head_rows_verdict;
#[cfg(feature = "performance-measurement")]
mod grouped_dynamic_convolution_verdict;
#[cfg(feature = "performance-measurement")]
mod k_row_fused_projection_cost;
#[cfg(feature = "performance-measurement")]
mod k_row_verify_cost;
#[cfg(feature = "performance-measurement")]
mod model_astro_ssd_prompt_cache_benchmark_case;
#[cfg(feature = "performance-measurement")]
mod model_astro_ssd_prompt_cache_warmup;
#[cfg(feature = "performance-measurement")]
mod model_astro_ssd_prompt_cache_warmup_worker;
#[cfg(feature = "performance-measurement")]
mod model_load_to_prefill;
#[cfg(feature = "performance-measurement")]
pub(crate) mod model_process_metrics;
#[cfg(feature = "performance-measurement")]
mod ornith_122b_prefill_ceiling;
#[cfg(feature = "performance-measurement")]
mod ornith_122b_verify_ceiling;
#[cfg(feature = "performance-measurement")]
mod ornith_35b_kernel_ceilings;
#[cfg(feature = "performance-measurement")]
mod projection_verdict_support;
#[cfg(feature = "performance-measurement")]
mod quantized_kv_attention_verdict;
#[cfg(feature = "performance-measurement")]
mod qwen4_dflash2_round_kernels_verdict;
#[cfg(feature = "performance-measurement")]
mod qwen4_kernel_verdict_fixtures;
#[cfg(feature = "performance-measurement")]
mod qwen4_kernel_verdicts;
#[cfg(feature = "performance-measurement")]
mod qwen4_zero_weight_gdn_verdicts;
#[cfg(feature = "performance-measurement")]
mod qwen4_zero_weight_prefill_bnb_verdicts;
#[cfg(feature = "performance-measurement")]
mod qwen4_zero_weight_qsa_drafter_verdicts;
#[cfg(feature = "performance-measurement")]
mod register_order_layout_verdict;
#[cfg(feature = "performance-measurement")]
mod register_order_slice_verdict;
#[cfg(feature = "performance-measurement")]
mod row_exact_attention_verdict;
#[cfg(feature = "performance-measurement")]
mod six_bit_tile_schedule_races;
#[cfg(feature = "performance-measurement")]
mod sorted_expert_matmul_verdict;
#[cfg(feature = "performance-measurement")]
mod sorted_expert_tiled_layer_verdict;
mod sorted_expert_token_rows_verdict;
#[cfg(feature = "performance-measurement")]
mod ternary_prompt_projection_verdict;
#[cfg(feature = "performance-measurement")]
mod tree_gdn_prework_verdict;
#[cfg(feature = "performance-measurement")]
mod verdict_text;
#[cfg(feature = "performance-measurement")]
mod vocabulary_top_k_verdict;
