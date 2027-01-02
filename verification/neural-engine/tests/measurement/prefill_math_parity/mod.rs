//! Head-to-head Apple Neural Engine vs MLX GPU parity benchmark across prompt
//! prefill mathematical operations and Phase 0 real-checkpoint Qwen4-35B-A3B
//! activation / W8A8 / FP16 parity audits (#3626).

mod attention_parity;
mod elementwise_and_conv_parity;
mod gated_delta_parity;
mod gemm_and_mlp_parity;
mod journeys;
mod parity_harness;
mod qwen4_parity;
mod qwen4_phase0_audit;
mod qwen4_phase0_chained;
mod qwen4_phase0_model;
mod qwen4_phase0_stats;
mod qwen4_phase2_mixer_out;
mod qwen4_phase3_checks;
mod qwen4_phase3_dual_engine;
mod qwen4_phase3_parity;
mod w8a8_graph_helpers;
mod w8a8_mlp_parity;
