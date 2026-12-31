//! Roofline work declarations (`KernelWorkDeclaration`) for Qwen 3.5 and
//! Qwen 4 / Flash-Next custom Metal kernels (#3100).
//!
//! `mlx-performance-profiler` v0.8.0 computes each custom kernel's roofline
//! classification (`limited_by="data_movement"` vs `"arithmetic"`) from its
//! declared FLOPs and transferred bytes. Indirect-indexed kernels such as
//! sparse block SDPA (which reads only `kept_blocks * compress_ratio` tokens
//! out of a much longer KV slab) and fused MoE decode (which binds 1-expert
//! offset-0 views while reading `top_k` routed experts per row) must declare
//! their true bytes transferred so roofline utilization is not distorted.

use mlx_performance_profiler::KernelWorkDeclaration;
use model_serving::Qwen3_5Config;
use model_serving::qwen3_5_core::configuration::Qwen4ExpArchitecture;

const BFLOAT16_ELEMENT_BYTES: u64 = 2;
const FLOAT32_ELEMENT_BYTES: u64 = 4;
const UINT32_ELEMENT_BYTES: u64 = 4;
const DEFAULT_PREFILL_SDPA_HEADS_PER_SIMD: u64 = 2;
const SPARSE_ATTENTION_SUB_BLOCK_TOKENS: usize = 512;
const IN_PLACE_SPARSE_MAX_SUB_BLOCK_TOKENS: usize = 2_048;
const MAX_IN_PLACE_INDEXER_QUERY_BLOCK_PRODUCT: u64 = 10_485_760;
const RADIX_TOPK_SCORE_PASSES: u64 = 4;
const DEFAULT_WEIGHT_BITS_PER_ELEMENT: u64 = 4;
const DEFAULT_QUANTIZATION_GROUP_SIZE: u64 = 64;

/// Builds roofline work declarations for all custom Qwen 3.5 and Qwen 4 Metal
/// kernels that may launch during a single-layer forward of `token_count`
/// tokens starting at `past_token_count`.
#[must_use]
pub(super) fn qwen4_layer_work_declarations(
    config: &Qwen3_5Config,
    token_count: usize,
    past_token_count: usize,
) -> Vec<KernelWorkDeclaration> {
    if token_count == 0 {
        return Vec::new();
    }
    let mut declarations = Vec::new();
    append_sorted_expert_prefill_declarations(&mut declarations, config, token_count);
    append_fused_moe_decode_declarations(&mut declarations, config, token_count);
    append_gated_delta_declarations(&mut declarations, config, token_count);
    if let Some(qwen4_architecture) = config.qwen4_exp_architecture() {
        append_hyper_connection_declarations(
            &mut declarations,
            config,
            &qwen4_architecture,
            token_count,
        );
        append_sparse_attention_declarations(
            &mut declarations,
            config,
            &qwen4_architecture,
            token_count,
            past_token_count,
        );
    }
    declarations
}

/// Declares arithmetic FLOPs for all 2/4/5/6/8-bit and mixed-precision tiled
/// sorted-expert prefill kernels.
fn append_sorted_expert_prefill_declarations(
    declarations: &mut Vec<KernelWorkDeclaration>,
    config: &Qwen3_5Config,
    token_count: usize,
) {
    let top_k = config.experts_per_token() as usize;
    let hidden_size = config.hidden_size() as usize;
    let expert_intermediate = config.expert_intermediate_size() as usize;
    if top_k == 0 || hidden_size == 0 || expert_intermediate == 0 {
        return;
    }
    let routed_rows = (token_count * top_k) as f64;
    let down_flops = 2.0 * routed_rows * (expert_intermediate as f64) * (hidden_size as f64);
    let gate_up_flops = 2.0 * down_flops;

    for gate_up_kernel_name in [
        "astro_primitive_sorted_expert_gate_up_swiglu_2bit_token_rows",
        "astro_primitive_sorted_expert_gate_up_swiglu_4bit_token_rows",
        "astro_primitive_sorted_expert_gate_up_swiglu_5bit_token_rows",
        "astro_primitive_sorted_expert_gate_up_swiglu_6bit_token_rows",
        "astro_primitive_sorted_expert_gate_up_swiglu_8bit_token_rows",
        "astro_primitive_sorted_expert_gate_up_swiglu_4bit_8bit_token_rows",
        "astro_primitive_sorted_expert_gate_up_swiglu_8bit_4bit_token_rows",
    ] {
        declarations.push(flop_declaration(gate_up_kernel_name, gate_up_flops));
    }
    for down_kernel_name in [
        "astro_primitive_sorted_expert_tiled_matmul_2bit",
        "astro_primitive_sorted_expert_tiled_matmul_4bit",
        "astro_primitive_sorted_expert_tiled_matmul_5bit",
        "astro_primitive_sorted_expert_tiled_matmul_6bit",
        "astro_primitive_sorted_expert_tiled_matmul_8bit",
        "astro_primitive_sorted_expert_matmul_4bit",
        "astro_primitive_sorted_expert_matmul_4bit_token_rows",
    ] {
        declarations.push(flop_declaration(down_kernel_name, down_flops));
    }
}

/// Declares true transferred bytes and FLOPs for fused 1..16-row MoE decode
/// kernels whose inputs are 1-expert offset-0 views over stacked expert tables.
fn append_fused_moe_decode_declarations(
    declarations: &mut Vec<KernelWorkDeclaration>,
    config: &Qwen3_5Config,
    token_count: usize,
) {
    let top_k = config.experts_per_token() as u64;
    let expert_count = config.expert_count() as u64;
    let hidden_size = config.hidden_size() as u64;
    let routed_intermediate = config.expert_intermediate_size() as u64;
    let shared_intermediate = config.shared_expert_intermediate_size() as u64;
    if top_k == 0 || hidden_size == 0 || routed_intermediate == 0 || token_count > 16 {
        return;
    }
    let rows = token_count as u64;
    let router_flops = 2.0 * (rows * expert_count * hidden_size) as f64;
    declarations.push(flop_declaration(
        "astro_family_qwen_model_core_moe_router_gemv",
        router_flops,
    ));

    let active_routed_experts = (rows * top_k).min(expert_count.max(top_k));
    let routed_gate_up_weight_bytes =
        2 * active_routed_experts * approx_affine_matrix_bytes(routed_intermediate, hidden_size);
    let shared_gate_up_weight_bytes =
        2 * approx_affine_matrix_bytes(shared_intermediate, hidden_size);
    let gate_up_output_bytes =
        rows * (top_k * routed_intermediate + shared_intermediate + 4) * BFLOAT16_ELEMENT_BYTES;
    let gate_up_flops =
        4.0 * (rows * (top_k * routed_intermediate + shared_intermediate) * hidden_size) as f64;
    for gate_up_kernel_name in [
        "astro_family_qwen_model_core_moe_decode_gate_up",
        "astro_family_qwen_model_core_moe_decode_gate_up_topk",
    ] {
        declarations.push(KernelWorkDeclaration {
            kernel_name: gate_up_kernel_name.to_owned(),
            bytes_read: Some(
                routed_gate_up_weight_bytes
                    + shared_gate_up_weight_bytes
                    + rows * hidden_size * BFLOAT16_ELEMENT_BYTES,
            ),
            bytes_written: Some(gate_up_output_bytes),
            arithmetic_operations: Some(gate_up_flops),
        });
    }

    let routed_down_weight_bytes =
        active_routed_experts * approx_affine_matrix_bytes(hidden_size, routed_intermediate);
    let shared_down_weight_bytes = approx_affine_matrix_bytes(hidden_size, shared_intermediate);
    let routed_down_flops = 2.0 * (rows * top_k * routed_intermediate * hidden_size) as f64;
    let shared_down_flops = 2.0 * (rows * shared_intermediate * hidden_size) as f64;
    let uses_separate_shared_down =
        rows > 1 && (rows <= 4 || rows % 4 == 0 || rows % 3 == 0 || rows % 2 == 0);
    if rows >= 3 {
        declarations.push(flop_declaration(
            "astro_family_qwen_model_core_moe_softmax_topk",
            (rows * expert_count * 4) as f64,
        ));
    }
    if uses_separate_shared_down {
        declarations.push(KernelWorkDeclaration {
            kernel_name: "astro_family_qwen_model_core_moe_decode_shared_down".to_owned(),
            bytes_read: Some(
                shared_down_weight_bytes + rows * shared_intermediate * BFLOAT16_ELEMENT_BYTES,
            ),
            bytes_written: Some(rows * hidden_size * BFLOAT16_ELEMENT_BYTES),
            arithmetic_operations: Some(shared_down_flops),
        });
    }
    let down_combine_weight_bytes = if uses_separate_shared_down {
        routed_down_weight_bytes + rows * hidden_size * BFLOAT16_ELEMENT_BYTES
    } else {
        routed_down_weight_bytes + shared_down_weight_bytes
    };
    let down_combine_flops = if uses_separate_shared_down {
        routed_down_flops
    } else {
        routed_down_flops + shared_down_flops
    };
    declarations.push(KernelWorkDeclaration {
        kernel_name: "astro_family_qwen_model_core_moe_decode_down_combine".to_owned(),
        bytes_read: Some(down_combine_weight_bytes + gate_up_output_bytes),
        bytes_written: Some(rows * hidden_size * BFLOAT16_ELEMENT_BYTES),
        arithmetic_operations: Some(down_combine_flops),
    });
}

/// Declares arithmetic FLOPs for Gated DeltaNet fused prework, sequence scan,
/// and Qwen 4 sigmoid/dilated-convolution elementwise kernels.
fn append_gated_delta_declarations(
    declarations: &mut Vec<KernelWorkDeclaration>,
    config: &Qwen3_5Config,
    token_count: usize,
) {
    let key_heads = config.linear_key_head_count() as f64;
    let value_heads = config.linear_value_head_count() as f64;
    let key_dim = config.linear_key_head_dimension() as f64;
    let value_dim = config.linear_value_head_dimension() as f64;
    let conv_kernel = config.linear_convolution_kernel_dimension() as f64;
    let rows = token_count as f64;
    if value_heads == 0.0 || key_dim == 0.0 || value_dim == 0.0 {
        return;
    }
    let conv_channels = 2.0 * key_heads * key_dim + value_heads * value_dim;
    let prework_flops = rows * (2.0 * conv_channels * conv_kernel + 6.0 * conv_channels);
    declarations.push(flop_declaration(
        "astro_family_qwen_model_core_gated_delta_decode_prework",
        prework_flops,
    ));
    // Each recurrent step updates and reads `[key_dim, value_dim]` per value head.
    let sequence_flops = rows * value_heads * (6.0 * key_dim * value_dim);
    declarations.push(flop_declaration(
        "astro_family_qwen_model_core_gated_delta_sequence",
        sequence_flops,
    ));
    // 3-stage FLA chunkwise NAX (`C = 64`):
    // Stage 1 (chunk_wy): 3/4 KK^T + 3/4 W = T(beta*gamma*K) + 3/4 U = T(beta*V).
    let chunk_size = 64.0;
    let chunk_wy_flops = rows * value_heads * (1.5 * chunk_size * (key_dim + key_dim + value_dim));
    declarations.push(flop_declaration(
        "astro_family_qwen_model_core_gated_delta_chunk_wy_nax",
        chunk_wy_flops,
    ));
    // Stage 2 (chunk_scan): W@S^T + V'^T@K.
    let chunk_scan_flops = rows * value_heads * (4.0 * key_dim * value_dim);
    declarations.push(flop_declaration(
        "astro_family_qwen_model_core_gated_delta_chunk_scan_nax",
        chunk_scan_flops,
    ));
    // Stage 3 (chunk_output): 3/4 QK^T + Q@H^T + 3/4 P@V'.
    let chunk_output_flops =
        rows * value_heads * (2.0 * key_dim * value_dim + 1.5 * chunk_size * (key_dim + value_dim));
    declarations.push(flop_declaration(
        "astro_family_qwen_model_core_gated_delta_chunk_output_nax",
        chunk_output_flops,
    ));
    declarations.push(flop_declaration(
        "astro_family_qwen4_flash_next_precise_sigmoid_gate",
        rows * value_heads * value_dim * 5.0,
    ));
}

/// Declares arithmetic FLOPs for Qwen 4 4-lane hyper-connection decode and
/// prefill elementwise kernels.
fn append_hyper_connection_declarations(
    declarations: &mut Vec<KernelWorkDeclaration>,
    config: &Qwen3_5Config,
    architecture: &Qwen4ExpArchitecture,
    token_count: usize,
) {
    let hidden_size = config.hidden_size() as f64;
    let lane_count = architecture.residual_lane_count as f64;
    let low_rank = architecture.hyper_connection_low_rank as f64;
    let total_lane_width = lane_count * hidden_size;
    let rows = token_count as f64;

    let norm_down_flops =
        rows * (4.0 * total_lane_width + 2.0 * total_lane_width * (low_rank + lane_count));
    declarations.push(flop_declaration(
        "astro_family_qwen4_flash_next_hc_decode_norm_down",
        norm_down_flops,
    ));
    declarations.push(flop_declaration(
        "astro_family_qwen4_flash_next_hc_decode_down_splitk_nax",
        2.0 * rows * total_lane_width * (low_rank + lane_count),
    ));
    declarations.push(flop_declaration(
        "astro_family_qwen4_flash_next_hc_decode_write_norm_down",
        norm_down_flops + 2.0 * rows * total_lane_width,
    ));
    let up_mix_flops = rows * (2.0 * low_rank * total_lane_width + 6.0 * total_lane_width);
    declarations.push(flop_declaration(
        "astro_family_qwen4_flash_next_hc_decode_up_mix",
        up_mix_flops,
    ));
    declarations.push(flop_declaration(
        "astro_family_qwen4_flash_next_hc_decode_up_mix_nax",
        up_mix_flops,
    ));
    declarations.push(flop_declaration(
        "astro_family_qwen4_flash_next_grouped_rms_norm",
        4.0 * rows * total_lane_width,
    ));
    declarations.push(flop_declaration(
        "astro_family_qwen4_flash_next_lane_mixing_gate",
        5.0 * rows * low_rank,
    ));
    declarations.push(flop_declaration(
        "astro_family_qwen4_flash_next_lane_mixing_read",
        6.0 * rows * total_lane_width,
    ));
    declarations.push(flop_declaration(
        "astro_family_qwen4_flash_next_lane_mixing_write_back",
        2.0 * rows * total_lane_width,
    ));
    declarations.push(flop_declaration(
        "astro_family_qwen4_flash_next_hc_prefill_write_norm",
        6.0 * rows * total_lane_width,
    ));
    let conv_taps = architecture.ngram_convolution_kernel_size as f64;
    declarations.push(flop_declaration(
        "astro_family_qwen4_flash_next_dilated_depthwise_conv1d_silu",
        rows * total_lane_width * (2.0 * conv_taps + 4.0),
    ));
}

/// Declares exact active bytes transferred and FLOPs for Qwen 4 sparse
/// attention indexer scoring, radix top-K, and block-indexed sparse GQA SDPA.
fn append_sparse_attention_declarations(
    declarations: &mut Vec<KernelWorkDeclaration>,
    config: &Qwen3_5Config,
    architecture: &Qwen4ExpArchitecture,
    token_count: usize,
    past_token_count: usize,
) {
    let compress_ratio = architecture.indexer_compress_ratio as u64;
    let kept_blocks = architecture.indexer_selected_block_count() as u64;
    let total_context_tokens = (past_token_count + token_count) as u64;
    let complete_blocks = total_context_tokens / compress_ratio.max(1);
    if complete_blocks <= kept_blocks {
        return;
    }
    let in_place_crossover_tokens = kept_blocks * compress_ratio * 5;
    let sub_block_cap = if token_count > 16 && total_context_tokens >= in_place_crossover_tokens {
        if (IN_PLACE_SPARSE_MAX_SUB_BLOCK_TOKENS as u64) * complete_blocks
            <= MAX_IN_PLACE_INDEXER_QUERY_BLOCK_PRODUCT
        {
            IN_PLACE_SPARSE_MAX_SUB_BLOCK_TOKENS
        } else if 1_024 * complete_blocks <= MAX_IN_PLACE_INDEXER_QUERY_BLOCK_PRODUCT {
            1_024
        } else {
            SPARSE_ATTENTION_SUB_BLOCK_TOKENS
        }
    } else {
        SPARSE_ATTENTION_SUB_BLOCK_TOKENS
    };
    let query_rows = token_count.min(sub_block_cap) as u64;
    append_indexer_and_topk_declarations(
        declarations,
        architecture,
        query_rows,
        complete_blocks,
        kept_blocks,
    );
    append_sparse_sdpa_declarations(
        declarations,
        config,
        query_rows,
        kept_blocks,
        compress_ratio,
    );
}

fn append_indexer_and_topk_declarations(
    declarations: &mut Vec<KernelWorkDeclaration>,
    architecture: &Qwen4ExpArchitecture,
    query_rows: u64,
    complete_blocks: u64,
    kept_blocks: u64,
) {
    let indexer_heads = architecture.indexer_query_head_count as u64;
    let indexer_dim = architecture.indexer_head_dimension as u64;
    let direct_bytes_read = (complete_blocks * indexer_dim
        + query_rows * indexer_heads * indexer_dim)
        * BFLOAT16_ELEMENT_BYTES;
    let score_bytes = query_rows * complete_blocks * FLOAT32_ELEMENT_BYTES;
    let direct_flops = 2.0 * (query_rows * indexer_heads * complete_blocks * indexer_dim) as f64;
    declarations.push(KernelWorkDeclaration {
        kernel_name: "astro_family_qwen4_flash_next_indexer_block_scores_direct".to_owned(),
        bytes_read: Some(direct_bytes_read),
        bytes_written: Some(score_bytes),
        arithmetic_operations: Some(direct_flops),
    });
    declarations.push(KernelWorkDeclaration {
        kernel_name: "astro_family_qwen4_flash_next_indexer_block_scores_prefill_nax".to_owned(),
        bytes_read: Some(direct_bytes_read),
        bytes_written: Some(score_bytes),
        arithmetic_operations: Some(direct_flops),
    });
    declarations.push(KernelWorkDeclaration {
        kernel_name: "astro_family_qwen4_flash_next_indexer_block_scores".to_owned(),
        bytes_read: Some(query_rows * indexer_heads * complete_blocks * FLOAT32_ELEMENT_BYTES),
        bytes_written: Some(score_bytes),
        arithmetic_operations: Some((query_rows * indexer_heads * complete_blocks * 2) as f64),
    });
    declarations.push(KernelWorkDeclaration {
        kernel_name: "astro_family_qwen4_flash_next_topk_block_indices".to_owned(),
        bytes_read: Some(RADIX_TOPK_SCORE_PASSES * score_bytes),
        bytes_written: Some(query_rows * kept_blocks * UINT32_ELEMENT_BYTES),
        arithmetic_operations: Some((query_rows * complete_blocks * 8) as f64),
    });
}

fn append_sparse_sdpa_declarations(
    declarations: &mut Vec<KernelWorkDeclaration>,
    config: &Qwen3_5Config,
    query_rows: u64,
    kept_blocks: u64,
    compress_ratio: u64,
) {
    let query_heads = config.query_head_count() as u64;
    let kv_heads = config.key_value_head_count() as u64;
    let head_dim = config.head_dimension() as u64;
    let attended_tokens = kept_blocks * compress_ratio + compress_ratio;
    let gqa_ratio = (query_heads / kv_heads.max(1)).max(1);
    let sdpa_flops = 4.0 * (query_rows * query_heads * attended_tokens * head_dim) as f64;

    // Decode split-K loads each K/V block once per KV head into threadgroup SRAM.
    let decode_kv_bytes_read =
        2 * query_rows * kv_heads * attended_tokens * head_dim * BFLOAT16_ELEMENT_BYTES;
    let decode_query_bytes = query_rows * query_heads * head_dim * BFLOAT16_ELEMENT_BYTES;
    for decode_sdpa_name in [
        "astro_family_qwen4_flash_next_sparse_block_sdpa",
        "astro_family_qwen4_flash_next_sparse_block_sdpa_paged",
    ] {
        declarations.push(KernelWorkDeclaration {
            kernel_name: decode_sdpa_name.to_owned(),
            bytes_read: Some(decode_kv_bytes_read + decode_query_bytes),
            bytes_written: None,
            arithmetic_operations: Some(sdpa_flops),
        });
    }

    // Zero-SRAM prefill SDPA shares each K/V load across `HEADS_PER_SIMD` query heads.
    let simdgroups_per_kv_head = (gqa_ratio / DEFAULT_PREFILL_SDPA_HEADS_PER_SIMD).max(1);
    let prefill_kv_bytes_read = 2
        * query_rows
        * kv_heads
        * simdgroups_per_kv_head
        * attended_tokens
        * head_dim
        * BFLOAT16_ELEMENT_BYTES;
    declarations.push(KernelWorkDeclaration {
        kernel_name: "astro_family_qwen4_flash_next_sparse_block_sdpa_prefill".to_owned(),
        bytes_read: Some(prefill_kv_bytes_read + decode_query_bytes),
        bytes_written: Some(decode_query_bytes),
        arithmetic_operations: Some(sdpa_flops),
    });
    // NAX sparse prefill shares each K/V block across all `GQA_RATIO` query heads
    // (1 read per KV head per query, and even fewer when consecutive queries overlap).
    declarations.push(KernelWorkDeclaration {
        kernel_name: "astro_family_qwen4_flash_next_sparse_block_sdpa_prefill_nax".to_owned(),
        bytes_read: Some(decode_kv_bytes_read + decode_query_bytes),
        bytes_written: Some(decode_query_bytes),
        arithmetic_operations: Some(sdpa_flops),
    });
}

fn flop_declaration(kernel_name: &str, arithmetic_operations: f64) -> KernelWorkDeclaration {
    KernelWorkDeclaration {
        kernel_name: kernel_name.to_owned(),
        bytes_read: None,
        bytes_written: None,
        arithmetic_operations: Some(arithmetic_operations),
    }
}

/// Approximate quantized matrix storage (packed weights + bf16 scales + bf16 biases)
/// used when exact per-layer bit width is not supplied to the work-declaration helper.
fn approx_affine_matrix_bytes(output_rows: u64, input_cols: u64) -> u64 {
    let packed_weight_bytes = (output_rows * input_cols * DEFAULT_WEIGHT_BITS_PER_ELEMENT) / 8;
    let groups_per_row = input_cols.div_ceil(DEFAULT_QUANTIZATION_GROUP_SIZE);
    let scale_and_bias_bytes = 2 * output_rows * groups_per_row * BFLOAT16_ELEMENT_BYTES;
    packed_weight_bytes + scale_and_bias_bytes
}

#[cfg(test)]
mod tests {
    use super::qwen4_layer_work_declarations;
    use model_serving::Qwen3_5Config;

    const DENSE_QWEN35_CONFIG_JSON: &str = r#"{
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "dtype": "bfloat16",
        "eos_token_id": [248046, 248044],
        "tie_word_embeddings": false,
        "quantization": {
            "group_size": 64, "bits": 4, "mode": "affine",
            "language_model.model.embed_tokens": {"group_size": 64, "bits": 8},
            "language_model.lm_head": {"group_size": 64, "bits": 8}
        },
        "quantization_config": {
            "group_size": 64, "bits": 4, "mode": "affine",
            "language_model.model.embed_tokens": {"group_size": 64, "bits": 8},
            "language_model.lm_head": {"group_size": 64, "bits": 8}
        },
        "text_config": {
            "attention_bias": false, "dtype": "bfloat16", "eos_token_id": 248044,
            "full_attention_interval": 4, "head_dim": 128, "hidden_act": "silu",
            "hidden_size": 1024, "intermediate_size": 3072,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128,
            "linear_num_key_heads": 4, "linear_num_value_heads": 8,
            "linear_value_head_dim": 128, "max_position_embeddings": 32768,
            "mlp_bias": false, "model_type": "qwen3_5_text",
            "num_attention_heads": 8, "num_hidden_layers": 4, "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "mrope_interleaved": true, "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"
            },
            "tie_word_embeddings": false, "vocab_size": 1024
        }
    }"#;

    const QWEN4_MOE_CONFIG_JSON: &str = r#"{
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "eos_token_id": [248046, 248044],
        "tie_word_embeddings": false,
        "quantization": {
            "group_size": 64, "bits": 4, "mode": "affine",
            "language_model.model.layers.0.mlp.gate": {"group_size": 64, "bits": 8, "mode": "affine"}
        },
        "quantization_config": {
            "group_size": 64, "bits": 4, "mode": "affine",
            "language_model.model.layers.0.mlp.gate": {"group_size": 64, "bits": 8, "mode": "affine"}
        },
        "text_config": {
            "attention_bias": false, "dtype": "bfloat16", "eos_token_id": 248044,
            "full_attention_interval": 4, "hc_count": 4, "hc_lowrank": 256, "head_dim": 256,
            "heads_per_ngram": 8, "hidden_act": "silu", "hidden_size": 2048,
            "indexer_budget": 2048, "indexer_compress_ratio": 4, "indexer_head_dim": 128,
            "indexer_kv_heads": 1, "indexer_n_heads": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128,
            "linear_num_key_heads": 16, "linear_num_value_heads": 32,
            "linear_value_head_dim": 128, "make_ngram_vocab_size_divisible_by": 128,
            "mamba_ssm_dtype": "float32", "max_position_embeddings": 1048576,
            "model_type": "qwen4_moe_text", "moe_intermediate_size": 512,
            "mtp_num_hidden_layers": 1, "ngram_size": 3, "ngram_vocab_size_base": 20000000,
            "num_attention_heads": 16, "num_experts": 256, "num_experts_per_tok": 8,
            "num_hidden_layers": 4, "num_key_value_heads": 2, "output_gate_type": "sigmoid",
            "partial_rotary_factor": 0.25, "ple_conv_kernel_size": 4, "ple_embed_dim": 2048,
            "ple_layer_ids": [2], "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "mrope_interleaved": true, "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"
            },
            "shared_expert_intermediate_size": 512, "split_ngram_parts": 128,
            "tie_word_embeddings": false, "vocab_size": 248320
        }
    }"#;

    fn qwen35_dense_config() -> Qwen3_5Config {
        Qwen3_5Config::from_json_bytes(DENSE_QWEN35_CONFIG_JSON.as_bytes())
            .expect("dense config parses")
    }

    fn qwen4_moe_config() -> Qwen3_5Config {
        Qwen3_5Config::from_json_bytes(QWEN4_MOE_CONFIG_JSON.as_bytes())
            .expect("qwen4 config parses")
    }

    #[test]
    fn should_return_empty_declarations_for_zero_tokens() {
        let config = qwen4_moe_config();
        assert!(qwen4_layer_work_declarations(&config, 0, 16_384).is_empty());
    }

    #[test]
    fn should_omit_qwen4_and_sparse_declarations_for_dense_qwen35_config() {
        let config = qwen35_dense_config();
        let declarations = qwen4_layer_work_declarations(&config, 2_048, 0);
        let names: Vec<&str> = declarations
            .iter()
            .map(|entry| entry.kernel_name.as_str())
            .collect();
        assert!(names.contains(&"astro_family_qwen_model_core_gated_delta_sequence"));
        assert!(!names.contains(&"astro_family_qwen4_flash_next_hc_decode_norm_down"));
        assert!(!names.contains(&"astro_family_qwen4_flash_next_sparse_block_sdpa_prefill"));
        assert!(!names.contains(&"astro_primitive_sorted_expert_tiled_matmul_4bit"));
    }

    #[test]
    fn should_omit_sparse_sdpa_within_budget_and_include_all_qwen4_kernels_past_budget() {
        let config = qwen4_moe_config();
        let within_budget = qwen4_layer_work_declarations(&config, 1, 512);
        let within_names: Vec<&str> = within_budget
            .iter()
            .map(|entry| entry.kernel_name.as_str())
            .collect();
        assert!(within_names.contains(&"astro_family_qwen4_flash_next_hc_decode_norm_down"));
        assert!(within_names.contains(&"astro_family_qwen4_flash_next_hc_prefill_write_norm"));
        assert!(within_names.contains(&"astro_family_qwen_model_core_moe_decode_gate_up"));
        assert!(!within_names.contains(&"astro_family_qwen4_flash_next_sparse_block_sdpa"));

        let past_budget = qwen4_layer_work_declarations(&config, 2_048, 16_384);
        let past_names: Vec<&str> = past_budget
            .iter()
            .map(|entry| entry.kernel_name.as_str())
            .collect();
        assert!(
            past_names.contains(&"astro_primitive_sorted_expert_gate_up_swiglu_5bit_token_rows")
        );
        assert!(past_names.contains(&"astro_primitive_sorted_expert_tiled_matmul_5bit"));
        assert!(
            past_names.contains(&"astro_primitive_sorted_expert_gate_up_swiglu_6bit_token_rows")
        );
        assert!(past_names.contains(&"astro_primitive_sorted_expert_tiled_matmul_8bit"));
        assert!(past_names.contains(&"astro_family_qwen4_flash_next_sparse_block_sdpa_prefill"));
        assert!(
            past_names.contains(&"astro_family_qwen4_flash_next_sparse_block_sdpa_prefill_nax")
        );
        assert!(past_names.contains(&"astro_family_qwen4_flash_next_topk_block_indices"));
        assert!(past_names.contains(&"astro_family_qwen4_flash_next_indexer_block_scores_direct"));
        assert!(
            past_names.contains(&"astro_family_qwen4_flash_next_indexer_block_scores_prefill_nax")
        );
        assert!(!past_names.contains(&"astro_family_qwen_model_core_moe_decode_gate_up"));
    }
}
