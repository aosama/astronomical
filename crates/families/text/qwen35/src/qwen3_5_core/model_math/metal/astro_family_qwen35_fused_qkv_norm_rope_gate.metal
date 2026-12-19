// Fused zero-copy QKV split + per-head QK RMSNorm + head-first transpose +
// partial/standard NeoX RoPE + output-gate pack from contiguous fused
// `[q_and_gate; k; v; ...]` projection output for Qwen3.5 / Qwen4 full-attention
// layers.
//
// Reads the contiguous `[1, T, TOTAL_COLS]` output of `fused_qkv_projection`
// directly without slicing strided `queries`, `keys`, `values`, or `output_gate`
// views (eliminates ~56.7 MiB/layer of hidden copies and transpose/reshape
// launches at `T = 2,048` and cuts 4 launches/layer on decode/verify).
//
// Inputs:
//   combined      [1, T, TOTAL_COLS]   (dtype T; layout [H_Q*(2*D), H_KV*D, H_KV*D, ...])
//   q_norm_weight [D]                  (dtype TW)
//   k_norm_weight [D]                  (dtype TW)
//   positions     [1] (offset) or [T]  (int32_t)
//   params        [2]                  (float: [rms_norm_eps, log2(rope_base)])
// Outputs:
//   rotated_queries   [1, H_Q, T, D]   (dtype T)
//   rotated_keys      [1, H_KV, T, D]  (dtype T)
//   transposed_values [1, H_KV, T, D]  (dtype T)
//   output_gate       [1, T, H_Q * D]  (dtype T)
//
// @input combined T
// @input q_norm_weight TW
// @input k_norm_weight TW
// @input positions int32_t
// @input params float always-small
// @output rotated_queries T
// @output rotated_keys T
// @output transposed_values T
// @output output_gate T
// @template T typename
// @template TW typename
// @template H_Q int
// @template H_KV int
// @template D int
// @template ROT_DIM int
// @template USE_POSITIONS int
// @compile-with T=bfloat16_t TW=bfloat16_t H_Q=16 H_KV=2 D=256 ROT_DIM=64 USE_POSITIONS=0
// @compile-with T=bfloat16_t TW=bfloat16_t H_Q=16 H_KV=2 D=256 ROT_DIM=64 USE_POSITIONS=1
// @compile-with T=bfloat16_t TW=float H_Q=16 H_KV=2 D=256 ROT_DIM=64 USE_POSITIONS=0
// @compile-with T=float16_t TW=float16_t H_Q=16 H_KV=2 D=128 ROT_DIM=128 USE_POSITIONS=0
// @contract qwen35 qwen3_5_core::model_math::fused_norm_rope_and_gate::fused_norm_rope_and_gate_tests
// @probe none, uses only standard Metal simd_sum and float32 trigonometry

    const uint lane = thread_index_in_simdgroup;
    const uint token_index = threadgroup_position_in_grid.y;
    const uint token_count = threadgroups_per_grid.y;
    const uint head_slot = threadgroup_position_in_grid.z;
    const size_t total_cols = (size_t)combined_shape[2];
    const auto row_base = combined + (size_t)token_index * total_cols;

    constexpr uint Q_SECTION_COLS = uint(H_Q) * 2u * uint(D);
    constexpr uint K_SECTION_COLS = uint(H_KV) * uint(D);

    if (head_slot >= uint(H_Q + H_KV)) {
        const uint kv_head = head_slot - uint(H_Q + H_KV);
        const auto v_src = row_base + (size_t)(Q_SECTION_COLS + K_SECTION_COLS + kv_head * uint(D));
        auto v_dst = transposed_values
            + ((size_t)kv_head * token_count + token_index) * uint(D);
        for (uint d = lane; d < uint(D); d += 32u) {
            v_dst[d] = v_src[d];
        }
        return;
    }

    const bool is_query = head_slot < uint(H_Q);
    const uint head_index = is_query ? head_slot : (head_slot - uint(H_Q));
    const auto src = is_query
        ? (row_base + (size_t)(head_index * 2u * uint(D)))
        : (row_base + (size_t)(Q_SECTION_COLS + head_index * uint(D)));
    const auto norm_w = is_query ? q_norm_weight : k_norm_weight;
    auto dst = (is_query ? rotated_queries : rotated_keys)
        + ((size_t)head_index * token_count + token_index) * uint(D);

    if (is_query) {
        const auto gate_src = src + uint(D);
        auto gate_dst = output_gate
            + ((size_t)token_index * uint(H_Q) + head_index) * uint(D);
        for (uint d = lane; d < uint(D); d += 32u) {
            gate_dst[d] = gate_src[d];
        }
    }

    float sum_sq = 0.0f;
    for (uint d = lane; d < uint(D); d += 32u) {
        const float v = float(src[d]);
        sum_sq = fma(v, v, sum_sq);
    }
    const float inv_rms = rsqrt(simd_sum(sum_sq) / float(D) + params[0]);

    const int pos_i32 = (USE_POSITIONS != 0)
        ? positions[token_index]
        : (positions[0] + int(token_index));
    const float pos = float(pos_i32);
    const float log2_base = params[1];

    constexpr uint HALF_ROT = uint(ROT_DIM) / 2u;
    for (uint i = lane; i < HALF_ROT; i += 32u) {
        const float lo = (float(src[i]) * inv_rms) * float(norm_w[i]);
        const float hi = (float(src[i + HALF_ROT]) * inv_rms) * float(norm_w[i + HALF_ROT]);
        // Match MLX's rope.metal (`metal::exp2(-d * log2_base)` + `fast::cos`/`fast::sin`)
        // so fused QK norm+RoPE agrees with MLX's `fast.rope` across all Apple GPU
        // generations (M1..M5), including large positions (`pos >= 65536`).
        const float d = float(i) / float(HALF_ROT);
        const float inv_freq = metal::exp2(-d * log2_base);
        const float angle = pos * inv_freq;
        const float cos_val = metal::fast::cos(angle);
        const float sin_val = metal::fast::sin(angle);
        dst[i] = T(lo * cos_val - hi * sin_val);
        dst[i + HALF_ROT] = T(lo * sin_val + hi * cos_val);
    }
    for (uint d = uint(ROT_DIM) + lane; d < uint(D); d += 32u) {
        dst[d] = T((float(src[d]) * inv_rms) * float(norm_w[d]));
    }
