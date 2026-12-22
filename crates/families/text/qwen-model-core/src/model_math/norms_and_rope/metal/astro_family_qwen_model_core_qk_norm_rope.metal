// Fused per-head QK RMSNorm + head-first transpose + partial/standard NeoX
// RoPE for Qwen3.5 / Qwen4 full-attention layers (#3177).
//
// Replaces 6 separate ops per full-attention layer (2x rms_norm, 2x
// transpose_axes, 2x rope) with a single Metal launch. One 32-lane simdgroup
// handles one (token, head) vector independently so output bits are strictly
// row-invariant across T = 1, speculative verify (T = 2..=16), and prefill.
//
// Inputs:
//   queries       [1, T, H_Q, D]       (dtype T)
//   keys          [1, T, H_KV, D]      (dtype T)
//   q_norm_weight [D]                  (dtype TW)
//   k_norm_weight [D]                  (dtype TW)
//   positions     [1] (offset) or [T]  (int32_t)
//   params        [2]                  (float: [rms_norm_eps, log2(rope_base)])
// Outputs:
//   rotated_queries [1, H_Q, T, D]     (dtype T)
//   rotated_keys    [1, H_KV, T, D]    (dtype T)
//
// @input queries T
// @input keys T
// @input q_norm_weight TW
// @input k_norm_weight TW
// @input positions int32_t
// @input params float always-small
// @output rotated_queries T
// @output rotated_keys T
// @template T typename
// @template TW typename
// @template H_Q int
// @template H_KV int
// @template D int
// @template ROT_DIM int
// @template USE_POSITIONS int
// @compile-with T=bfloat16_t TW=bfloat16_t H_Q=24 H_KV=4 D=256 ROT_DIM=64 USE_POSITIONS=0
// @compile-with T=bfloat16_t TW=bfloat16_t H_Q=24 H_KV=4 D=256 ROT_DIM=64 USE_POSITIONS=1
// @compile-with T=bfloat16_t TW=float H_Q=16 H_KV=2 D=256 ROT_DIM=64 USE_POSITIONS=0
// @compile-with T=float16_t TW=float16_t H_Q=16 H_KV=2 D=128 ROT_DIM=128 USE_POSITIONS=0
// @contract qwen35 qwen3_5_core::model_math::norms_and_rope::fused_norm_rope_and_gate::fused_norm_rope_and_gate_tests
// @probe none, uses only standard Metal simd_sum and float32 trigonometry

    const uint lane = thread_index_in_simdgroup;
    const uint token_index = threadgroup_position_in_grid.y;
    const uint token_count = threadgroups_per_grid.y;
    const uint head_slot = threadgroup_position_in_grid.z;
    const bool is_query = head_slot < uint(H_Q);
    const uint head_index = is_query ? head_slot : (head_slot - uint(H_Q));
    const uint head_count = is_query ? uint(H_Q) : uint(H_KV);

    const auto src = (is_query ? queries : keys)
        + ((size_t)token_index * head_count + head_index) * uint(D);
    const auto norm_w = is_query ? q_norm_weight : k_norm_weight;
    auto dst = (is_query ? rotated_queries : rotated_keys)
        + ((size_t)head_index * token_count + token_index) * uint(D);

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
