// Fused GDN output per-head RMSNorm + float32 SiLU/Sigmoid output gate + flat
// `[1, T, H_V * D]` layout write for Qwen3.5 / Qwen4 linear-attention layers
// (#3177).
//
// Replaces rms_norm + precise_swiglu / precise_sigmoid_gate + reshape with one
// Metal launch per linear-attention layer on single-token decode (`GATE_COL_OFFSET == 0`)
// and across multi-token prefill/verify spans when reading directly from the
// contiguous fused `[qkv; z; b; a]` buffer (`GATE_COL_OFFSET > 0`). Each
// 32-lane simdgroup owns one (token, value_head) independently and rounds the
// normalized value to `T` before float32 gating so fused output matches
// composed `rms_norm` + precise gate precision.
//
// Inputs:
//   recurrent_output [1, T, H_V, D]   (dtype T)
//   output_gate      [1, T, H_V, D] when GATE_COL_OFFSET == 0, or contiguous
//                    fused `[1, T, TOTAL_COLS]` when GATE_COL_OFFSET > 0
//   norm_weight      [D]              (dtype TW)
//   epsilon_param    [1]              (float)
// Output:
//   gated_output     [1, T, H_V * D]  (dtype T)
//
// @input recurrent_output T
// @input output_gate T
// @input norm_weight TW
// @input epsilon_param float always-small
// @output gated_output T
// @template T typename
// @template TW typename
// @template H_V int
// @template D int
// @template USE_SIGMOID int
// @template GATE_COL_OFFSET int
// @compile-with T=bfloat16_t TW=bfloat16_t H_V=48 D=128 USE_SIGMOID=0 GATE_COL_OFFSET=0
// @compile-with T=bfloat16_t TW=float H_V=32 D=128 USE_SIGMOID=1 GATE_COL_OFFSET=0
// @compile-with T=bfloat16_t TW=bfloat16_t H_V=32 D=128 USE_SIGMOID=1 GATE_COL_OFFSET=8192
// @compile-with T=float16_t TW=float16_t H_V=32 D=128 USE_SIGMOID=0 GATE_COL_OFFSET=0
// @contract qwen35 qwen3_5_core::model_math::norms_and_rope::fused_norm_rope_and_gate::fused_norm_rope_and_gate_tests
// @probe none, uses only standard Metal simd_sum and float32 exp

    const uint lane = thread_index_in_simdgroup;
    const uint token_index = threadgroup_position_in_grid.y;
    const uint head_index = threadgroup_position_in_grid.z;
    const size_t base_offset = ((size_t)token_index * uint(H_V) + head_index) * uint(D);

    const auto x_ptr = recurrent_output + base_offset;
    const size_t gate_offset = (GATE_COL_OFFSET == 0)
        ? base_offset
        : ((size_t)token_index * uint(output_gate_shape[2]) + uint(GATE_COL_OFFSET) + head_index * uint(D));
    const auto g_ptr = output_gate + gate_offset;
    auto out_ptr = gated_output + base_offset;

    float sum_sq = 0.0f;
    for (uint d = lane; d < uint(D); d += 32u) {
        const float v = float(x_ptr[d]);
        sum_sq = fma(v, v, sum_sq);
    }
    const float inv_rms = rsqrt(simd_sum(sum_sq) / float(D) + epsilon_param[0]);

    for (uint d = lane; d < uint(D); d += 32u) {
        const float normed = float(T((float(x_ptr[d]) * inv_rms) * float(norm_weight[d])));
        const float gate_val = float(g_ptr[d]);
        const float sig = 1.0f / (1.0f + exp(-gate_val));
        const float activated = (USE_SIGMOID != 0) ? sig : (gate_val * sig);
        out_ptr[d] = T(normed * activated);
    }
