// Single-pass fused per-head L2-norm clipping, optional log-position scaling,
// and optional `[1, T, H, D] -> [1, H, T, D]` contiguous transpose for
// Inkling-2 queries, keys, and relative-position states.
//
// Replaces ~15 unfused MLX ops per call x 3 calls/layer x 48 layer visits
// (~2,160 graph nodes/token on decode/verify) AND emits row-contiguous
// `[1, H, T, D]` directly so downstream `relative_sink_sdpa` needs zero
// hidden transpose copies.
//
// Each simdgroup (32 lanes) processes one `(token, head)` vector of width `D`
// (`128` for Q/K or `16` for relative states) with `simd_sum`, 0 B threadgroup
// SRAM, and 0 barriers.
//
// @input input T
// @input scale T may-be-small
// @input threshold float scalar
// @input first_position int32_t scalar
// @input log_floor float scalar
// @input log_alpha float scalar
// @input apply_log_scale int32_t scalar
// @output clipped T
// @template T typename
// @template H int
// @template D int
// @template SCALE_IS_MATRIX int
// @template TRANSPOSE_OUT int
// @template UNIT_RMS int
// @compile-with T=bfloat16_t H=24 D=128 SCALE_IS_MATRIX=1 TRANSPOSE_OUT=1 UNIT_RMS=0
// @compile-with T=bfloat16_t H=8 D=128 SCALE_IS_MATRIX=0 TRANSPOSE_OUT=1 UNIT_RMS=0
// @compile-with T=bfloat16_t H=8 D=128 SCALE_IS_MATRIX=0 TRANSPOSE_OUT=1 UNIT_RMS=1
// @compile-with T=bfloat16_t H=24 D=16 SCALE_IS_MATRIX=1 TRANSPOSE_OUT=0 UNIT_RMS=0
// @compile-with T=float16_t H=24 D=128 SCALE_IS_MATRIX=1 TRANSPOSE_OUT=1 UNIT_RMS=0
// @compile-with T=float16_t H=8 D=128 SCALE_IS_MATRIX=0 TRANSPOSE_OUT=1 UNIT_RMS=0
// @compile-with T=float16_t H=8 D=128 SCALE_IS_MATRIX=0 TRANSPOSE_OUT=1 UNIT_RMS=1
// @compile-with T=float16_t H=24 D=16 SCALE_IS_MATRIX=1 TRANSPOSE_OUT=0 UNIT_RMS=0
// @contract inkling2 network::attention::head_l2_clip_kernel::head_l2_clip_kernel_tests
// @probe none, verified by GPU exactness contract against composed head_vectors

    constexpr float CLIP_EPSILON = 1.0e-6f;

    const uint lane = thread_index_in_simdgroup;
    const uint head = threadgroup_position_in_grid.y;
    const uint token = threadgroup_position_in_grid.z;
    const uint token_count = uint(input_shape[1]);
    if (token >= token_count || head >= uint(H)) {
        return;
    }

    const size_t in_base = ((size_t)token * (size_t)H + (size_t)head) * (size_t)D;
    const size_t scale_base = (size_t)head * (size_t)D;
    const float scalar_scale = (SCALE_IS_MATRIX == 0) ? float(scale[0]) : 1.0f;

    float partial_sq = 0.0f;
    for (uint d = lane; d < uint(D); d += 32u) {
        const float s = (SCALE_IS_MATRIX != 0) ? float(scale[scale_base + (size_t)d]) : scalar_scale;
        const float v = float(input[in_base + (size_t)d]) * s;
        partial_sq = fma(v, v, partial_sq);
    }
    const float sum_sq = simd_sum(partial_sq);
    const float shrink = (UNIT_RMS != 0)
        ? metal::rsqrt(sum_sq * (1.0f / float(D)) + threshold)
        : metal::min(threshold / (metal::sqrt(sum_sq) + CLIP_EPSILON), 1.0f);
    const float pos_scale = (apply_log_scale != 0)
        ? (1.0f + log_alpha * metal::log(metal::max((float(first_position + int(token)) + 1.0f) / log_floor, 1.0f)))
        : 1.0f;

    const size_t out_base = (TRANSPOSE_OUT != 0)
        ? (((size_t)head * (size_t)token_count + (size_t)token) * (size_t)D)
        : (((size_t)token * (size_t)H + (size_t)head) * (size_t)D);

    for (uint d = lane; d < uint(D); d += 32u) {
        const float s = (SCALE_IS_MATRIX != 0) ? float(scale[scale_base + (size_t)d]) : scalar_scale;
        const float v = float(input[in_base + (size_t)d]) * s;
        if (apply_log_scale != 0) {
            const float clipped_v = float(T(v * shrink));
            clipped[out_base + (size_t)d] = T(clipped_v * pos_scale);
        } else {
            clipped[out_base + (size_t)d] = T(v * shrink);
        }
    }
