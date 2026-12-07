// Fused grouped RMS norm in float32 for Qwen4 / Flash-Next residual lanes,
// attention Q/K norms, n-gram norms, and MTP head norms.
//
// Replaces 11 unfused MLX primitives (AsType -> Reshape -> Square -> Mean ->
// Full -> Add -> Rsqrt -> Multiply -> Reshape -> Multiply -> Reshape -> AsType)
// with one single-pass Metal threadgroup reduction over each group of width D.
// Scale is already `1 + deviation` in float32 of length G * D.
//
// @input norm_input T
// @input norm_scale float may-be-small
// @output norm_output T
// @template T typename
// @template D int
// @template G int
// @template TG int
// @define EPSILON
// @compile-with T=bfloat16_t D=2048 G=4 TG=256 EPSILON=1.000000000e-06f
// @compile-with T=bfloat16_t D=256 G=1 TG=256 EPSILON=1.000000000e-06f
// @compile-with T=bfloat16_t D=128 G=1 TG=128 EPSILON=1.000000000e-06f
// @compile-with T=bfloat16_t D=8192 G=1 TG=256 EPSILON=1.000000000e-06f
// @compile-with T=bfloat16_t D=4 G=1 TG=32 EPSILON=1.000000000e-06f
// @contract direct_mlx::fused_lane_mixing
// @probe none, the model compares it with the composed steps when it loads (enable_fused_lane_mixing)

    const uint group_index = threadgroup_position_in_grid.y;
    const uint row_index = threadgroup_position_in_grid.z;
    const uint thread_index = thread_position_in_threadgroup.x;
    const uint simd_lane = thread_index_in_simdgroup;
    const uint simd_group = simdgroup_index_in_threadgroup;
    const uint scale_base = group_index * uint(D);
    const uint row_base = (row_index * uint(G) + group_index) * uint(D);

    float partial_square_sum = 0.0f;
    for (uint offset = thread_index; offset < uint(D); offset += uint(TG)) {
        const float lane_feature = float(norm_input[row_base + offset]);
        partial_square_sum += lane_feature * lane_feature;
    }

    const float simd_square_sum = metal::simd_sum(partial_square_sum);
    threadgroup float simd_partials[8];
    if (simd_lane == 0) {
        simd_partials[simd_group] = simd_square_sum;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    if (simd_group == 0) {
        const uint simd_group_count = uint(TG) / 32;
        const float group_partial = (simd_lane < simd_group_count) ? simd_partials[simd_lane] : 0.0f;
        const float total_square_sum = metal::simd_sum(group_partial);
        if (simd_lane == 0) {
            simd_partials[0] = metal::rsqrt(total_square_sum / float(D) + float(EPSILON));
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    const float inverse_root_mean_square = simd_partials[0];
    for (uint offset = thread_index; offset < uint(D); offset += uint(TG)) {
        const float value = float(norm_input[row_base + offset]);
        const float scaled = (value * inverse_root_mean_square) * norm_scale[scale_base + offset];
        norm_output[row_base + offset] = T(scaled);
    }
