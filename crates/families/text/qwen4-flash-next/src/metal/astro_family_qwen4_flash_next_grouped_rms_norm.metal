// Fused grouped RMS norm in float32 for Qwen4 / Flash-Next residual lanes,
// attention Q/K norms, n-gram norms, and MTP head norms.
//
// Replaces 11 unfused MLX primitives (AsType -> Reshape -> Square -> Mean ->
// Full -> Add -> Rsqrt -> Multiply -> Reshape -> Multiply -> Reshape -> AsType)
// with one single-pass Metal threadgroup reduction over each group of width D.
// Uses coalesced 64-bit `vec<T, 4>` / 128-bit `float4` loads and stores with
// register caching (`D % 4 == 0 && D <= 4096`) to eliminate the second read of
// `norm_input`, and a zero-barrier single-simdgroup path when `TG <= 32`.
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
// @compile-with T=bfloat16_t D=2560 G=4 TG=256 EPSILON=1.000000000e-06f
// @compile-with T=bfloat16_t D=256 G=1 TG=32 EPSILON=1.000000000e-06f
// @compile-with T=bfloat16_t D=256 G=1 TG=256 EPSILON=1.000000000e-06f
// @compile-with T=bfloat16_t D=128 G=1 TG=32 EPSILON=1.000000000e-06f
// @compile-with T=bfloat16_t D=128 G=1 TG=128 EPSILON=1.000000000e-06f
// @compile-with T=bfloat16_t D=8192 G=1 TG=256 EPSILON=1.000000000e-06f
// @compile-with T=bfloat16_t D=4 G=1 TG=32 EPSILON=1.000000000e-06f
// @compile-with T=bfloat16_t D=5 G=2 TG=32 EPSILON=1.000000000e-06f
// @contract direct_mlx::fused_lane_mixing
// @probe none, the model compares it with the composed steps when it loads (enable_fused_lane_mixing)

    const uint group_index = threadgroup_position_in_grid.y;
    const uint row_index = threadgroup_position_in_grid.z;
    const uint thread_index = thread_position_in_threadgroup.x;
    const uint simd_lane = thread_index_in_simdgroup;
    const uint simd_group = simdgroup_index_in_threadgroup;
    const uint scale_base = group_index * uint(D);
    const uint row_base = (row_index * uint(G) + group_index) * uint(D);

    if constexpr ((D % 4) == 0 && D <= 4096) {
        constexpr uint TOTAL_VECS = uint(D) / 4u;
        constexpr uint MAX_VECS_PER_THREAD = (TOTAL_VECS + uint(TG) - 1u) / uint(TG);
        const device vec<T, 4>* in_vec =
            reinterpret_cast<const device vec<T, 4>*>(norm_input + row_base);
        device vec<T, 4>* out_vec =
            reinterpret_cast<device vec<T, 4>*>(norm_output + row_base);

        float4 cached[MAX_VECS_PER_THREAD];
        float partial_square_sum = 0.0f;

        #pragma unroll
        for (uint chunk = 0u; chunk < MAX_VECS_PER_THREAD; ++chunk) {
            const uint vec_index = chunk * uint(TG) + thread_index;
            if (vec_index < TOTAL_VECS) {
                const vec<T, 4> loaded = in_vec[vec_index];
                float4 feature_v;
                #pragma unroll
                for (uint elem = 0u; elem < 4u; ++elem) {
                    const float feature_f = float(loaded[elem]);
                    feature_v[elem] = feature_f;
                    partial_square_sum = metal::fma(feature_f, feature_f, partial_square_sum);
                }
                cached[chunk] = feature_v;
            }
        }

        float inverse_root_mean_square = 0.0f;
        const float simd_square_sum = metal::simd_sum(partial_square_sum);
        if constexpr (TG <= 32) {
            inverse_root_mean_square =
                metal::rsqrt(simd_square_sum / float(D) + float(EPSILON));
        } else {
            threadgroup float simd_partials[8];
            if (simd_lane == 0u) {
                simd_partials[simd_group] = simd_square_sum;
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (simd_group == 0u) {
                constexpr uint SIMD_GROUP_COUNT = uint(TG) / 32u;
                const float group_partial =
                    (simd_lane < SIMD_GROUP_COUNT) ? simd_partials[simd_lane] : 0.0f;
                const float total_square_sum = metal::simd_sum(group_partial);
                if (simd_lane == 0u) {
                    simd_partials[0] =
                        metal::rsqrt(total_square_sum / float(D) + float(EPSILON));
                }
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            inverse_root_mean_square = simd_partials[0];
        }

        #pragma unroll
        for (uint chunk = 0u; chunk < MAX_VECS_PER_THREAD; ++chunk) {
            const uint vec_index = chunk * uint(TG) + thread_index;
            if (vec_index < TOTAL_VECS) {
                const uint elem_base = scale_base + vec_index * 4u;
                vec<T, 4> packed_out;
                #pragma unroll
                for (uint elem = 0u; elem < 4u; ++elem) {
                    const float scaled =
                        (cached[chunk][elem] * inverse_root_mean_square)
                        * norm_scale[elem_base + elem];
                    packed_out[elem] = T(scaled);
                }
                out_vec[vec_index] = packed_out;
            }
        }
    } else {
        float partial_square_sum = 0.0f;
        for (uint offset = thread_index; offset < uint(D); offset += uint(TG)) {
            const float lane_feature = float(norm_input[row_base + offset]);
            partial_square_sum = metal::fma(lane_feature, lane_feature, partial_square_sum);
        }

        float inverse_root_mean_square = 0.0f;
        const float simd_square_sum = metal::simd_sum(partial_square_sum);
        if constexpr (TG <= 32) {
            inverse_root_mean_square =
                metal::rsqrt(simd_square_sum / float(D) + float(EPSILON));
        } else {
            threadgroup float simd_partials[8];
            if (simd_lane == 0u) {
                simd_partials[simd_group] = simd_square_sum;
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (simd_group == 0u) {
                constexpr uint SIMD_GROUP_COUNT = uint(TG) / 32u;
                const float group_partial =
                    (simd_lane < SIMD_GROUP_COUNT) ? simd_partials[simd_lane] : 0.0f;
                const float total_square_sum = metal::simd_sum(group_partial);
                if (simd_lane == 0u) {
                    simd_partials[0] =
                        metal::rsqrt(total_square_sum / float(D) + float(EPSILON));
                }
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            inverse_root_mean_square = simd_partials[0];
        }

        for (uint offset = thread_index; offset < uint(D); offset += uint(TG)) {
            const float feature_f = float(norm_input[row_base + offset]);
            const float scaled =
                (feature_f * inverse_root_mean_square) * norm_scale[scale_base + offset];
            norm_output[row_base + offset] = T(scaled);
        }
    }
