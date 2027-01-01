// Fused prefill hyper-connection residual write-back and next-block grouped
// float32 RMS norm for Qwen 4 and Flash-Next (`Q > 16`, issue #3101).
//
// Combines `written_lanes = lanes + block_output * lane_weights` and
// `norm_output = grouped_rms_norm(written_lanes, norm_scale, H, EPSILON)` in
// one launch, keeping `float(written_lanes)` in registers across the
// threadgroup reduction so `[1, T, L * H]` is never re-read from unified
// memory. Matches `lane_mixing_write_back` bit-for-bit on `written_lanes` and
// `grouped_rms_norm` within 1 bfloat16 ULP on `norm_output`.
//
// @input lanes T
// @input block_output T
// @input lane_weights T may-be-small
// @input norm_scale float may-be-small
// @output written_lanes T
// @output norm_output T
// @template T typename
// @template H int
// @template L int
// @template TG int
// @template VEC int
// @define EPSILON
// @compile-with T=bfloat16_t H=2048 L=4 TG=256 VEC=4 EPSILON=1.000000000e-06f
// @compile-with T=bfloat16_t H=2560 L=4 TG=256 VEC=4 EPSILON=1.000000000e-06f
// @compile-with T=bfloat16_t H=5 L=2 TG=32 VEC=1 EPSILON=1.000000000e-06f
// @compile-with T=bfloat16_t H=4 L=1 TG=32 VEC=4 EPSILON=1.000000000e-06f
// @contract direct_mlx::fused_lane_mixing
// @probe none, the model compares it with the composed steps when it loads (enable_fused_lane_mixing)

    const uint lane_index = threadgroup_position_in_grid.y;
    const uint row_index = threadgroup_position_in_grid.z;
    const uint thread_index = thread_position_in_threadgroup.x;
    const uint simd_lane = thread_index_in_simdgroup;
    const uint simd_group = simdgroup_index_in_threadgroup;
    const uint scale_base = lane_index * uint(H);
    const uint block_row_base = row_index * uint(H);
    const uint lane_row_base = (row_index * uint(L) + lane_index) * uint(H);
    const T lane_weight = lane_weights[row_index * uint(L) + lane_index];

    if constexpr (VEC == 4 && H <= 4096) {
        constexpr uint TOTAL_VECS = uint(H) / 4u;
        constexpr uint MAX_VECS_PER_THREAD = (TOTAL_VECS + uint(TG) - 1u) / uint(TG);
        const device vec<T, 4>* lanes_vec =
            reinterpret_cast<const device vec<T, 4>*>(lanes + lane_row_base);
        const device vec<T, 4>* block_vec =
            reinterpret_cast<const device vec<T, 4>*>(block_output + block_row_base);
        device vec<T, 4>* written_vec =
            reinterpret_cast<device vec<T, 4>*>(written_lanes + lane_row_base);
        device vec<T, 4>* norm_vec =
            reinterpret_cast<device vec<T, 4>*>(norm_output + lane_row_base);

        float4 cached_written[MAX_VECS_PER_THREAD];
        float partial_square_sum = 0.0f;

        #pragma unroll
        for (uint chunk = 0u; chunk < MAX_VECS_PER_THREAD; ++chunk) {
            const uint vec_index = chunk * uint(TG) + thread_index;
            if (vec_index < TOTAL_VECS) {
                const vec<T, 4> in_lane = lanes_vec[vec_index];
                const vec<T, 4> in_block = block_vec[vec_index];
                vec<T, 4> out_written;
                float4 written_f;
                #pragma unroll
                for (uint elem = 0u; elem < 4u; ++elem) {
                    const T injected = in_block[elem] * lane_weight;
                    const T updated = in_lane[elem] + injected;
                    out_written[elem] = updated;
                    const float updated_f = float(updated);
                    written_f[elem] = updated_f;
                    partial_square_sum = metal::fma(updated_f, updated_f, partial_square_sum);
                }
                written_vec[vec_index] = out_written;
                cached_written[chunk] = written_f;
            }
        }

        float inverse_rms = 0.0f;
        const float simd_square_sum = metal::simd_sum(partial_square_sum);
        if constexpr (TG <= 32) {
            inverse_rms = metal::rsqrt(simd_square_sum / float(H) + float(EPSILON));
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
                    simd_partials[0] = metal::rsqrt(total_square_sum / float(H) + float(EPSILON));
                }
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            inverse_rms = simd_partials[0];
        }

        #pragma unroll
        for (uint chunk = 0u; chunk < MAX_VECS_PER_THREAD; ++chunk) {
            const uint vec_index = chunk * uint(TG) + thread_index;
            if (vec_index < TOTAL_VECS) {
                const uint elem_base = scale_base + vec_index * 4u;
                vec<T, 4> out_norm;
                #pragma unroll
                for (uint elem = 0u; elem < 4u; ++elem) {
                    const float scaled =
                        (cached_written[chunk][elem] * inverse_rms) * norm_scale[elem_base + elem];
                    out_norm[elem] = T(scaled);
                }
                norm_vec[vec_index] = out_norm;
            }
        }
    } else {
        float partial_square_sum = 0.0f;
        for (uint offset = thread_index; offset < uint(H); offset += uint(TG)) {
            const T injected = block_output[block_row_base + offset] * lane_weight;
            const T updated = lanes[lane_row_base + offset] + injected;
            written_lanes[lane_row_base + offset] = updated;
            const float updated_f = float(updated);
            partial_square_sum = metal::fma(updated_f, updated_f, partial_square_sum);
        }

        float inverse_rms = 0.0f;
        const float simd_square_sum = metal::simd_sum(partial_square_sum);
        if constexpr (TG <= 32) {
            inverse_rms = metal::rsqrt(simd_square_sum / float(H) + float(EPSILON));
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
                    simd_partials[0] = metal::rsqrt(total_square_sum / float(H) + float(EPSILON));
                }
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            inverse_rms = simd_partials[0];
        }

        for (uint offset = thread_index; offset < uint(H); offset += uint(TG)) {
            const float updated_f = float(written_lanes[lane_row_base + offset]);
            const float scaled = (updated_f * inverse_rms) * norm_scale[scale_base + offset];
            norm_output[lane_row_base + offset] = T(scaled);
        }
    }
