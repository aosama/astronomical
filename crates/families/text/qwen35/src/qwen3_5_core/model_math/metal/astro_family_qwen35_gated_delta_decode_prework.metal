// Fused Qwen 3.5 / Qwen 4 gated-delta prework, adapted from an upstream
// open-source Qwen 3.5 gated-delta kernel (see third-party/THIRD_PARTY_NOTICES
// for the provenance and license). One launch replaces the composed chain
// between the projections and the recurrence: the rolling convolution window,
// the depthwise conv1d, SiLU, the q/k/v split, the two ones-weight RMS
// normalizations, the two scalar scales, and the next rolling-state slice.
//
// Each 32-lane threadgroup serves one logical head across `TILE_ROWS`
// consecutive token rows (`TILE_ROWS = 1` for decode/verify `S < 32`,
// `TILE_ROWS = 32` for prefill spans `S >= 32`). Each lane owns four contiguous
// channels read/written through coalesced `vec<T, 4>` transfers, holds its
// 4x4 convolution weights in registers once per tile, and slides the 3-row
// rolling window in registers across the tile so prefill reads `mixed_qkv`
// ~1.09x instead of 4.0x while keeping bit-exact parity.
//
// Sequence length `S` is read from `mixed_queries_keys_values_shape[1]` rather
// than baked into template arguments, so uneven prompt lengths reuse the two
// compiled pipelines (`TILE_ROWS = 1` and `TILE_ROWS = 32`) without shader
// recompilation.
//
// Numerics mirror the composed production path exactly, kernel by kernel: the
// conv accumulates four taps in float32 in tap order `0..4` and rounds once
// like MLX's implicit-GEMM depthwise conv; the in-kernel SiLU uses MLX's unary
// sigmoid formula (exp-of-abs) with `metal::precise::exp`; the RMS reduction
// follows `rms_single_row` (`simd_sum` + `rsqrt(sum / DK + RMS_NORM_EPSILON)`)
// followed by ones-weight rounding and scalar-scale rounding.
//
// RMS_NORM_EPSILON is the model's RMS epsilon, baked into the source as a
// define because Metal kernel template arguments carry no floats.
//
// @input mixed_queries_keys_values T
// @input convolution_state T
// @input convolution_weight T
// @input query_scale T scalar
// @input key_scale T scalar
// @output queries T
// @output keys T
// @output values T
// @output next_convolution_state T
// @template T typename
// @template HK int
// @template HV int
// @template DK int
// @template DV int
// @template NKEEP int
// @template C int
// @template TILE_ROWS int
// @define RMS_NORM_EPSILON
// @compile-with T=bfloat16_t HK=16 HV=48 DK=128 DV=128 NKEEP=3 C=10240 TILE_ROWS=1 RMS_NORM_EPSILON=9.999999975e-7f
// @compile-with T=float16_t HK=16 HV=48 DK=128 DV=128 NKEEP=3 C=10240 TILE_ROWS=1 RMS_NORM_EPSILON=9.999999975e-7f
// @compile-with T=float16_t HK=16 HV=48 DK=128 DV=128 NKEEP=3 C=10240 TILE_ROWS=32 RMS_NORM_EPSILON=9.999999975e-7f
// @compile-with T=bfloat16_t HK=16 HV=32 DK=128 DV=128 NKEEP=3 C=8192 TILE_ROWS=32 RMS_NORM_EPSILON=9.999999975e-7f
// @compile-with T=bfloat16_t HK=1 HV=2 DK=128 DV=128 NKEEP=3 C=512 TILE_ROWS=1 RMS_NORM_EPSILON=9.999999975e-7f
// @contract verification/acceptance/tests/gpu_contracts/direct_mlx/qwen3_5/gdn_decode_prework_numerics.rs
// @probe gdn_decode_prework

    static_assert(NKEEP == 3, "sliding convolution window requires 4-tap depthwise conv (NKEEP == 3)");

    const uint lane = thread_position_in_threadgroup.x;
    const uint seq_len = uint(mixed_queries_keys_values_shape[1]);
    const uint tile_count = (seq_len + uint(TILE_ROWS) - 1u) / uint(TILE_ROWS);
    const uint batch_index = threadgroup_position_in_grid.y / tile_count;
    const uint tile_index = threadgroup_position_in_grid.y % tile_count;
    const uint row_start = tile_index * uint(TILE_ROWS);
    const uint logical_head = threadgroup_position_in_grid.z;

    constexpr uint query_head_count = uint(HK);
    constexpr uint key_head_base = uint(HK);
    constexpr uint value_head_base = 2u * uint(HK);
    constexpr uint channels_vec4 = uint(C) / 4u;
    // Allow callers with fused `[qkv; z; b; a]` projections to pass the
    // contiguous `[1, S, TOTAL_COLS]` tensor directly without slicing a
    // strided `mixed_qkv` view (avoids ~67 MB/layer hidden copies in prefill).
    const uint input_row_vec4 = uint(mixed_queries_keys_values_shape[2]) / 4u;
    constexpr uint key_dim_vec4 = uint(DK) / 4u;
    constexpr uint value_dim_vec4 = uint(DV) / 4u;

    const bool is_query_head = logical_head < query_head_count;
    const bool is_key_head = logical_head >= key_head_base && logical_head < value_head_base;
    const uint head = is_query_head ? logical_head
                                    : (is_key_head ? logical_head - key_head_base
                                                   : logical_head - value_head_base);
    const uint channel_base = is_query_head ? head * uint(DK)
                                            : (is_key_head ? uint(HK) * uint(DK) + head * uint(DK)
                                                           : 2u * uint(HK) * uint(DK) + head * uint(DV));
    const uint channel_vec4_offset = channel_base / 4u + lane;

    const device vec<T, 4>* mixed_vectors =
        reinterpret_cast<const device vec<T, 4>*>(mixed_queries_keys_values);
    const device vec<T, 4>* state_vectors =
        reinterpret_cast<const device vec<T, 4>*>(convolution_state);
    const device vec<T, 4>* weight_vectors =
        reinterpret_cast<const device vec<T, 4>*>(convolution_weight);
    device vec<T, 4>* query_vectors = reinterpret_cast<device vec<T, 4>*>(queries);
    device vec<T, 4>* key_vectors = reinterpret_cast<device vec<T, 4>*>(keys);
    device vec<T, 4>* value_vectors = reinterpret_cast<device vec<T, 4>*>(values);
    device vec<T, 4>* next_state_vectors = reinterpret_cast<device vec<T, 4>*>(next_convolution_state);

    // Load the 4x4 convolution weights for this lane's four channels once per
    // tile (`convolution_weight` has shape `[C, 4, 1]`).
    float tap_weight_0[4];
    float tap_weight_1[4];
    float tap_weight_2[4];
    float tap_weight_3[4];
    #pragma unroll
    for (uint lane_channel = 0u; lane_channel < 4u; ++lane_channel) {
        const vec<T, 4> channel_tap_weights = weight_vectors[channel_base + lane * 4u + lane_channel];
        tap_weight_0[lane_channel] = float(channel_tap_weights[0]);
        tap_weight_1[lane_channel] = float(channel_tap_weights[1]);
        tap_weight_2[lane_channel] = float(channel_tap_weights[2]);
        tap_weight_3[lane_channel] = float(channel_tap_weights[3]);
    }

    const size_t state_batch_base = size_t(batch_index) * size_t(NKEEP);
    const size_t mixed_batch_base = size_t(batch_index) * size_t(seq_len);

    // Prime the 3-row sliding convolution window in registers before sweeping
    // `TILE_ROWS` consecutive rows with one coalesced `vec<T, 4>` read per row.
    const uint window_pos_0 = row_start;
    const uint window_pos_1 = row_start + 1u;
    const uint window_pos_2 = row_start + 2u;
    vec<T, 4> window_row_0 = (window_pos_0 < uint(NKEEP))
        ? state_vectors[(state_batch_base + size_t(window_pos_0)) * size_t(channels_vec4)
            + size_t(channel_vec4_offset)]
        : mixed_vectors[(mixed_batch_base + size_t(window_pos_0 - uint(NKEEP))) * size_t(input_row_vec4)
            + size_t(channel_vec4_offset)];
    vec<T, 4> window_row_1 = (window_pos_1 < uint(NKEEP))
        ? state_vectors[(state_batch_base + size_t(window_pos_1)) * size_t(channels_vec4)
            + size_t(channel_vec4_offset)]
        : mixed_vectors[(mixed_batch_base + size_t(window_pos_1 - uint(NKEEP))) * size_t(input_row_vec4)
            + size_t(channel_vec4_offset)];
    vec<T, 4> window_row_2 = (window_pos_2 < uint(NKEEP))
        ? state_vectors[(state_batch_base + size_t(window_pos_2)) * size_t(channels_vec4)
            + size_t(channel_vec4_offset)]
        : mixed_vectors[(mixed_batch_base + size_t(window_pos_2 - uint(NKEEP))) * size_t(input_row_vec4)
            + size_t(channel_vec4_offset)];

    const T scale = is_query_head ? query_scale : key_scale;
    const uint tile_end = metal::min(row_start + uint(TILE_ROWS), seq_len);

    for (uint row = row_start; row < tile_end; ++row) {
        const vec<T, 4> window_row_3 =
            mixed_vectors[(mixed_batch_base + size_t(row)) * size_t(input_row_vec4)
                + size_t(channel_vec4_offset)];
        vec<T, 4> activated;
        float sum_of_squares = 0.0f;
        #pragma unroll
        for (uint lane_channel = 0u; lane_channel < 4u; ++lane_channel) {
            float tap_accumulator = 0.0f;
            tap_accumulator += float(window_row_0[lane_channel]) * tap_weight_0[lane_channel];
            tap_accumulator += float(window_row_1[lane_channel]) * tap_weight_1[lane_channel];
            tap_accumulator += float(window_row_2[lane_channel]) * tap_weight_2[lane_channel];
            tap_accumulator += float(window_row_3[lane_channel]) * tap_weight_3[lane_channel];
            const T convolved = T(tap_accumulator);
            // Match MLX unary_ops.h Sigmoid bit-for-bit for both bfloat16 and
            // float16: `metal::precise::exp` returns `float`, so `y` and `1 - y`
            // stay float32 and round to `T` once before multiplying by `convolved`.
            const auto sigmoid_branch = 1 / (1 + metal::precise::exp(metal::abs(convolved)));
            const T sigmoid_value = T((convolved < T(0)) ? sigmoid_branch : 1 - sigmoid_branch);
            const T silu_value = convolved * sigmoid_value;
            activated[lane_channel] = silu_value;
            const float activated_value = float(silu_value);
            sum_of_squares += activated_value * activated_value;
        }
        window_row_0 = window_row_1;
        window_row_1 = window_row_2;
        window_row_2 = window_row_3;

        if (is_query_head || is_key_head) {
            sum_of_squares = simd_sum(sum_of_squares);
            const float inverse_mean =
                metal::precise::rsqrt(sum_of_squares / float(DK) + RMS_NORM_EPSILON);
            vec<T, 4> scaled_out;
            #pragma unroll
            for (uint lane_channel = 0u; lane_channel < 4u; ++lane_channel) {
                const T normalized = T(1) * T(float(activated[lane_channel]) * inverse_mean);
                scaled_out[lane_channel] = scale * normalized;
            }
            const size_t output_vec4_offset =
                ((mixed_batch_base + size_t(row)) * size_t(HK) + size_t(head))
                * size_t(key_dim_vec4) + size_t(lane);
            if (is_query_head) {
                query_vectors[output_vec4_offset] = scaled_out;
            } else {
                key_vectors[output_vec4_offset] = scaled_out;
            }
        } else {
            const size_t output_vec4_offset =
                ((mixed_batch_base + size_t(row)) * size_t(HV) + size_t(head))
                * size_t(value_dim_vec4) + size_t(lane);
            value_vectors[output_vec4_offset] = activated;
        }

        if (seq_len < uint(NKEEP) && row == 0u) {
            for (uint retained_row = 0u; retained_row < uint(NKEEP) - seq_len; ++retained_row) {
                const size_t destination_offset =
                    (state_batch_base + size_t(retained_row)) * size_t(channels_vec4)
                    + size_t(channel_vec4_offset);
                const size_t source_offset =
                    (state_batch_base + size_t(retained_row + seq_len)) * size_t(channels_vec4)
                    + size_t(channel_vec4_offset);
                next_state_vectors[destination_offset] = state_vectors[source_offset];
            }
        }
        if (row + uint(NKEEP) >= seq_len) {
            const uint state_row = row + uint(NKEEP) - seq_len;
            const size_t state_offset =
                (state_batch_base + size_t(state_row)) * size_t(channels_vec4)
                + size_t(channel_vec4_offset);
            next_state_vectors[state_offset] = window_row_3;
        }
    }
