// Fused Qwen 3.5 / Qwen 4 gated-delta draft-tree prework (issues #2654, #2962).
//
// One Metal launch replaces the composed tree-verification chain between the
// linear-attention input projections and the tree recurrence: rolling-state
// concatenation, per-row window gather via `convolution_windows`, depthwise
// 4-tap conv1d, SiLU, the q/k/v split, both ones-weight RMS normalizations,
// and both scalar scales — eliminating the temporary [rows, 4, C] gathered
// window buffer and ~16 small launches per linear-attention layer.
//
// One threadgroup of 32 lanes serves one (tree row, logical head), where the
// logical heads are the HK query heads, HK key heads, then HV value heads;
// each lane owns four contiguous channels (`DK = DV = 128`). Because the tree
// pass never advances `ConvolutionState`, no next-state tensor is written.
//
// Numerics mirror `astro_family_qwen_model_core_gated_delta_decode_prework.metal` and
// the composed production fallback bit for bit: four-tap float32 accumulation
// rounded once to `T`, MLX's exact unary SiLU formula using
// `metal::precise::exp(metal::abs(...))`, 32-lane `simd_sum` RMS reduction
// with `metal::precise::rsqrt(sum_of_squares / float(DK) + RMS_NORM_EPSILON)`,
// ones-weight rounding cast, and separate scalar-scale rounding.
//
// RMS_NORM_EPSILON is the model's RMS epsilon, baked into the source as a
// define because Metal kernel template arguments carry no floats.
//
// @input mixed_queries_keys_values T
// @input convolution_state T
// @input convolution_weight T
// @input convolution_windows int32_t may-be-small
// @input query_scale T scalar
// @input key_scale T scalar
// @output queries T
// @output keys T
// @output values T
// @template T typename
// @template HK int
// @template HV int
// @template DK int
// @template DV int
// @template NKEEP int
// @template C int
// @define RMS_NORM_EPSILON
// @compile-with T=bfloat16_t HK=16 HV=64 DK=128 DV=128 NKEEP=3 C=12288 RMS_NORM_EPSILON=9.999999975e-7f
// @compile-with T=bfloat16_t HK=16 HV=48 DK=128 DV=128 NKEEP=3 C=10240 RMS_NORM_EPSILON=9.999999975e-7f
// @compile-with T=float16_t HK=16 HV=48 DK=128 DV=128 NKEEP=3 C=10240 RMS_NORM_EPSILON=9.999999975e-7f
// @compile-with T=bfloat16_t HK=16 HV=32 DK=128 DV=128 NKEEP=3 C=8192 RMS_NORM_EPSILON=9.999999975e-7f
// @compile-with T=bfloat16_t HK=1 HV=1 DK=128 DV=128 NKEEP=3 C=384 RMS_NORM_EPSILON=9.999999975e-7f
// @contract verification/acceptance/tests/gpu_contracts/direct_mlx/qwen3_5/gdn_tree_prework_numerics.rs
// @probe gdn_tree_prework

    const uint lane = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint logical_head = threadgroup_position_in_grid.z;
    constexpr uint query_head_count = uint(HK);
    constexpr uint key_head_base = uint(HK);
    constexpr uint value_head_base = 2u * uint(HK);
    const bool is_query_head = logical_head < query_head_count;
    const bool is_key_head = logical_head >= key_head_base && logical_head < value_head_base;
    const uint head = is_query_head
        ? logical_head
        : (is_key_head ? logical_head - key_head_base : logical_head - value_head_base);
    const uint channel_base = is_query_head
        ? head * uint(DK)
        : (is_key_head ? uint(HK) * uint(DK) + head * uint(DK)
                       : 2u * uint(HK) * uint(DK) + head * uint(DV));
    const uint lane_channel_start = channel_base + lane * 4u;

    // Load the four window source indices once per threadgroup; all 32 lanes
    // share the same tree row so these hit the uniform/L1 path.
    uint tap_source_rows[4];
    for (uint tap = 0u; tap < 4u; ++tap) {
        tap_source_rows[tap] = uint(convolution_windows[row * 4u + tap]);
    }

    // Allow callers with fused `[qkv; z; b; a]` projections to pass the
    // contiguous `[1, S, TOTAL_COLS]` tensor directly without slicing a
    // strided `mixed_qkv` view on every draft-tree verify round.
    const size_t input_row_cols = size_t(mixed_queries_keys_values_shape[2]);

    // Read four contiguous channels per tap with coalesced 8-byte vector loads
    // (128 contiguous channels = 256 bytes across the 32-lane simdgroup).
    vec<T, 4> tap_inputs[4];
    for (uint tap = 0u; tap < 4u; ++tap) {
        const uint source_row = tap_source_rows[tap];
        if (source_row < uint(NKEEP)) {
            tap_inputs[tap] = *reinterpret_cast<const device vec<T, 4>*>(
                convolution_state + size_t(source_row) * size_t(C) + size_t(lane_channel_start));
        } else {
            tap_inputs[tap] = *reinterpret_cast<const device vec<T, 4>*>(
                mixed_queries_keys_values
                + size_t(source_row - uint(NKEEP)) * input_row_cols
                + size_t(lane_channel_start));
        }
    }

    T activated[4];
    float sum_of_squares = 0.0f;
    for (uint element_index = 0u; element_index < 4u; ++element_index) {
        const uint channel = lane_channel_start + element_index;
        const vec<T, 4> channel_weights = *reinterpret_cast<const device vec<T, 4>*>(
            convolution_weight + channel * 4u);
        float tap_accumulator = 0.0f;
        for (uint tap = 0u; tap < 4u; ++tap) {
            tap_accumulator += float(tap_inputs[tap][element_index]) * float(channel_weights[tap]);
        }
        const T convolved = T(tap_accumulator);
        // Match MLX unary_ops.h Sigmoid bit-for-bit for both bfloat16 and
        // float16: `metal::precise::exp` returns `float`, so `y` and `1 - y`
        // stay float32 and round to `T` once before multiplying by `convolved`.
        const auto sigmoid_branch = 1 / (1 + metal::precise::exp(metal::abs(convolved)));
        const T sigmoid_value = T((convolved < T(0)) ? sigmoid_branch : 1 - sigmoid_branch);
        const T silu_value = convolved * sigmoid_value;
        activated[element_index] = silu_value;
        const float activated_value = float(silu_value);
        sum_of_squares += activated_value * activated_value;
    }

    if (is_query_head || is_key_head) {
        sum_of_squares = simd_sum(sum_of_squares);
        const float inverse_mean =
            metal::precise::rsqrt(sum_of_squares / float(DK) + RMS_NORM_EPSILON);
        const T scale = is_query_head ? query_scale : key_scale;
        vec<T, 4> scaled_output;
        for (uint element_index = 0u; element_index < 4u; ++element_index) {
            const T normalized = T(1) * T(float(activated[element_index]) * inverse_mean);
            scaled_output[element_index] = scale * normalized;
        }
        const size_t out_base = (size_t(row) * size_t(HK) + size_t(head)) * size_t(DK) + size_t(lane) * 4u;
        if (is_query_head) {
            *reinterpret_cast<device vec<T, 4>*>(queries + out_base) = scaled_output;
        } else {
            *reinterpret_cast<device vec<T, 4>*>(keys + out_base) = scaled_output;
        }
    } else {
        const size_t out_base = (size_t(row) * size_t(HV) + size_t(head)) * size_t(DV) + size_t(lane) * 4u;
        const vec<T, 4> value_output(activated[0], activated[1], activated[2], activated[3]);
        *reinterpret_cast<device vec<T, 4>*>(values + out_base) = value_output;
    }
