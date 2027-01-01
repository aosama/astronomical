// Fused lane-mixing read for Qwen4 / Flash-Next hyper-connections:
// mean_l(sigmoid(raw_weights[r, l, h]) * normalized[r, l, h]) in one launch.
//
// Uses MLX's exact Sigmoid::operator() so bfloat16 rounding matches bit for
// bit, with 64-bit vec<T, 4> loads/stores when VEC == 4 (H % 4 == 0).
//
// @input raw_weights T
// @input normalized T
// @output block_input T
// @template T typename
// @template H int
// @template L int
// @template VEC int
// @compile-with T=bfloat16_t H=2048 L=4 VEC=4
// @compile-with T=bfloat16_t H=2560 L=4 VEC=4
// @compile-with T=bfloat16_t H=5 L=2 VEC=1
// @compile-with T=bfloat16_t H=4 L=1 VEC=4
// @contract direct_mlx::fused_lane_mixing
// @probe none, the model compares it with the composed steps when it loads (enable_fused_lane_mixing)

    const uint hidden_base = thread_position_in_grid.x * uint(VEC);
    const uint row = thread_position_in_grid.y;
    const uint row_base = row * uint(L) * uint(H) + hidden_base;
    const uint out_base = row * uint(H) + hidden_base;
    const T inverse_lanes = T(1.0f / float(L));
    if constexpr (VEC == 4) {
        vec<T, 4> lane_sum = vec<T, 4>(T(0.0f));
        for (uint lane = 0; lane < uint(L); ++lane) {
            const uint element_base = row_base + lane * uint(H);
            const auto raw_vec = *(const device vec<T, 4>*)(raw_weights + element_base);
            const auto norm_vec = *(const device vec<T, 4>*)(normalized + element_base);
            for (uint lane_elem = 0; lane_elem < 4; ++lane_elem) {
                const T raw = raw_vec[lane_elem];
                auto y = 1 / (1 + metal::precise::exp(metal::abs(raw)));
                const T weight = (raw < 0) ? y : 1 - y;
                const T weighted = weight * norm_vec[lane_elem];
                lane_sum[lane_elem] = lane_sum[lane_elem] + weighted;
            }
        }
        vec<T, 4> out_vec;
        for (uint lane_elem = 0; lane_elem < 4; ++lane_elem) {
            out_vec[lane_elem] = lane_sum[lane_elem] * inverse_lanes;
        }
        *(device vec<T, 4>*)(block_input + out_base) = out_vec;
    } else {
        T lane_sum = T(0.0f);
        for (uint lane = 0; lane < uint(L); ++lane) {
            const uint element = row_base + lane * uint(H);
            const T raw = raw_weights[element];
            auto y = 1 / (1 + metal::precise::exp(metal::abs(raw)));
            const T weight = (raw < 0) ? y : 1 - y;
            const T weighted = weight * normalized[element];
            lane_sum = lane_sum + weighted;
        }
        block_input[out_base] = lane_sum * inverse_lanes;
    }
