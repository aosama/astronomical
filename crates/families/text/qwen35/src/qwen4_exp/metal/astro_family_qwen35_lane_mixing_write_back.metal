// The write-back of a Flash-Next / Qwen4 lane mixer in one launch:
// lanes + block_output * lane_weights, each lane of a row receiving its
// weight's share of the block's output, rounded to bfloat16 where the
// composed steps round. Uses true 64-bit vec<T, 4> loads/stores when VEC == 4
// (H % 4 == 0) with 256-thread threadgroups for near-peak DRAM bandwidth.
//
// @input lanes T
// @input block_output T
// @input lane_weights T may-be-small
// @output written_lanes T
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

    const uint feature_base = thread_position_in_grid.x * uint(VEC);
    const uint row = thread_position_in_grid.y;
    const uint lane = feature_base / uint(H);
    const uint hidden_base = feature_base - lane * uint(H);
    const T lane_weight = lane_weights[row * uint(L) + lane];
    const uint block_row_base = row * uint(H) + hidden_base;
    const uint lane_row_base = row * uint(L) * uint(H) + feature_base;
    if constexpr (VEC == 4) {
        const auto block_vec = *(const device vec<T, 4>*)(block_output + block_row_base);
        const auto lane_vec = *(const device vec<T, 4>*)(lanes + lane_row_base);
        vec<T, 4> out_vec;
        for (uint lane_elem = 0; lane_elem < 4; ++lane_elem) {
            const T injected = block_vec[lane_elem] * lane_weight;
            out_vec[lane_elem] = lane_vec[lane_elem] + injected;
        }
        *(device vec<T, 4>*)(written_lanes + lane_row_base) = out_vec;
    } else {
        const T injected = block_output[block_row_base] * lane_weight;
        written_lanes[lane_row_base] = lanes[lane_row_base] + injected;
    }
