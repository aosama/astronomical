// Fused float32 sigmoid output gate for Qwen4 / Flash-Next gated delta layers:
// T(float(normalized_output) * sigmoid(float(output_gate))) in one launch.
//
// Uses MLX's exact float32 Sigmoid::operator() for bit-for-bit parity and true
// 64-bit vec<T, 4> loads/stores when VEC == 4 (W % 4 == 0).
//
// @input normalized_output T
// @input output_gate T
// @output gated_output T
// @template T typename
// @template VEC int
// @compile-with T=bfloat16_t VEC=4
// @compile-with T=bfloat16_t VEC=1
// @contract direct_mlx::fused_lane_mixing
// @probe none, the model compares it with the composed steps when it loads (enable_fused_lane_mixing)

    const uint element_base = thread_position_in_grid.x * uint(VEC);
    if constexpr (VEC == 4) {
        const auto norm_vec = *(const device vec<T, 4>*)(normalized_output + element_base);
        const auto gate_vec = *(const device vec<T, 4>*)(output_gate + element_base);
        vec<T, 4> out_vec;
        for (uint lane_elem = 0; lane_elem < 4; ++lane_elem) {
            const float gate_value = float(gate_vec[lane_elem]);
            const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(gate_value)));
            const float sigmoid_value = (gate_value < 0.0f) ? y : 1.0f - y;
            out_vec[lane_elem] = T(float(norm_vec[lane_elem]) * sigmoid_value);
        }
        *(device vec<T, 4>*)(gated_output + element_base) = out_vec;
    } else {
        const float gate_value = float(output_gate[element_base]);
        const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(gate_value)));
        const float sigmoid_value = (gate_value < 0.0f) ? y : 1.0f - y;
        gated_output[element_base] = T(float(normalized_output[element_base]) * sigmoid_value);
    }
