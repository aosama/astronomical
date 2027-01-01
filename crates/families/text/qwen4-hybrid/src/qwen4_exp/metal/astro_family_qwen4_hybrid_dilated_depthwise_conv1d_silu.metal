// Fused dilated depthwise 1D convolution + SiLU for Qwen4 / Flash-Next
// n-gram layers, replacing MLX's general-purpose conv1d fallback (groups == C)
// and separate SiLU launch.
//
// Input is [1, L_out + (K - 1) * DIL, C], weight is [C, K, 1] in T, output is
// [1, L_out, C] in T. Accumulates taps in float32, rounds to T as MLX conv1d
// does, and applies MLX's exact Sigmoid::operator() for bit-exact SiLU.
//
// @input conv_input T
// @input conv_weight T
// @output conv_output T
// @template T typename
// @template C int
// @template K int
// @template DIL int
// @compile-with T=bfloat16_t C=8192 K=4 DIL=3
// @compile-with T=bfloat16_t C=10240 K=4 DIL=3
// @compile-with T=bfloat16_t C=5 K=4 DIL=3
// @contract direct_mlx::fused_lane_mixing
// @probe none, the model compares it with the composed steps when it loads (enable_fused_lane_mixing)

    const uint channel = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y;
    float dot_product = 0.0f;
    for (uint tap = 0; tap < uint(K); ++tap) {
        const uint input_row = row + tap * uint(DIL);
        dot_product += float(conv_input[input_row * uint(C) + channel])
            * float(conv_weight[channel * uint(K) + tap]);
    }
    const T convolved_value = T(dot_product);
    auto y = 1 / (1 + metal::precise::exp(metal::abs(convolved_value)));
    const T sigmoid_value = (convolved_value < 0) ? y : 1 - y;
    conv_output[row * uint(C) + channel] = convolved_value * sigmoid_value;
