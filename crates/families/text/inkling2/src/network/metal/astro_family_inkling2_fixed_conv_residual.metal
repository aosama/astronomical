// SPDX-License-Identifier: Apache-2.0
// Single-pass depthwise fixed causal convolution + residual + variance rescale
// for Inkling-2 (`176` calls per forward pass: 40*2 K/V + 48 post-attn + 48
// post-expert).
//
// Replaces 7 unfused MLX ops (`narrowed + conv1d + widened + widened + add +
// divide + narrowed` = 1,232 graph nodes per forward pass) in one coalesced
// pass. Because `causal_window` is `[1, (K_conv - 1) + T, C]`, the current
// token's residual row already sits at `causal_window[t + K_conv - 1, c]`.
//
// @input causal_window T
// @input kernel_weights T
// @input inv_variance_scale float scalar
// @output convolved T
// @template T typename
// @compile-with T=bfloat16_t
// @compile-with T=float16_t
// @compile-with T=float
// @contract inkling2 network::short_convolution::short_convolution_tests
// @probe none, verified by GPU exactness contract against composed FixedConvolution

    const uint ch = thread_position_in_grid.x;
    const uint tok = thread_position_in_grid.y;
    const uint k_conv = uint(kernel_weights_shape[1]);
    const uint win_len = uint(causal_window_shape[1]);
    const uint channels = uint(causal_window_shape[2]);
    const uint t_count = win_len - (k_conv - 1u);
    if (tok >= t_count || ch >= channels) {
        return;
    }

    const size_t k_base = (size_t)ch * (size_t)k_conv;
    float conv_acc = 0.0f;
    for (uint tap = 0u; tap < k_conv; ++tap) {
        const float x_v = float(causal_window[((size_t)(tok + tap) * (size_t)channels) + (size_t)ch]);
        const float w_v = float(kernel_weights[k_base + (size_t)tap]);
        conv_acc = fma(x_v, w_v, conv_acc);
    }
    // Match MLX `conv1d` compact output rounding before the float32 residual add.
    const float conv_rounded = float(T(conv_acc));
    const float residual = float(causal_window[((size_t)(tok + k_conv - 1u) * (size_t)channels) + (size_t)ch]);
    convolved[(size_t)tok * (size_t)channels + (size_t)ch] = T((conv_rounded + residual) * inv_variance_scale);
