// SPDX-License-Identifier: Apache-2.0
// Single-pass fused message-gate apply for Inkling-2 looped core passes
// (`96` calls per forward pass).
//
// Reads concatenated `[forget_logits, gain_logits]` (`[1, T, 2*H]`), `stream`,
// and `message` (`[1, T, H]` each) in float32, computing
// `(1 - tanh(forget)) * stream + tanh(gain) * message` in one coalesced pass
// — eliminating 96 separate `Matmul` launches and 576 elementwise nodes.
//
// @input forget_and_gain float
// @input stream float
// @input message float
// @output gated float
// @compile-with
// @contract inkling2 network::message_gate::message_gate_tests
// @probe none, verified by GPU exactness contract against composed MessageGate::apply

    const uint ch = thread_position_in_grid.x;
    const uint tok = thread_position_in_grid.y;
    const uint t_count = uint(stream_shape[1]);
    const uint hidden = uint(stream_shape[2]);
    if (tok >= t_count || ch >= hidden) {
        return;
    }

    const size_t idx = (size_t)tok * (size_t)hidden + (size_t)ch;
    const size_t fg_base = (size_t)tok * (size_t)(hidden * 2u);
    const float fg = metal::tanh(metal::clamp(forget_and_gain[fg_base + (size_t)ch], -12.0f, 12.0f));
    const float gn = metal::tanh(metal::clamp(forget_and_gain[fg_base + (size_t)hidden + (size_t)ch], -12.0f, 12.0f));
    gated[idx] = fma(1.0f - fg, stream[idx], gn * message[idx]);
