// Single-pass coalesced interleaved softcapped SwiGLU for Inkling-2 MoE experts.
//
// Reads interleaved `(gate, up)` pairs `[rows, 2 * width]` once, computes
// `gate_cap * tanh(gate / gate_cap) * sigmoid(gate) * up_cap * tanh(up / up_cap)`
// in float32 registers, and writes `[rows, width]` once — eliminating 14 unfused
// MLX elementwise/stride/cast ops (~4.5 ms/layer on T=1024 prefill and 672 graph
// nodes per decode token).
//
// @input gate_and_up T
// @input gate_softcap float scalar
// @input up_softcap float scalar
// @output activated T
// @template T typename
// @compile-with T=bfloat16_t
// @compile-with T=float16_t
// @compile-with T=float
// @contract inkling2 network::experts::softcapped_swiglu_kernel::softcapped_swiglu_kernel_tests
// @probe none, verified by GPU exactness contract against composed softcapped_swiglu

    const uint idx = thread_position_in_grid.x;
    const size_t total =
        (size_t)gate_and_up_shape[0]
        * (size_t)gate_and_up_shape[1]
        * ((size_t)gate_and_up_shape[2] / 2u);
    if ((size_t)idx >= total) {
        return;
    }
    const size_t pair_base = (size_t)idx * 2u;
    const float g = float(gate_and_up[pair_base]);
    const float u = float(gate_and_up[pair_base + 1u]);
    const float cg = gate_softcap * metal::tanh(metal::clamp(g / gate_softcap, -12.0f, 12.0f));
    const float cu = up_softcap * metal::tanh(metal::clamp(u / up_softcap, -12.0f, 12.0f));
    const float sig = 1.0f / (1.0f + metal::exp(metal::clamp(-g, -80.0f, 80.0f)));
    activated[idx] = T(cg * sig * cu);
