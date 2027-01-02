// SPDX-License-Identifier: Apache-2.0
// Single-pass float32-accumulated weighted sum across `TOPK` routed experts:
// `[T, TOPK, H]` (`T`) * `[T, TOPK]` (`float32`) -> `[1, T, H]` (`T`).
//
// Replaces 6 unfused ops (`widened + expand_dims + multiply + sum_axis +
// narrowed + reshape`) x 48 layer visits = 288 graph nodes per decode/verify
// step while preserving deterministic slot-order float32 accumulation.
//
// @input expert_outputs T
// @input expert_weights float may-be-small
// @output mixture T
// @template T typename
// @compile-with T=bfloat16_t
// @compile-with T=float16_t
// @contract inkling2 network::experts::grouped_fp_moe_kernels::grouped_fp_moe_kernels_tests
// @probe none, verified by GPU exactness contract against composed expert_mixture

    const uint hidden_idx = thread_position_in_grid.x;
    const uint tok = thread_position_in_grid.y;
    const uint t_count = uint(expert_outputs_shape[0]);
    const uint top_k = uint(expert_outputs_shape[1]);
    const uint hidden = uint(expert_outputs_shape[2]);
    if (tok >= t_count || hidden_idx >= hidden) {
        return;
    }

    const size_t tok_base = (size_t)tok * (size_t)top_k;
    float acc = 0.0f;
    for (uint s = 0u; s < top_k; ++s) {
        const float w = expert_weights[tok_base + (size_t)s];
        const float v = float(expert_outputs[(tok_base + (size_t)s) * (size_t)hidden + (size_t)hidden_idx]);
        acc = fma(v, w, acc);
    }
    mixture[(size_t)tok * (size_t)hidden + (size_t)hidden_idx] = T(acc);
