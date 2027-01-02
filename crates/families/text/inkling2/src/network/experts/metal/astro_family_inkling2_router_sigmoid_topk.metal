// SPDX-License-Identifier: Apache-2.0
// Single-simdgroup sigmoid + bias top-8 expert selection and score normalization
// for Inkling-2 MoE routing (`48` calls per forward pass, `E = 128`, `TOPK = 8`).
//
// Replaces 10 unfused MLX ops (`sigmoid + add + negative + argpartition + slice +
// take_along_axis + sum + add(eps) + divide + multiply` = 480 graph nodes and
// 48 `ArgPartition`/`Sum` serial GPU bubbles per forward pass) in one 32-thread
// warp per token with 0 B `alloca` and 0 B threadgroup SRAM.
//
// @input expert_logits float
// @input choice_bias float may-be-small
// @input route_scale float scalar
// @output expert_indices uint32_t
// @output expert_weights float
// @compile-with
// @contract inkling2 network::experts::router::router_tests
// @probe none, verified by GPU exactness contract against composed Router::route

    constexpr float ROUTER_EPS = 1.0e-20f;
    const uint lane = thread_index_in_simdgroup;
    const uint tok = threadgroup_position_in_grid.y;
    const uint t_count = uint(expert_logits_shape[0]);
    if (tok >= t_count) {
        return;
    }

    const device float* logits_row = expert_logits + (size_t)tok * 128u;

    const uint e0 = lane;
    const uint e1 = lane + 32u;
    const uint e2 = lane + 64u;
    const uint e3 = lane + 96u;

    const float s0 = 1.0f / (1.0f + metal::exp(metal::clamp(-logits_row[e0], -80.0f, 80.0f)));
    const float s1 = 1.0f / (1.0f + metal::exp(metal::clamp(-logits_row[e1], -80.0f, 80.0f)));
    const float s2 = 1.0f / (1.0f + metal::exp(metal::clamp(-logits_row[e2], -80.0f, 80.0f)));
    const float s3 = 1.0f / (1.0f + metal::exp(metal::clamp(-logits_row[e3], -80.0f, 80.0f)));

    float c0 = s0 + choice_bias[e0];
    float c1 = s1 + choice_bias[e1];
    float c2 = s2 + choice_bias[e2];
    float c3 = s3 + choice_bias[e3];

    uint chosen_idx = 0u;
    float chosen_score = 0.0f;

    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        // Local best among the 4 experts owned by this lane (smaller index wins ties).
        float best_c = c0;
        uint best_e = e0;
        float best_s = s0;
        if (c1 > best_c) { best_c = c1; best_e = e1; best_s = s1; }
        if (c2 > best_c) { best_c = c2; best_e = e2; best_s = s2; }
        if (c3 > best_c) { best_c = c3; best_e = e3; best_s = s3; }

        const float global_max = simd_max(best_c);
        const uint cand_e = (best_c == global_max) ? best_e : 0xFFFFFFFFu;
        const uint win_e = simd_min(cand_e);
        const float win_s = simd_sum((best_e == win_e) ? best_s : 0.0f);

        if (lane == k) {
            chosen_idx = win_e;
            chosen_score = win_s;
        }
        if (e0 == win_e) { c0 = -INFINITY; }
        if (e1 == win_e) { c1 = -INFINITY; }
        if (e2 == win_e) { c2 = -INFINITY; }
        if (e3 == win_e) { c3 = -INFINITY; }
    }

    const float score_total = simd_sum((lane < 8u) ? chosen_score : 0.0f) + ROUTER_EPS;
    if (lane < 8u) {
        const size_t out_pos = (size_t)tok * 8u + (size_t)lane;
        expert_indices[out_pos] = chosen_idx;
        expert_weights[out_pos] = (chosen_score / score_total) * route_scale;
    }
