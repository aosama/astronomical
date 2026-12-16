// SPDX-License-Identifier: Apache-2.0
// Fused Flash-Next / Qwen 4 Layer-1 PLE n-gram lane gate + value modulation
// (issue #3175).
//
// Replaces the 10-op composed post-dot chain (`multiply_scalar(inv_sqrt_h) ->
// full(1e-6) -> abs -> maximum -> sqrt -> sign -> multiply -> sigmoid ->
// expand_dims -> multiply -> reshape`) with one zero-barrier Metal launch,
// while preserving MLX's exact `sum_axis` dot-product rounding bit for bit.
//
// @input raw_scores T
// @input values T
// @output gated_values T
// @template T typename
// @template H int
// @template L int
// @compile-with T=bfloat16_t H=2048 L=4
// @compile-with T=bfloat16_t H=2560 L=4
// @compile-with T=half H=2048 L=4
// @compile-with T=bfloat16_t H=256 L=4
// @contract qwen4_exp::ngram_lane_gate_kernel::ngram_lane_gate_kernel_tests
// @probe none, the model compares it with the composed steps when it loads (proven_lane_mixing_kernels)

    constexpr float MINIMUM_GATE_MAGNITUDE = 1e-6f;

    const uint col = thread_position_in_grid.x;
    const uint token_lane_index = thread_position_in_grid.y;
    if (col >= uint(H)) {
        return;
    }
    const uint token_index = token_lane_index / uint(L);
    const T sum_t = raw_scores[token_lane_index];
    const T inv_sqrt_h_t = static_cast<T>(
        metal::precise::divide(1.0f, metal::precise::sqrt(float(H)))
    );
    const T score_t = sum_t * inv_sqrt_h_t;
    const float score_f = float(score_t);
    const size_t out_index = size_t(token_lane_index) * size_t(H) + size_t(col);
    if (metal::isnan(score_f)) {
        gated_values[out_index] = static_cast<T>(NAN);
        return;
    }
    const T floor_t = static_cast<T>(MINIMUM_GATE_MAGNITUDE);
    const float abs_score = metal::abs(score_f);
    const float clamped = (abs_score >= float(floor_t)) ? abs_score : float(floor_t);
    const T root_t = static_cast<T>(metal::precise::sqrt(clamped));
    const T sign_t = (score_f > 0.0f) ? T(1.0f) : ((score_f < 0.0f) ? T(-1.0f) : T(0.0f));
    const T signed_root = sign_t * root_t;
    // Match MLX `Sigmoid::operator()` verbatim (`lane_mixing_gate.metal`) so
    // `bfloat16_t` and `half` match the composed path bit for bit.
    auto inv_term = 1 / (1 + metal::precise::exp(metal::abs(signed_root)));
    const T gate = (signed_root < T(0.0f)) ? inv_term : T(1.0f) - inv_term;
    const size_t val_index = size_t(token_index) * size_t(H) + size_t(col);
    gated_values[out_index] = gate * values[val_index];
