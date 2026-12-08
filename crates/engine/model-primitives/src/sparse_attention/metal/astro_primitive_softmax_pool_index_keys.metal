// Learned per-layer probe Softmax Pool for sparse attention block index keys
// (`Design 3`, issue #3076).
//
// Computes w_ij = softmax_{j in [0, COMPRESS)}(dot(probe_query, k_{i*C+j}) * inv_sqrt_d)
// and pooled_keys[b, i, d] = sum_{j=0}^{COMPRESS-1} w_ij * raw_keys[b, i*C+j, d]
// over non-overlapping complete `COMPRESS`-token windows (`complete_blocks = T / COMPRESS`).
// Unfinished trailing tokens (`T % COMPRESS`) are strictly never read to preserve
// strict causality during prefill and decode.
//
// @input raw_keys T
// @input probe_query T
// @input inv_sqrt_d float scalar
// @output pooled_keys T
// @template T typename
// @template D int
// @template COMPRESS int
// @compile-with T=bfloat16_t D=64 COMPRESS=4
// @compile-with T=bfloat16_t D=128 COMPRESS=4
// @compile-with T=bfloat16_t D=256 COMPRESS=4
// @compile-with T=float16_t D=128 COMPRESS=4
// @compile-with T=float D=64 COMPRESS=4
// @compile-with T=bfloat16_t D=128 COMPRESS=16
// @contract sparse_attention::softmax_pool_tests
// @probe none, it uses no matrix units or other chip feature a probe would need to prove

    constexpr uint ELEMS = uint(D) / 32u;
    const uint lane = thread_position_in_threadgroup.x;
    const uint block_index = threadgroup_position_in_grid.y;
    const uint batch_index = threadgroup_position_in_grid.z;

    const uint total_tokens = uint(raw_keys_shape[1]);
    const uint complete_blocks = total_tokens / uint(COMPRESS);
    if (block_index >= complete_blocks) {
        return;
    }

    float probe_reg[ELEMS];
    float acc[ELEMS];
    const uint lane_col_base = lane * ELEMS;
    #pragma unroll
    for (uint e = 0u; e < ELEMS; ++e) {
        probe_reg[e] = float(probe_query[lane_col_base + e]) * inv_sqrt_d;
        acc[e] = 0.0f;
    }

    const uint batch_token_base = batch_index * total_tokens;
    const uint window_start_token = block_index * uint(COMPRESS);

    float scores[COMPRESS];
    float max_score = -INFINITY;
    for (int sub = 0; sub < COMPRESS; ++sub) {
        const uint key_row_base = (batch_token_base + window_start_token + uint(sub)) * uint(D) + lane_col_base;
        float dot = 0.0f;
        #pragma unroll
        for (uint e = 0u; e < ELEMS; ++e) {
            dot = metal::fma(probe_reg[e], float(raw_keys[key_row_base + e]), dot);
        }
        const float score = metal::simd_sum(dot);
        scores[sub] = score;
        max_score = metal::max(max_score, score);
    }

    float weight_sum = 0.0f;
    float weights[COMPRESS];
    for (int sub = 0; sub < COMPRESS; ++sub) {
        const float exp_weight = metal::exp(scores[sub] - max_score);
        weights[sub] = exp_weight;
        weight_sum += exp_weight;
    }
    const float inv_weight_sum = (weight_sum > 0.0f) ? (1.0f / weight_sum) : 0.0f;

    for (int sub = 0; sub < COMPRESS; ++sub) {
        const float norm_weight = weights[sub] * inv_weight_sum;
        const uint key_row_base = (batch_token_base + window_start_token + uint(sub)) * uint(D) + lane_col_base;
        #pragma unroll
        for (uint e = 0u; e < ELEMS; ++e) {
            acc[e] = metal::fma(norm_weight, float(raw_keys[key_row_base + e]), acc[e]);
        }
    }

    const uint out_row_base = (batch_index * complete_blocks + block_index) * uint(D) + lane_col_base;
    #pragma unroll
    for (uint e = 0u; e < ELEMS; ++e) {
        pooled_keys[out_row_base + e] = T(acc[e]);
    }
