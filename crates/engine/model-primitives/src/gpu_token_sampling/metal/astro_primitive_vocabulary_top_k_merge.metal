// The merge pass of a chunked top-k: every chunk's best K and chunk logsumexp
// of a row in; the row's best K token ids, float32 logits, full-vocabulary
// probabilities, and row logsumexp out. One threadgroup a row.
//
// @body astro_primitive_vocabulary_top_k_body.metal
// @input chunk_values float
// @input chunk_ids uint32_t
// @input chunk_logsumexp float
// @output token_ids uint32_t
// @output values float
// @output full_vocab_probs float
// @output row_logsumexp float
// @template K int
// @template V int
// @template C int
// @template NEED_LSE int
// @compile-with K=20 V=248320 C=32 NEED_LSE=0
// @compile-with K=20 V=248320 C=32 NEED_LSE=1
// @compile-with K=32 V=248320 C=8 NEED_LSE=1
// @compile-with K=40 V=248320 C=8 NEED_LSE=1
// @compile-with K=64 V=248320 C=8 NEED_LSE=1
// @compile-with K=16 V=33792 C=8 NEED_LSE=0
// @compile-with K=1 V=8 C=1 NEED_LSE=1
// @contract model-primitives gpu_token_sampling::vocabulary_top_k_tests
// @probe none, it uses no matrix units or other chip feature a probe would need to prove

    static_assert(C <= 32, "chunk merge reduces logsumexp within one 32-lane simdgroup");
    const uint row = threadgroup_position_in_grid.y;
    constexpr uint CANDIDATES = C * K;
    const auto row_values = chunk_values + (size_t)row * CANDIDATES;
    const auto row_ids = chunk_ids + (size_t)row * CANDIDATES;
    #define COMPUTE_LOGSUMEXP 0
    #define CANDIDATE_VALUE(index) row_values[index]
    #define CANDIDATE_ID(index) row_ids[index]
    #define REDUCE_CHUNK_LOGSUMEXP(out_max, out_log_sum) { \
        if (NEED_LSE != 0) { \
            const float c_lse = lane < uint(C) ? chunk_logsumexp[(size_t)row * C + lane] : -INFINITY; \
            const float max_lse = simd_max(c_lse); \
            const float sum_exp = simd_sum( \
                (max_lse > -INFINITY && c_lse > -INFINITY) ? exp(c_lse - max_lse) : 0.0f); \
            (out_max) = max_lse; \
            (out_log_sum) = (max_lse > -INFINITY && sum_exp > 0.0f) ? log(sum_exp) : INFINITY; \
            if (lane == 0) { \
                row_logsumexp[row] = \
                    (max_lse > -INFINITY && sum_exp > 0.0f) ? max_lse + (out_log_sum) : -INFINITY; \
            } \
        } else if (lane == 0) { \
            row_logsumexp[row] = 0.0f; \
        } \
    }
    #define WRITE_BEST(round, value, id, row_max, row_log_sum) { \
        const size_t output_offset = (size_t)row * K + (round); \
        token_ids[output_offset] = (id); \
        values[output_offset] = (value); \
        full_vocab_probs[output_offset] = \
            (NEED_LSE != 0 && (row_max) > -INFINITY && (value) > -INFINITY) \
                ? exp(((value) - (row_max)) - (row_log_sum)) \
                : 0.0f; \
    }
