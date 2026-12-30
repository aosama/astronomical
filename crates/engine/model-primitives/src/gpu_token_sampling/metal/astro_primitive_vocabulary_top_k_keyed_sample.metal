// Chunked top-k merge fused with top-p nucleus truncation, temperature scaling,
// and exact splitmix64 keyed Gumbel-max sampling (#3645). Replaces the multi-op
// top_p_mask + tempered softmax + host keyed_sample pipeline with a single
// epilogue inside the top-k merge threadgroup, outputting [rows] uint32 picks.
//
// @header astro_primitive_keyed_gumbel.h
// @body astro_primitive_vocabulary_top_k_body.metal
// @input chunk_values float
// @input chunk_ids uint32_t
// @input chunk_logsumexp float
// @input row_next_positions uint32_t may-be-small
// @input seed_words uint32_t always-small
// @input sampling_params float always-small
// @output picked_token_ids uint32_t
// @template K int
// @template V int
// @template C int
// @template NEED_LSE int
// @compile-with K=20 V=248320 C=32 NEED_LSE=1
// @compile-with K=32 V=248320 C=8 NEED_LSE=1
// @compile-with K=64 V=248320 C=8 NEED_LSE=1
// @compile-with K=1 V=248320 C=32 NEED_LSE=0
// @compile-with K=4 V=64 C=1 NEED_LSE=1
// @contract model-primitives gpu_token_sampling::vocabulary_top_k_tests
// @probe none, it uses no matrix units or other chip feature a probe would need to prove

    static_assert(C <= 32, "chunk merge reduces logsumexp within one 32-lane simdgroup");
    const uint row = threadgroup_position_in_grid.y;
    constexpr uint CANDIDATES = C * K;
    const auto row_values = chunk_values + (size_t)row * CANDIDATES;
    const auto row_ids = chunk_ids + (size_t)row * CANDIDATES;

    threadgroup float top_val[K];
    threadgroup uint top_id[K];
    threadgroup float top_prob[K];
    threadgroup float sg0_prob_sum;
    threadgroup float sg_best_score[2];
    threadgroup uint sg_best_token[2];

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
        } else { \
            (out_max) = 0.0f; \
            (out_log_sum) = 0.0f; \
        } \
    }
    #define WRITE_BEST(round, value, id, row_max, row_log_sum) { \
        top_val[round] = (value); \
        top_id[round] = (id); \
        top_prob[round] = \
            (NEED_LSE != 0 && (row_max) > -INFINITY && (value) > -INFINITY) \
                ? exp(((value) - (row_max)) - (row_log_sum)) \
                : 0.0f; \
    }
    #define FINISH_TOP_K_ROW { \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        const float p_val = (thread_index < uint(K)) ? top_prob[thread_index] : 0.0f; \
        const float sg_excl = metal::simd_prefix_exclusive_sum(p_val); \
        if (simdgroup == 0u) { \
            const float sg0_total = metal::simd_sum(p_val); \
            if (lane == 0u) { sg0_prob_sum = sg0_total; } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (simdgroup < 2u) { \
            const float excl_mass = (simdgroup == 0u) ? sg_excl : (sg0_prob_sum + sg_excl); \
            const float inv_temp = sampling_params[0]; \
            const float top_p = sampling_params[1]; \
            const bool in_nucleus = (thread_index < uint(K)) \
                && (top_id[thread_index] != 0xFFFFFFFFu) \
                && (thread_index == 0u || top_p <= 0.0f || top_p >= 1.0f || excl_mass < top_p); \
            float score = -INFINITY; \
            uint cand_token = 0xFFFFFFFFu; \
            if (in_nucleus) { \
                cand_token = top_id[thread_index]; \
                const float logit = top_val[thread_index]; \
                if (isfinite(logit)) { \
                    if (inv_temp <= 0.0f) { \
                        score = logit; \
                    } else { \
                        const ulong seed = ulong(seed_words[0]) | (ulong(seed_words[1]) << 32); \
                        const ulong next_pos = ulong(row_next_positions[row]); \
                        score = logit * inv_temp + keyed_gumbel_f32(seed, next_pos, cand_token); \
                    } \
                } \
            } \
            const float sg_max_s = metal::simd_max(score); \
            const uint sg_win_t = metal::simd_min(score == sg_max_s ? cand_token : 0xFFFFFFFFu); \
            if (lane == 0u) { \
                sg_best_score[simdgroup] = sg_max_s; \
                sg_best_token[simdgroup] = sg_win_t; \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (thread_index == 0u) { \
            float best_s = sg_best_score[0]; \
            uint best_t = sg_best_token[0]; \
            if (K > 32 && (sg_best_score[1] > best_s \
                || (sg_best_score[1] == best_s && sg_best_token[1] < best_t))) { \
                best_t = sg_best_token[1]; \
            } \
            picked_token_ids[row] = (best_t != 0xFFFFFFFFu) ? best_t : top_id[0]; \
        } \
    }
