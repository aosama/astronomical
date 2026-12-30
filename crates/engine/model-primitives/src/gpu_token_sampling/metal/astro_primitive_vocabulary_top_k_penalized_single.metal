// Single-pass top-k + optional ancestor-aware repetition penalty + top-p +
// temperature + splitmix64 keyed Gumbel-max sampling for narrow vocabularies
// (< 8,192 tokens, where a single threadgroup per row beats chunking, #3645).
//
// @header astro_primitive_keyed_gumbel.h
// @body astro_primitive_vocabulary_top_k_body.metal
// @input logits bfloat16_t|float16_t|float
// @input seen_bitset uint32_t may-be-small
// @input tree_token_ids uint32_t may-be-small
// @input row_ancestor_masks uint32_t may-be-small
// @input penalty_params float always-small
// @input row_next_positions uint32_t may-be-small
// @input seed_words uint32_t always-small
// @input sampling_params float always-small
// @output picked_token_ids uint32_t
// @template K int
// @template V int
// @template NEED_LSE int
// @template USE_PENALTY int
// @compile-with K=20 V=4096 NEED_LSE=1 USE_PENALTY=0
// @compile-with K=20 V=4096 NEED_LSE=1 USE_PENALTY=1
// @compile-with K=1 V=64 NEED_LSE=0 USE_PENALTY=1
// @compile-with K=4 V=8 NEED_LSE=1 USE_PENALTY=1
// @contract model-primitives gpu_token_sampling::vocabulary_top_k_tests
// @probe none, it uses no matrix units or other chip feature a probe would need to prove

    const uint row = threadgroup_position_in_grid.y;
    constexpr uint CANDIDATES = V;
    const auto row_logits = logits + (size_t)row * V;

    threadgroup uint row_ancestors[32];
    threadgroup uint row_ancestor_count;
    if (USE_PENALTY != 0) {
        if (thread_position_in_threadgroup.x == 0u) {
            const uint mask = row_ancestor_masks[row];
            const uint tree_len = uint(tree_token_ids_shape[0]);
            uint count = 0u;
            for (uint a = 0u; a < tree_len && a < 32u; ++a) {
                if ((mask & (1u << a)) != 0u) {
                    row_ancestors[count++] = tree_token_ids[a];
                }
            }
            row_ancestor_count = count;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint ancestor_count = (USE_PENALTY != 0) ? row_ancestor_count : 0u;
    const uint bitset_word_count = (USE_PENALTY != 0) ? uint(seen_bitset_shape[0]) : 0u;
    const float rep_penalty = penalty_params[0];
    const float inv_rep_penalty = penalty_params[1];

    threadgroup float top_val[K];
    threadgroup uint top_id[K];
    threadgroup float top_prob[K];
    threadgroup float sg0_prob_sum;
    threadgroup float sg_best_score[2];
    threadgroup uint sg_best_token[2];

    #define COMPUTE_LOGSUMEXP 1
    #define CANDIDATE_VALUE(index) ((USE_PENALTY != 0) \
        ? apply_ancestor_repetition_penalty( \
            float(row_logits[index]), (index), seen_bitset, bitset_word_count, \
            row_ancestors, ancestor_count, rep_penalty, inv_rep_penalty) \
        : float(row_logits[index]))
    #define CANDIDATE_ID(index) (index)
    #define WRITE_LOGSUMEXP(lse) { (void)(lse); }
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
