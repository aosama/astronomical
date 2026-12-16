// The K best of candidates [0, CANDIDATES), read through CANDIDATE_VALUE(index)
// and CANDIDATE_ID(index) and written through
// WRITE_BEST(round, value, id, row_max, row_log_sum) by the first simdgroup;
// each top-k kernel defines these macros ahead of it.
// When COMPUTE_LOGSUMEXP != 0 and NEED_LSE != 0, the same single pass also
// accumulates the exact float32 online logsumexp across all CANDIDATES without
// allocating or re-scanning a full-vocabulary softmax tensor (#3177).

    constexpr uint THREADS = 256;
    constexpr uint SIMDGROUPS = THREADS / 32;
    const uint thread_index = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint simdgroup = simdgroup_index_in_threadgroup;

    float best_values[K];
    uint best_ids[K];
    for (int slot = 0; slot < K; ++slot) {
        best_values[slot] = -INFINITY;
        best_ids[slot] = 0xFFFFFFFFu;
    }
#if COMPUTE_LOGSUMEXP
    float local_max = -INFINITY;
    float local_sum = 0.0f;
#endif
    for (uint index = thread_index; index < CANDIDATES; index += THREADS) {
        const float value = CANDIDATE_VALUE(index);
        const uint token = CANDIDATE_ID(index);
#if COMPUTE_LOGSUMEXP
        if (NEED_LSE != 0) {
            if (value > local_max) {
                local_sum = (local_max > -INFINITY ? local_sum * exp(local_max - value) : 0.0f) + 1.0f;
                local_max = value;
            } else if (value > -INFINITY) {
                local_sum += exp(value - local_max);
            }
        }
#endif
        if (value < best_values[K - 1] ||
            (value == best_values[K - 1] && token > best_ids[K - 1])) {
            continue;
        }
        int slot = K - 1;
        while (slot > 0 && (value > best_values[slot - 1] ||
               (value == best_values[slot - 1] && token < best_ids[slot - 1]))) {
            best_values[slot] = best_values[slot - 1];
            best_ids[slot] = best_ids[slot - 1];
            --slot;
        }
        best_values[slot] = value;
        best_ids[slot] = token;
    }

    threadgroup float simdgroup_values[THREADS / 32 * K];
    threadgroup uint simdgroup_ids[THREADS / 32 * K];
#if COMPUTE_LOGSUMEXP
    threadgroup float simdgroup_lse_max[SIMDGROUPS];
    threadgroup float simdgroup_lse_sum[SIMDGROUPS];
    if (NEED_LSE != 0) {
        const float sg_max = simd_max(local_max);
        const float sg_term = (sg_max > -INFINITY && local_max > -INFINITY)
            ? local_sum * exp(local_max - sg_max)
            : 0.0f;
        const float sg_sum = simd_sum(sg_term);
        if (lane == 0) {
            simdgroup_lse_max[simdgroup] = sg_max;
            simdgroup_lse_sum[simdgroup] = sg_sum;
        }
    }
#endif
    int head = 0;
    for (int round = 0; round < K; ++round) {
        const float candidate = head < K ? best_values[head] : -INFINITY;
        const uint candidate_id = head < K ? best_ids[head] : 0xFFFFFFFFu;
        const float round_best = simd_max(candidate);
        const uint round_id = simd_min(candidate == round_best ? candidate_id : 0xFFFFFFFFu);
        if (candidate == round_best && candidate_id == round_id) {
            ++head;
        }
        if (lane == 0) {
            simdgroup_values[simdgroup * K + round] = round_best;
            simdgroup_ids[simdgroup * K + round] = round_id;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup != 0) {
        return;
    }
    float final_max = 0.0f;
    float final_log_sum = 0.0f;
#if COMPUTE_LOGSUMEXP
    if (NEED_LSE != 0) {
        const float g_max_cand = lane < SIMDGROUPS ? simdgroup_lse_max[lane] : -INFINITY;
        const float g_sum_cand = lane < SIMDGROUPS ? simdgroup_lse_sum[lane] : 0.0f;
        const float row_max = simd_max(g_max_cand);
        const float row_term = (row_max > -INFINITY && g_max_cand > -INFINITY)
            ? g_sum_cand * exp(g_max_cand - row_max)
            : 0.0f;
        const float row_sum = simd_sum(row_term);
        final_max = row_max;
        final_log_sum = (row_max > -INFINITY && row_sum > 0.0f) ? log(row_sum) : INFINITY;
        const float final_lse =
            (row_max > -INFINITY && row_sum > 0.0f) ? row_max + final_log_sum : -INFINITY;
        if (lane == 0) {
            WRITE_LOGSUMEXP(final_lse);
        }
    } else if (lane == 0) {
        WRITE_LOGSUMEXP(0.0f);
    }
#else
    REDUCE_CHUNK_LOGSUMEXP(final_max, final_log_sum);
#endif
    head = 0;
    for (int round = 0; round < K; ++round) {
        const bool lane_has_list = lane < SIMDGROUPS && head < K;
        const float candidate = lane_has_list ? simdgroup_values[lane * K + head] : -INFINITY;
        const uint candidate_id = lane_has_list ? simdgroup_ids[lane * K + head] : 0xFFFFFFFFu;
        const float round_best = simd_max(candidate);
        const uint round_id = simd_min(candidate == round_best ? candidate_id : 0xFFFFFFFFu);
        if (candidate == round_best && candidate_id == round_id) {
            ++head;
        }
        if (lane == 0) {
            WRITE_BEST(round, round_best, round_id, final_max, final_log_sum);
        }
    }
