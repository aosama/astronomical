// The K best of candidates [0, CANDIDATES), read through CANDIDATE_VALUE(index)
// and CANDIDATE_ID(index) and written through
// WRITE_BEST(round, value, id, row_max, row_log_sum). Each top-k kernel defines
// these macros ahead of it.
//
// Algorithm (#2657, zero stack allocas for 1 <= K <= 64):
// 1. Single scan in scalar registers: every thread tracks its top-3 pairs
//    (v0/id0, v1/id1, v2/id2) — six GPRs, zero thread-local `alloca` arrays
//    (the earlier `float best_values[K]; uint best_ids[K]` spilled to stack
//    and hit a 3x occupancy cliff at K=32, making K=32 slower than MLX
//    argpartition). When COMPUTE_LOGSUMEXP != 0 and NEED_LSE != 0, the same
//    pass accumulates exact float32 online logsumexp across all CANDIDATES
//    (#3177).
// 2. Exact lower-bound threshold: all 256 threads' top-1 pairs are bitonic-
//    sorted descending in threadgroup memory; entry [K - 1] is guaranteed to
//    have at least K real items at or above it, so no item strictly worse than
//    (tau_val, tau_id) can belong to the true top-K.
// 3. Collect survivors >= tau into a 512-entry threadgroup buffer: each thread
//    emits its qualifying register pairs and rescans its strided slice ONLY if
//    its 3rd-best pair also reached tau (skips rescanning on >99% of inputs).
// 4. Bitonic-sort the collected candidates (up to 512) and emit the K best in
//    parallel; if an adversarial input exceeds 512 survivors, fall back to an
//    exact K-round O(1)-register threadgroup max reduction.

    static_assert(K >= 1 && K <= 64, "vocabulary top-k supports 1 <= K <= 64");
    constexpr uint THREADS = 256u;
    constexpr uint SIMDGROUPS = THREADS / 32u;
    constexpr uint CAND_CAP = 512u;
    const uint thread_index = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint simdgroup = simdgroup_index_in_threadgroup;

    float v0 = -INFINITY;
    float v1 = -INFINITY;
    float v2 = -INFINITY;
    uint id0 = 0xFFFFFFFFu;
    uint id1 = 0xFFFFFFFFu;
    uint id2 = 0xFFFFFFFFu;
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
        if (token != 0xFFFFFFFFu && (value > v2 || (value == v2 && token < id2))) {
            if (value > v1 || (value == v1 && token < id1)) {
                v2 = v1;
                id2 = id1;
                if (value > v0 || (value == v0 && token < id0)) {
                    v1 = v0;
                    id1 = id0;
                    v0 = value;
                    id0 = token;
                } else {
                    v1 = value;
                    id1 = token;
                }
            } else {
                v2 = value;
                id2 = token;
            }
        }
    }

    threadgroup float cand_vals[CAND_CAP];
    threadgroup uint cand_ids[CAND_CAP];
    threadgroup metal::atomic_uint cand_count;
    threadgroup float tg_final_max;
    threadgroup float tg_final_log_sum;
    threadgroup float overflow_sg_vals[SIMDGROUPS];
    threadgroup uint overflow_sg_ids[SIMDGROUPS];
    threadgroup float tg_round_val;
    threadgroup uint tg_round_id;
#if COMPUTE_LOGSUMEXP
    threadgroup float simdgroup_lse_max[SIMDGROUPS];
    threadgroup float simdgroup_lse_sum[SIMDGROUPS];
    if (NEED_LSE != 0) {
        const float sg_max = simd_max(local_max);
        const float sg_term = (sg_max > -INFINITY && local_max > -INFINITY)
            ? local_sum * exp(local_max - sg_max)
            : 0.0f;
        const float sg_sum = simd_sum(sg_term);
        if (lane == 0u) {
            simdgroup_lse_max[simdgroup] = sg_max;
            simdgroup_lse_sum[simdgroup] = sg_sum;
        }
    }
#endif

    // Stage 1: reduce logsumexp and find exact lower-bound threshold (tau_val, tau_id)
    // by bitonic-sorting the 256 per-thread top-1 winners descending.
    cand_vals[thread_index] = v0;
    cand_ids[thread_index] = id0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simdgroup == 0u) {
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
            if (lane == 0u) {
                WRITE_LOGSUMEXP(final_lse);
            }
        } else if (lane == 0u) {
            WRITE_LOGSUMEXP(0.0f);
        }
#else
        REDUCE_CHUNK_LOGSUMEXP(final_max, final_log_sum);
#endif
        if (lane == 0u) {
            tg_final_max = final_max;
            tg_final_log_sum = final_log_sum;
        }
    }

    for (uint sub_size = 2u; sub_size <= THREADS; sub_size <<= 1u) {
        for (uint stride = sub_size >> 1u; stride > 0u; stride >>= 1u) {
            if (thread_index < (THREADS >> 1u)) {
                const uint lo = ((thread_index & ~(stride - 1u)) << 1u) | (thread_index & (stride - 1u));
                const uint hi = lo | stride;
                const bool ascending = ((lo & sub_size) != 0u);
                const float vl = cand_vals[lo];
                const uint il = cand_ids[lo];
                const float vh = cand_vals[hi];
                const uint ih = cand_ids[hi];
                const bool hi_better = (vh > vl) || (vh == vl && ih < il);
                if (ascending ? !hi_better : hi_better) {
                    cand_vals[lo] = vh;
                    cand_ids[lo] = ih;
                    cand_vals[hi] = vl;
                    cand_ids[hi] = il;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const float row_final_max = tg_final_max;
    const float row_final_log_sum = tg_final_log_sum;
    if (K == 1) {
        if (thread_index == 0u) {
            WRITE_BEST(0, cand_vals[0], cand_ids[0], row_final_max, row_final_log_sum);
        }
#ifdef FINISH_TOP_K_ROW
        FINISH_TOP_K_ROW
#endif
        return;
    }

    const float tau_val = cand_vals[K - 1];
    const uint tau_id = cand_ids[K - 1];
    if (thread_index == 0u) {
        metal::atomic_store_explicit(&cand_count, 0u, metal::memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 2: collect all elements >= (tau_val, tau_id). Threads whose best
    // element fell below tau skip completely; threads whose 3rd-best fell below
    // tau never rescan memory.
    const bool keep0 = (id0 != 0xFFFFFFFFu) && (v0 > tau_val || (v0 == tau_val && id0 <= tau_id));
    if (keep0) {
        const uint pos0 = metal::atomic_fetch_add_explicit(&cand_count, 1u, metal::memory_order_relaxed);
        if (pos0 < CAND_CAP) {
            cand_vals[pos0] = v0;
            cand_ids[pos0] = id0;
        }
        const bool keep1 = (id1 != 0xFFFFFFFFu) && (v1 > tau_val || (v1 == tau_val && id1 <= tau_id));
        if (keep1) {
            const uint pos1 = metal::atomic_fetch_add_explicit(&cand_count, 1u, metal::memory_order_relaxed);
            if (pos1 < CAND_CAP) {
                cand_vals[pos1] = v1;
                cand_ids[pos1] = id1;
            }
            const bool keep2 = (id2 != 0xFFFFFFFFu) && (v2 > tau_val || (v2 == tau_val && id2 <= tau_id));
            if (keep2) {
                const uint pos2 = metal::atomic_fetch_add_explicit(&cand_count, 1u, metal::memory_order_relaxed);
                if (pos2 < CAND_CAP) {
                    cand_vals[pos2] = v2;
                    cand_ids[pos2] = id2;
                }
                for (uint index = thread_index; index < CANDIDATES; index += THREADS) {
                    const float value = CANDIDATE_VALUE(index);
                    const uint token = CANDIDATE_ID(index);
                    const bool worse_than_v2 = (v2 > value) || (v2 == value && id2 < token);
                    const bool passes_tau = (token != 0xFFFFFFFFu)
                        && (value > tau_val || (value == tau_val && token <= tau_id));
                    if (worse_than_v2 && passes_tau) {
                        const uint pos_n = metal::atomic_fetch_add_explicit(
                            &cand_count, 1u, metal::memory_order_relaxed
                        );
                        if (pos_n < CAND_CAP) {
                            cand_vals[pos_n] = value;
                            cand_ids[pos_n] = token;
                        }
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_cands = metal::atomic_load_explicit(&cand_count, metal::memory_order_relaxed);
    if (total_cands <= CAND_CAP) {
        const uint needed = max(total_cands, uint(K));
        const uint sort_n = needed <= 64u ? 64u : (needed <= 128u ? 128u : (needed <= 256u ? 256u : 512u));
        if (thread_index >= total_cands && thread_index < sort_n) {
            cand_vals[thread_index] = -INFINITY;
            cand_ids[thread_index] = 0xFFFFFFFFu;
        }
        const uint hi_slot = thread_index + THREADS;
        if (hi_slot >= total_cands && hi_slot < sort_n) {
            cand_vals[hi_slot] = -INFINITY;
            cand_ids[hi_slot] = 0xFFFFFFFFu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint pair_limit = sort_n >> 1u;
        for (uint sub_size = 2u; sub_size <= sort_n; sub_size <<= 1u) {
            for (uint stride = sub_size >> 1u; stride > 0u; stride >>= 1u) {
                if (thread_index < pair_limit) {
                    const uint lo = ((thread_index & ~(stride - 1u)) << 1u) | (thread_index & (stride - 1u));
                    const uint hi = lo | stride;
                    const bool ascending = ((lo & sub_size) != 0u);
                    const float vl = cand_vals[lo];
                    const uint il = cand_ids[lo];
                    const float vh = cand_vals[hi];
                    const uint ih = cand_ids[hi];
                    const bool hi_better = (vh > vl) || (vh == vl && ih < il);
                    if (ascending ? !hi_better : hi_better) {
                        cand_vals[lo] = vh;
                        cand_ids[lo] = ih;
                        cand_vals[hi] = vl;
                        cand_ids[hi] = il;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (thread_index < uint(K)) {
            WRITE_BEST(int(thread_index), cand_vals[thread_index], cand_ids[thread_index], row_final_max, row_final_log_sum);
        }
#ifdef FINISH_TOP_K_ROW
        FINISH_TOP_K_ROW
#endif
        return;
    }

    // Adversarial overflow fallback (> 512 candidates passed tau): exact
    // O(1)-register K-round threadgroup max reduction over qualifying threads.
    bool have_prev = false;
    float prev_val = 0.0f;
    uint prev_id = 0u;
    for (int round = 0; round < K; ++round) {
        float best_v = -INFINITY;
        uint best_i = 0xFFFFFFFFu;
        if (keep0) {
            for (uint index = thread_index; index < CANDIDATES; index += THREADS) {
                const float value = CANDIDATE_VALUE(index);
                const uint token = CANDIDATE_ID(index);
                const bool passes_tau = (token != 0xFFFFFFFFu)
                    && (value > tau_val || (value == tau_val && token <= tau_id));
                const bool below_prev = !have_prev
                    || (prev_val > value)
                    || (prev_val == value && prev_id < token);
                if (passes_tau && below_prev && (value > best_v || (value == best_v && token < best_i))) {
                    best_v = value;
                    best_i = token;
                }
            }
        }
        const float sg_best_v = simd_max(best_v);
        const uint sg_best_i = simd_min(best_v == sg_best_v ? best_i : 0xFFFFFFFFu);
        if (lane == 0u) {
            overflow_sg_vals[simdgroup] = sg_best_v;
            overflow_sg_ids[simdgroup] = sg_best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simdgroup == 0u) {
            const float cand_v = lane < SIMDGROUPS ? overflow_sg_vals[lane] : -INFINITY;
            const uint cand_i = lane < SIMDGROUPS ? overflow_sg_ids[lane] : 0xFFFFFFFFu;
            const float round_v = simd_max(cand_v);
            const uint round_i = simd_min(cand_v == round_v ? cand_i : 0xFFFFFFFFu);
            if (lane == 0u) {
                tg_round_val = round_v;
                tg_round_id = round_i;
                WRITE_BEST(round, round_v, round_i, row_final_max, row_final_log_sum);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prev_val = tg_round_val;
        prev_id = tg_round_id;
        have_prev = true;
    }
#ifdef FINISH_TOP_K_ROW
    FINISH_TOP_K_ROW
#endif
