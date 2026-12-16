// Exact single-launch 11+11+10-bit radix-select top-K block index selector
// for Qwen 4 and Flash-Next sparse attention (issues #3068, #3101).
//
// Replaces MLX's full-row `argpartition_axis` sort over `[1, Q, B]` float32
// scores with one threadgroup per query row (`TG = 1024` for small `Q <= 8`
// decode/verify windows, `TG = 256` for wide `Q > 8` prefill chunks):
// - Parallel SIMD reverse prefix scan replaces the serial thread-0 bucket loop.
// - Register-cached IEEE-754 order-preserving keys (`TG == 1024` and
//   `B <= 16,384`, covering up to 65,536-token context) read `scores` once.
// - Early exit skips Pass 2 (and Pass 1 when exact) whenever the pivot bucket
//   count equals `remaining`.
// - Zero-atomic 2-stage SIMD prefix scan emits `kept_blocks` in strictly
//   ascending memory order (`idx_0 < idx_1 < ... < idx_{KEPT-1}`).
//
// @input scores float
// @input block_count_input int32_t always-small
// @output kept_blocks uint32_t
// @template KEPT int
// @template TG int
// @compile-with KEPT=512 TG=256
// @compile-with KEPT=512 TG=1024
// @compile-with KEPT=4 TG=256
// @compile-with KEPT=4 TG=1024
// @contract qwen4_exp::sparse_attention_prefill_kernels::sparse_attention_prefill_kernels_tests
// @probe none, the model compares it with the composed steps when it loads (proven_sparse_attention_kernels)

    constexpr uint TG_THREADS = uint(TG);
    constexpr uint SIMD_GROUPS = TG_THREADS / 32u;
    constexpr uint MAX_REG_KEYS = (TG == 1024) ? 16u : 1u;

    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint query_index = threadgroup_position_in_grid.y;
    const uint block_count = uint(block_count_input[0]);
    const size_t row_base = size_t(query_index) * size_t(block_count);
    const size_t out_base = size_t(query_index) * size_t(KEPT);

    threadgroup metal::atomic_uint hist[2048];
    threadgroup uint sg_totals[SIMD_GROUPS];
    threadgroup uint shared_win_sg;
    threadgroup uint shared_sg_running;
    threadgroup uint shared_pivot;
    threadgroup uint shared_greater_count;
    threadgroup uint shared_pivot_count;

    uint reg_keys[MAX_REG_KEYS];
    const bool use_reg_cache = (TG == 1024) && (block_count <= TG_THREADS * MAX_REG_KEYS);
    if (use_reg_cache) {
        #pragma unroll
        for (uint c = 0u; c < MAX_REG_KEYS; ++c) {
            const uint idx = c * TG_THREADS + tid;
            if (idx < block_count) {
                const uint bits = as_type<uint>(scores[row_base + idx]);
                reg_keys[c] = (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
            }
        }
    }

    uint prefix_mask = 0u;
    uint prefix_val = 0u;
    uint remaining = uint(KEPT);

    const uint shifts[3] = {21u, 10u, 0u};
    const uint bucket_counts[3] = {2048u, 2048u, 1024u};

    for (uint pass = 0u; pass < 3u; ++pass) {
        const uint shift = shifts[pass];
        const uint buckets = bucket_counts[pass];
        const uint bucket_mask = buckets - 1u;

        for (uint b = tid; b < buckets; b += TG_THREADS) {
            metal::atomic_store_explicit(&hist[b], 0u, metal::memory_order_relaxed);
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (use_reg_cache) {
            #pragma unroll
            for (uint c = 0u; c < MAX_REG_KEYS; ++c) {
                const uint idx = c * TG_THREADS + tid;
                if (idx < block_count) {
                    const uint key = reg_keys[c];
                    if ((key & prefix_mask) == prefix_val) {
                        const uint bucket = (key >> shift) & bucket_mask;
                        metal::atomic_fetch_add_explicit(&hist[bucket], 1u, metal::memory_order_relaxed);
                    }
                }
            }
        } else {
            for (uint i = tid; i < block_count; i += TG_THREADS) {
                const uint bits = as_type<uint>(scores[row_base + i]);
                const uint key = (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
                if ((key & prefix_mask) == prefix_val) {
                    const uint bucket = (key >> shift) & bucket_mask;
                    metal::atomic_fetch_add_explicit(&hist[bucket], 1u, metal::memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        // Parallel reduction: each simdgroup sums its contiguous slice of buckets.
        const uint buckets_per_sg = buckets / SIMD_GROUPS;
        const uint buckets_per_lane = buckets_per_sg / 32u;
        const uint sg_base = sg * buckets_per_sg;
        uint lane_sum = 0u;
        for (uint offset = 0u; offset < buckets_per_lane; ++offset) {
            lane_sum += metal::atomic_load_explicit(
                &hist[sg_base + lane * buckets_per_lane + offset],
                metal::memory_order_relaxed
            );
        }
        const uint sg_sum = metal::simd_sum(lane_sum);
        if (lane == 0u) {
            sg_totals[sg] = sg_sum;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        // Simdgroup 0 finds the winning simdgroup and exact pivot bucket in two
        // reverse SIMD prefix scans (zero 256-step serial loops).
        if (sg == 0u) {
            const uint rev_sg_val =
                (lane < SIMD_GROUPS) ? sg_totals[SIMD_GROUPS - 1u - lane] : 0u;
            const uint sg_inc = metal::simd_prefix_inclusive_sum(rev_sg_val);
            const uint sg_exc = sg_inc - rev_sg_val;
            if (lane < SIMD_GROUPS && sg_exc < remaining && sg_inc >= remaining) {
                shared_win_sg = SIMD_GROUPS - 1u - lane;
                shared_sg_running = sg_exc;
            }
            simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            const uint win_sg_base = shared_win_sg * buckets_per_sg;
            const uint rev_chunk_lo = win_sg_base + (31u - lane) * buckets_per_lane;
            uint chunk_sum = 0u;
            for (uint offset = 0u; offset < buckets_per_lane; ++offset) {
                chunk_sum += metal::atomic_load_explicit(
                    &hist[rev_chunk_lo + offset],
                    metal::memory_order_relaxed
                );
            }
            const uint chunk_inc = metal::simd_prefix_inclusive_sum(chunk_sum);
            const uint chunk_exc = chunk_inc - chunk_sum;
            const uint base_running = shared_sg_running + chunk_exc;
            if (base_running < remaining && shared_sg_running + chunk_inc >= remaining) {
                uint running = base_running;
                for (int offset = int(buckets_per_lane) - 1; offset >= 0; --offset) {
                    const uint b = rev_chunk_lo + uint(offset);
                    const uint bc = metal::atomic_load_explicit(&hist[b], metal::memory_order_relaxed);
                    if (running + bc >= remaining) {
                        shared_pivot = b;
                        shared_greater_count = running;
                        shared_pivot_count = bc;
                        break;
                    }
                    running += bc;
                }
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        prefix_val |= (shared_pivot << shift);
        prefix_mask |= (bucket_mask << shift);
        remaining -= shared_greater_count;
        if (shared_pivot_count == remaining) {
            break;
        }
    }

    // Emit the `KEPT` surviving block indices in strictly ascending index order
    // using a single fused `(is_gt, is_eq)` 2-stage SIMD prefix scan per step
    // (zero threadgroup atomics, deterministic tie-breaking, half the barriers,
    // coalesced downstream `astro_decoder_state_cache` gathers, issue #3175).
    threadgroup uint sg_gt_totals[SIMD_GROUPS];
    threadgroup uint sg_gt_offsets[SIMD_GROUPS];
    threadgroup uint sg_eq_totals[SIMD_GROUPS];
    threadgroup uint sg_eq_offsets[SIMD_GROUPS];
    threadgroup uint shared_step_gt_total;
    threadgroup uint shared_step_eq_total;

    uint eq_emitted = 0u;
    uint out_emitted = 0u;
    const uint step_count = (block_count + TG_THREADS - 1u) / TG_THREADS;
    for (uint c = 0u; c < step_count; ++c) {
        if (out_emitted >= uint(KEPT)) {
            break;
        }
        const uint idx = c * TG_THREADS + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (idx < block_count) {
            uint key;
            if (use_reg_cache) {
                key = reg_keys[c];
            } else {
                const uint bits = as_type<uint>(scores[row_base + idx]);
                key = (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
            }
            const uint masked = key & prefix_mask;
            is_gt = (masked > prefix_val);
            is_eq = (masked == prefix_val);
        }

        const uint gt_rank = metal::simd_prefix_exclusive_sum(uint(is_gt));
        const uint gt_count = metal::simd_sum(uint(is_gt));
        const uint eq_rank = metal::simd_prefix_exclusive_sum(uint(is_eq));
        const uint eq_count = metal::simd_sum(uint(is_eq));
        if (lane == 0u) {
            sg_gt_totals[sg] = gt_count;
            sg_eq_totals[sg] = eq_count;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint gt_val = (lane < SIMD_GROUPS) ? sg_gt_totals[lane] : 0u;
            const uint eq_val = (lane < SIMD_GROUPS) ? sg_eq_totals[lane] : 0u;
            const uint gt_exc = metal::simd_prefix_exclusive_sum(gt_val);
            const uint gt_tot = metal::simd_sum(gt_val);
            const uint eq_exc = metal::simd_prefix_exclusive_sum(eq_val);
            const uint eq_tot = metal::simd_sum(eq_val);
            if (lane < SIMD_GROUPS) {
                sg_gt_offsets[lane] = gt_exc;
                sg_eq_offsets[lane] = eq_exc;
            }
            if (lane == 0u) {
                shared_step_gt_total = gt_tot;
                shared_step_eq_total = eq_tot;
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const uint eq_budget = (remaining > eq_emitted) ? (remaining - eq_emitted) : 0u;
        const uint gt_before = sg_gt_offsets[sg] + gt_rank;
        const uint eq_before = sg_eq_offsets[sg] + eq_rank;
        const bool keep = is_gt || (is_eq && (eq_before < eq_budget));
        if (keep) {
            // Every `is_eq` thread with `eq_before < eq_budget` is kept, so
            // `min(eq_before, eq_budget)` is the exact kept tie count before `tid`.
            const uint slot = out_emitted + gt_before + metal::min(eq_before, eq_budget);
            if (slot < uint(KEPT)) {
                kept_blocks[out_base + slot] = idx;
            }
        }
        eq_emitted += shared_step_eq_total;
        out_emitted += shared_step_gt_total + metal::min(shared_step_eq_total, eq_budget);
    }
