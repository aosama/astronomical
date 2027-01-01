// Exact single-launch 11+11+10-bit radix-select top-K block index selector
// for Qwen 4 and Flash-Next sparse attention (issues #3068, #3101).
//
// Replaces MLX's full-row `argpartition_axis` sort over `[1, Q, B]` float32
// scores with one threadgroup per query row (`TG = 1024` for small `Q <= 8`
// decode/verify windows, `TG = 256` for wide `Q > 8` prefill chunks):
// - Parallel SIMD reverse prefix scan replaces the serial thread-0 bucket loop.
// - Register-resident IEEE-754 order-preserving keys (`TG == 1024` and
//   `B <= 16,384` blocks, covering up to 65,536 tokens at `COMPRESS = 4`)
//   read `scores` once.
// - Early exit skips Pass 2 (and Pass 1 when exact) whenever the pivot bucket
//   count equals `remaining`.
// - Zero-atomic 2-stage SIMD prefix scan emits `kept_blocks` in strictly
//   ascending memory order (`idx_0 < idx_1 < ... < idx_{KEPT-1}`).
//
// Grid: `[TG, Q, 1]` with threadgroup `[TG, 1, 1]` (`query_index = grid.y`).
//
// @input scores float
// @input block_count_input int32_t always-small
// @output kept_blocks uint32_t
// @template KEPT int
// @template TG int
// @compile-with KEPT=512 TG=256
// @compile-with KEPT=512 TG=1024
// @compile-with KEPT=16 TG=1024
// @compile-with KEPT=4 TG=256
// @compile-with KEPT=4 TG=1024
// @contract qwen4_exp::sparse_attention_prefill_kernels::sparse_attention_prefill_kernels_tests
// @probe none, the model compares it with the composed steps when it loads (proven_sparse_attention_kernels)

    static_assert(TG >= 32 && TG <= 1024 && (1024 % TG) == 0, "TG must divide 1024");
    constexpr uint TG_THREADS = uint(TG);
    constexpr uint SIMD_GROUPS = TG_THREADS / 32u;
    constexpr uint VEC_ITEMS = 4u;
    constexpr uint STEP_STRIDE = TG_THREADS * VEC_ITEMS;
    constexpr uint MAX_REG_STEPS = (TG == 1024) ? 4u : 0u;
    constexpr uint MAX_REG_KEYS = (MAX_REG_STEPS > 0u) ? (MAX_REG_STEPS * VEC_ITEMS) : 1u;

    const int raw_block_count = block_count_input[0];
    if (raw_block_count <= 0 || KEPT <= 0 || uint(raw_block_count) < uint(KEPT)) {
        return;
    }

    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint query_index = threadgroup_position_in_grid.y;
    const uint block_count = uint(raw_block_count);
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
    const bool use_register_keys =
        (MAX_REG_STEPS > 0u) && (block_count <= MAX_REG_STEPS * STEP_STRIDE);
    if (use_register_keys) {
        #pragma unroll
        for (uint s = 0u; s < MAX_REG_STEPS; ++s) {
            const uint base = s * STEP_STRIDE + tid * VEC_ITEMS;
            #pragma unroll
            for (uint k = 0u; k < VEC_ITEMS; ++k) {
                const uint idx = base + k;
                if (idx < block_count) {
                    const uint bits = as_type<uint>(scores[row_base + idx]);
                    reg_keys[s * VEC_ITEMS + k] =
                        (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
                }
            }
        }
    }

    uint prefix_mask = 0u;
    uint prefix_val = 0u;
    uint remaining = uint(KEPT);

    const uint shifts[3] = {21u, 10u, 0u};
    const uint bucket_counts[3] = {2048u, 2048u, 1024u};
    const uint step_count = (block_count + STEP_STRIDE - 1u) / STEP_STRIDE;

    for (uint pass = 0u; pass < 3u; ++pass) {
        const uint shift = shifts[pass];
        const uint buckets = bucket_counts[pass];
        const uint bucket_mask = buckets - 1u;

        for (uint b = tid; b < buckets; b += TG_THREADS) {
            metal::atomic_store_explicit(&hist[b], 0u, metal::memory_order_relaxed);
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (use_register_keys) {
            #pragma unroll
            for (uint s = 0u; s < MAX_REG_STEPS; ++s) {
                const uint base = s * STEP_STRIDE + tid * VEC_ITEMS;
                #pragma unroll
                for (uint k = 0u; k < VEC_ITEMS; ++k) {
                    const uint idx = base + k;
                    if (idx < block_count) {
                        const uint key = reg_keys[s * VEC_ITEMS + k];
                        if ((key & prefix_mask) == prefix_val) {
                            const uint bucket = (key >> shift) & bucket_mask;
                            metal::atomic_fetch_add_explicit(&hist[bucket], 1u, metal::memory_order_relaxed);
                        }
                    }
                }
            }
        } else {
            for (uint s = 0u; s < step_count; ++s) {
                const uint base = s * STEP_STRIDE + tid * VEC_ITEMS;
                #pragma unroll
                for (uint k = 0u; k < VEC_ITEMS; ++k) {
                    const uint idx = base + k;
                    if (idx < block_count) {
                        const uint bits = as_type<uint>(scores[row_base + idx]);
                        const uint key = (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
                        if ((key & prefix_mask) == prefix_val) {
                            const uint bucket = (key >> shift) & bucket_mask;
                            metal::atomic_fetch_add_explicit(&hist[bucket], 1u, metal::memory_order_relaxed);
                        }
                    }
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
    // processing `VEC_ITEMS = 4` contiguous elements per thread per step
    // (cuts Emit barriers 4x: 8 -> 2 at 16K tokens / 4K blocks and 80 -> 20 at
    // 160K tokens / 40K blocks while keeping zero threadgroup atomics and exact
    // deterministic tie-breaking).
    threadgroup uint sg_gt_totals[SIMD_GROUPS];
    threadgroup uint sg_gt_offsets[SIMD_GROUPS];
    threadgroup uint sg_eq_totals[SIMD_GROUPS];
    threadgroup uint sg_eq_offsets[SIMD_GROUPS];
    threadgroup uint shared_step_gt_total;
    threadgroup uint shared_step_eq_total;

    uint eq_emitted = 0u;
    uint out_emitted = 0u;
    for (uint s = 0u; s < step_count; ++s) {
        if (out_emitted >= uint(KEPT)) {
            break;
        }
        const uint base = s * STEP_STRIDE + tid * VEC_ITEMS;
        bool is_gt[VEC_ITEMS];
        bool is_eq[VEC_ITEMS];
        uint thread_gt_count = 0u;
        uint thread_eq_count = 0u;
        #pragma unroll
        for (uint k = 0u; k < VEC_ITEMS; ++k) {
            const uint idx = base + k;
            bool gt_flag = false;
            bool eq_flag = false;
            if (idx < block_count) {
                uint key;
                if (use_register_keys) {
                    key = reg_keys[s * VEC_ITEMS + k];
                } else {
                    const uint bits = as_type<uint>(scores[row_base + idx]);
                    key = (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
                }
                const uint masked = key & prefix_mask;
                gt_flag = (masked > prefix_val);
                eq_flag = (masked == prefix_val);
            }
            is_gt[k] = gt_flag;
            is_eq[k] = eq_flag;
            thread_gt_count += uint(gt_flag);
            thread_eq_count += uint(eq_flag);
        }

        const uint gt_rank = metal::simd_prefix_exclusive_sum(thread_gt_count);
        const uint gt_count = metal::simd_sum(thread_gt_count);
        const uint eq_rank = metal::simd_prefix_exclusive_sum(thread_eq_count);
        const uint eq_count = metal::simd_sum(thread_eq_count);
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
        uint local_gt = sg_gt_offsets[sg] + gt_rank;
        uint local_eq = sg_eq_offsets[sg] + eq_rank;
        #pragma unroll
        for (uint k = 0u; k < VEC_ITEMS; ++k) {
            if (is_gt[k]) {
                const uint slot = out_emitted + local_gt + metal::min(local_eq, eq_budget);
                if (slot < uint(KEPT)) {
                    kept_blocks[out_base + slot] = base + k;
                }
                ++local_gt;
            } else if (is_eq[k]) {
                if (local_eq < eq_budget) {
                    const uint slot = out_emitted + local_gt + local_eq;
                    if (slot < uint(KEPT)) {
                        kept_blocks[out_base + slot] = base + k;
                    }
                }
                ++local_eq;
            }
        }
        eq_emitted += shared_step_eq_total;
        out_emitted += shared_step_gt_total + metal::min(shared_step_eq_total, eq_budget);
    }
