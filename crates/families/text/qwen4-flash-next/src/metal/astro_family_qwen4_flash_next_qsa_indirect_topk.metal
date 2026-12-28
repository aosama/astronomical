// Pass 3b of Exact Convex Branch-and-Bound QSA (issue #3575): register-cached
// 11+11+10-bit parallel-SIMD radix top-K selector over compacted
// `[1, Q, surv_count * 32]` surviving candidates (`TG in {1024, 512, 256}`).
//
// Why this stays register-resident up to 512K–1M tokens across M1–M5 GPUs:
// Flat `topk_block_indices` drops out of registers above `16,384` blocks (`64K`
// tokens) and re-reads `[1, Q, B]` from DRAM 4 times. Pruning ~88%–93.4% of
// super-blocks shrinks `active_count` back into registers (`4 * TG * 4` keys
// via explicit scalar registers `rk0..rk15`, zero stack allocas), reading
// `candidate_scores` ONCE and reconstructing global block indices on the fly
// (`surviving_sbs[q, idx >> 5] * 32 + (idx & 31)`). Templating `TG` keeps
// `TG = 1024` on Apple GPUs whose `maxTotalThreadsPerThreadgroup` fits 1024
// threads at 16 scalar key registers (M5) while adapting cleanly to `TG = 512`
// or `TG = 256` on M1–M4 GPUs where register pressure lowers the per-TG limit.
//
// Grid: `[TG, Q, 1]`, threadgroup `[TG, 1, 1]`.
//
// @header astro_family_qwen4_flash_next_qsa_branch_and_bound.h
// @input candidate_scores float
// @input surviving_sbs int32_t may-be-small
// @input surviving_counts int32_t may-be-small
// @input total_superblocks_input int32_t always-small
// @output kept_blocks uint32_t
// @template KEPT int
// @template Q_TILE int
// @template TG int
// @compile-with KEPT=512 Q_TILE=1 TG=1024
// @compile-with KEPT=512 Q_TILE=1 TG=512
// @compile-with KEPT=512 Q_TILE=1 TG=256
// @compile-with KEPT=16 Q_TILE=1 TG=1024
// @compile-with KEPT=16 Q_TILE=1 TG=512
// @compile-with KEPT=16 Q_TILE=1 TG=256
// @compile-with KEPT=4 Q_TILE=1 TG=1024
// @compile-with KEPT=4 Q_TILE=1 TG=512
// @compile-with KEPT=4 Q_TILE=1 TG=256
// @compile-with KEPT=512 Q_TILE=16 TG=256
// @compile-with KEPT=16 Q_TILE=16 TG=256
// @compile-with KEPT=4 Q_TILE=16 TG=256
// @contract qwen4_exp::sparse_attention_kernels::sparse_attention_kernels_tests
// @probe none, verified against flat QSA at model load (proven_sparse_attention_kernels)

    static_assert(TG == 256 || TG == 512 || TG == 1024, "TG must be 256, 512, or 1024");
    constexpr uint TG_THREADS = uint(TG);
    constexpr uint SIMD_GROUPS = TG_THREADS / 32u;
    constexpr uint VEC_ITEMS = 4u;
    constexpr uint STEP_STRIDE = TG_THREADS * VEC_ITEMS;

    const int raw_total_sbs = total_superblocks_input[0];
    if (raw_total_sbs <= 0 || KEPT <= 0) {
        return;
    }

    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint q_idx = threadgroup_position_in_grid.y;
    const uint sb_owner_idx = q_idx / uint(Q_TILE);
    const int raw_surv = surviving_counts[sb_owner_idx];
    const uint active_count = (raw_surv > 0) ? (uint(raw_surv) * 32u) : 0u;
    if (active_count < uint(KEPT)) {
        return;
    }

    const size_t total_sbs = size_t(raw_total_sbs);
    const size_t row_base = size_t(q_idx) * (total_sbs * 32ul);
    const size_t sb_row_base = size_t(sb_owner_idx) * total_sbs;
    const size_t out_base = size_t(q_idx) * size_t(KEPT);

    const bool use_reg_keys = (active_count <= 4u * STEP_STRIDE);
    uint rk0 = 0u, rk1 = 0u, rk2 = 0u, rk3 = 0u;
    uint rk4 = 0u, rk5 = 0u, rk6 = 0u, rk7 = 0u;
    uint rk8 = 0u, rk9 = 0u, rk10 = 0u, rk11 = 0u;
    uint rk12 = 0u, rk13 = 0u, rk14 = 0u, rk15 = 0u;
    if (use_reg_keys) {
        const uint b0 = tid * 4u;
        if (b0 + 0u < active_count) rk0 = astro_qsa_float_to_ordered_key(candidate_scores[row_base + b0 + 0u]);
        if (b0 + 1u < active_count) rk1 = astro_qsa_float_to_ordered_key(candidate_scores[row_base + b0 + 1u]);
        if (b0 + 2u < active_count) rk2 = astro_qsa_float_to_ordered_key(candidate_scores[row_base + b0 + 2u]);
        if (b0 + 3u < active_count) rk3 = astro_qsa_float_to_ordered_key(candidate_scores[row_base + b0 + 3u]);
        const uint b1 = STEP_STRIDE + b0;
        if (b1 + 0u < active_count) rk4 = astro_qsa_float_to_ordered_key(candidate_scores[row_base + b1 + 0u]);
        if (b1 + 1u < active_count) rk5 = astro_qsa_float_to_ordered_key(candidate_scores[row_base + b1 + 1u]);
        if (b1 + 2u < active_count) rk6 = astro_qsa_float_to_ordered_key(candidate_scores[row_base + b1 + 2u]);
        if (b1 + 3u < active_count) rk7 = astro_qsa_float_to_ordered_key(candidate_scores[row_base + b1 + 3u]);
        const uint b2 = 2u * STEP_STRIDE + b0;
        if (b2 + 0u < active_count) rk8 = astro_qsa_float_to_ordered_key(candidate_scores[row_base + b2 + 0u]);
        if (b2 + 1u < active_count) rk9 = astro_qsa_float_to_ordered_key(candidate_scores[row_base + b2 + 1u]);
        if (b2 + 2u < active_count) rk10 = astro_qsa_float_to_ordered_key(candidate_scores[row_base + b2 + 2u]);
        if (b2 + 3u < active_count) rk11 = astro_qsa_float_to_ordered_key(candidate_scores[row_base + b2 + 3u]);
        const uint b3 = 3u * STEP_STRIDE + b0;
        if (b3 + 0u < active_count) rk12 = astro_qsa_float_to_ordered_key(candidate_scores[row_base + b3 + 0u]);
        if (b3 + 1u < active_count) rk13 = astro_qsa_float_to_ordered_key(candidate_scores[row_base + b3 + 1u]);
        if (b3 + 2u < active_count) rk14 = astro_qsa_float_to_ordered_key(candidate_scores[row_base + b3 + 2u]);
        if (b3 + 3u < active_count) rk15 = astro_qsa_float_to_ordered_key(candidate_scores[row_base + b3 + 3u]);
    }

    threadgroup metal::atomic_uint hist[2048];
    threadgroup uint sg_totals[SIMD_GROUPS];
    threadgroup uint shared_win_sg;
    threadgroup uint shared_sg_running;
    threadgroup uint shared_pivot;
    threadgroup uint shared_greater_count;
    threadgroup uint shared_pivot_count;

    uint prefix_mask = 0u;
    uint prefix_val = 0u;
    uint remaining = uint(KEPT);
    const uint step_count = (active_count + STEP_STRIDE - 1u) / STEP_STRIDE;

    for (uint pass = 0u; pass < 3u; ++pass) {
        const uint shift = (pass == 0u) ? 21u : ((pass == 1u) ? 10u : 0u);
        const uint buckets = (pass < 2u) ? 2048u : 1024u;
        const uint bmask = buckets - 1u;

        for (uint b = tid; b < buckets; b += TG_THREADS) {
            metal::atomic_store_explicit(&hist[b], 0u, metal::memory_order_relaxed);
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (use_reg_keys) {
            const uint b0 = tid * 4u;
            if (b0 + 0u < active_count && (rk0 & prefix_mask) == prefix_val) metal::atomic_fetch_add_explicit(&hist[(rk0 >> shift) & bmask], 1u, metal::memory_order_relaxed);
            if (b0 + 1u < active_count && (rk1 & prefix_mask) == prefix_val) metal::atomic_fetch_add_explicit(&hist[(rk1 >> shift) & bmask], 1u, metal::memory_order_relaxed);
            if (b0 + 2u < active_count && (rk2 & prefix_mask) == prefix_val) metal::atomic_fetch_add_explicit(&hist[(rk2 >> shift) & bmask], 1u, metal::memory_order_relaxed);
            if (b0 + 3u < active_count && (rk3 & prefix_mask) == prefix_val) metal::atomic_fetch_add_explicit(&hist[(rk3 >> shift) & bmask], 1u, metal::memory_order_relaxed);
            const uint b1 = STEP_STRIDE + b0;
            if (b1 + 0u < active_count && (rk4 & prefix_mask) == prefix_val) metal::atomic_fetch_add_explicit(&hist[(rk4 >> shift) & bmask], 1u, metal::memory_order_relaxed);
            if (b1 + 1u < active_count && (rk5 & prefix_mask) == prefix_val) metal::atomic_fetch_add_explicit(&hist[(rk5 >> shift) & bmask], 1u, metal::memory_order_relaxed);
            if (b1 + 2u < active_count && (rk6 & prefix_mask) == prefix_val) metal::atomic_fetch_add_explicit(&hist[(rk6 >> shift) & bmask], 1u, metal::memory_order_relaxed);
            if (b1 + 3u < active_count && (rk7 & prefix_mask) == prefix_val) metal::atomic_fetch_add_explicit(&hist[(rk7 >> shift) & bmask], 1u, metal::memory_order_relaxed);
            const uint b2 = 2u * STEP_STRIDE + b0;
            if (b2 + 0u < active_count && (rk8 & prefix_mask) == prefix_val) metal::atomic_fetch_add_explicit(&hist[(rk8 >> shift) & bmask], 1u, metal::memory_order_relaxed);
            if (b2 + 1u < active_count && (rk9 & prefix_mask) == prefix_val) metal::atomic_fetch_add_explicit(&hist[(rk9 >> shift) & bmask], 1u, metal::memory_order_relaxed);
            if (b2 + 2u < active_count && (rk10 & prefix_mask) == prefix_val) metal::atomic_fetch_add_explicit(&hist[(rk10 >> shift) & bmask], 1u, metal::memory_order_relaxed);
            if (b2 + 3u < active_count && (rk11 & prefix_mask) == prefix_val) metal::atomic_fetch_add_explicit(&hist[(rk11 >> shift) & bmask], 1u, metal::memory_order_relaxed);
            const uint b3 = 3u * STEP_STRIDE + b0;
            if (b3 + 0u < active_count && (rk12 & prefix_mask) == prefix_val) metal::atomic_fetch_add_explicit(&hist[(rk12 >> shift) & bmask], 1u, metal::memory_order_relaxed);
            if (b3 + 1u < active_count && (rk13 & prefix_mask) == prefix_val) metal::atomic_fetch_add_explicit(&hist[(rk13 >> shift) & bmask], 1u, metal::memory_order_relaxed);
            if (b3 + 2u < active_count && (rk14 & prefix_mask) == prefix_val) metal::atomic_fetch_add_explicit(&hist[(rk14 >> shift) & bmask], 1u, metal::memory_order_relaxed);
            if (b3 + 3u < active_count && (rk15 & prefix_mask) == prefix_val) metal::atomic_fetch_add_explicit(&hist[(rk15 >> shift) & bmask], 1u, metal::memory_order_relaxed);
        } else {
            for (uint i = tid; i < active_count; i += TG_THREADS) {
                const uint key = astro_qsa_float_to_ordered_key(candidate_scores[row_base + i]);
                if ((key & prefix_mask) == prefix_val) {
                    metal::atomic_fetch_add_explicit(&hist[(key >> shift) & bmask], 1u, metal::memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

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
        prefix_mask |= (bmask << shift);
        remaining -= shared_greater_count;
        if (shared_pivot_count == remaining) {
            break;
        }
    }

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
        uint k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
        if (use_reg_keys) {
            if (s == 0u) { k0 = rk0; k1 = rk1; k2 = rk2; k3 = rk3; }
            else if (s == 1u) { k0 = rk4; k1 = rk5; k2 = rk6; k3 = rk7; }
            else if (s == 2u) { k0 = rk8; k1 = rk9; k2 = rk10; k3 = rk11; }
            else { k0 = rk12; k1 = rk13; k2 = rk14; k3 = rk15; }
        } else {
            if (base + 0u < active_count) k0 = astro_qsa_float_to_ordered_key(candidate_scores[row_base + base + 0u]);
            if (base + 1u < active_count) k1 = astro_qsa_float_to_ordered_key(candidate_scores[row_base + base + 1u]);
            if (base + 2u < active_count) k2 = astro_qsa_float_to_ordered_key(candidate_scores[row_base + base + 2u]);
            if (base + 3u < active_count) k3 = astro_qsa_float_to_ordered_key(candidate_scores[row_base + base + 3u]);
        }

        uint gt_mask = 0u;
        uint eq_mask = 0u;
        uint thread_gt_count = 0u;
        uint thread_eq_count = 0u;
        if (base + 0u < active_count) { const uint m = k0 & prefix_mask; const uint g = uint(m > prefix_val); const uint e = uint(m == prefix_val); gt_mask |= g; eq_mask |= e; thread_gt_count += g; thread_eq_count += e; }
        if (base + 1u < active_count) { const uint m = k1 & prefix_mask; const uint g = uint(m > prefix_val); const uint e = uint(m == prefix_val); gt_mask |= (g << 1u); eq_mask |= (e << 1u); thread_gt_count += g; thread_eq_count += e; }
        if (base + 2u < active_count) { const uint m = k2 & prefix_mask; const uint g = uint(m > prefix_val); const uint e = uint(m == prefix_val); gt_mask |= (g << 2u); eq_mask |= (e << 2u); thread_gt_count += g; thread_eq_count += e; }
        if (base + 3u < active_count) { const uint m = k3 & prefix_mask; const uint g = uint(m > prefix_val); const uint e = uint(m == prefix_val); gt_mask |= (g << 3u); eq_mask |= (e << 3u); thread_gt_count += g; thread_eq_count += e; }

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
            const uint gt_off = metal::simd_prefix_exclusive_sum(gt_val);
            const uint eq_off = metal::simd_prefix_exclusive_sum(eq_val);
            if (lane < SIMD_GROUPS) {
                sg_gt_offsets[lane] = gt_off;
                sg_eq_offsets[lane] = eq_off;
            }
            const uint gt_tot = metal::simd_sum(gt_val);
            const uint eq_tot = metal::simd_sum(eq_val);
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
            const uint cand_idx = base + k;
            if ((gt_mask & (1u << k)) != 0u) {
                const uint slot = out_emitted + local_gt + metal::min(local_eq, eq_budget);
                if (slot < uint(KEPT)) {
                    const uint sb_id = uint(surviving_sbs[sb_row_base + (cand_idx >> 5u)]);
                    kept_blocks[out_base + slot] = sb_id * 32u + (cand_idx & 31u);
                }
                ++local_gt;
            } else if ((eq_mask & (1u << k)) != 0u) {
                if (local_eq < eq_budget) {
                    const uint slot = out_emitted + local_gt + local_eq;
                    if (slot < uint(KEPT)) {
                        const uint sb_id = uint(surviving_sbs[sb_row_base + (cand_idx >> 5u)]);
                        kept_blocks[out_base + slot] = sb_id * 32u + (cand_idx & 31u);
                    }
                }
                ++local_eq;
            }
        }
        eq_emitted += shared_step_eq_total;
        out_emitted += shared_step_gt_total + metal::min(shared_step_eq_total, eq_budget);
    }
