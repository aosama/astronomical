// Pass 3b of Exact Convex Branch-and-Bound QSA (issue #3575): exact 11+11+10-bit
// parallel-SIMD radix top-K selector over compacted `[1, Q, surv_count * 32]`
// surviving candidates.
//
// Reconstructs each winning candidate's global block index directly from
// `surviving_sbs[q, cand_idx >> 5] * 32 + (cand_idx & 31)`. Because
// `surviving_sbs` is compacted in strictly ascending super-block order,
// streaming `cand_idx = 0..active_count` in 1024-item (`VEC_ITEMS = 4`) chunks
// with 4-bit scalar bitmasks (`gt_mask`, `eq_mask`, zero stack allocas) emits
// `kept_blocks` (`[1, Q, KEPT]` uint32) in strictly ascending block index order
// with identical lower-index tie-breaking to `topk_block_indices`.
//
// Grid: `[256, Q, 1]`, threadgroup `[256, 1, 1]`.
//
// @header astro_family_qwen4_flash_next_qsa_branch_and_bound.h
// @input candidate_scores float
// @input surviving_sbs int32_t
// @input surviving_counts int32_t may-be-small
// @input total_superblocks_input int32_t always-small
// @output kept_blocks uint32_t
// @template KEPT int
// @compile-with KEPT=512
// @compile-with KEPT=16
// @compile-with KEPT=4
// @contract qwen4_exp::sparse_attention_kernels::sparse_attention_kernels_tests
// @probe none, verified against flat QSA at model load (proven_sparse_attention_kernels)

    constexpr uint TG_THREADS = 256u;
    constexpr uint SIMD_GROUPS = 8u;
    constexpr uint VEC_ITEMS = 4u;
    constexpr uint STEP_STRIDE = TG_THREADS * VEC_ITEMS;

    const int raw_total_sbs = total_superblocks_input[0];
    if (raw_total_sbs <= 0 || KEPT <= 0) {
        return;
    }

    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = tid & 31u;
    const uint sg = tid >> 5u;
    const uint q_idx = threadgroup_position_in_grid.y;
    const int raw_surv = surviving_counts[q_idx];
    const uint active_count = (raw_surv > 0) ? (uint(raw_surv) * 32u) : 0u;
    if (active_count < uint(KEPT)) {
        return;
    }

    const size_t total_sbs = size_t(raw_total_sbs);
    const size_t row_base = size_t(q_idx) * (total_sbs * 32ul);
    const size_t sb_row_base = size_t(q_idx) * total_sbs;
    const size_t out_base = size_t(q_idx) * size_t(KEPT);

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

    for (uint pass = 0u; pass < 3u; ++pass) {
        const uint shift = (pass == 0u) ? 21u : ((pass == 1u) ? 10u : 0u);
        const uint buckets = (pass < 2u) ? 2048u : 1024u;
        const uint bucket_mask = buckets - 1u;

        for (uint b = tid; b < buckets; b += TG_THREADS) {
            metal::atomic_store_explicit(&hist[b], 0u, metal::memory_order_relaxed);
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (uint i = tid; i < active_count; i += TG_THREADS) {
            const uint key = astro_qsa_float_to_ordered_key(candidate_scores[row_base + i]);
            if ((key & prefix_mask) == prefix_val) {
                const uint bucket = (key >> shift) & bucket_mask;
                metal::atomic_fetch_add_explicit(&hist[bucket], 1u, metal::memory_order_relaxed);
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        astro_qsa_find_radix_pivot_256(
            lane,
            sg,
            buckets,
            remaining,
            hist,
            sg_totals,
            shared_win_sg,
            shared_sg_running,
            shared_pivot,
            shared_greater_count,
            shared_pivot_count
        );

        prefix_val |= (shared_pivot << shift);
        prefix_mask |= (bucket_mask << shift);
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

    const uint step_count = (active_count + STEP_STRIDE - 1u) / STEP_STRIDE;
    uint eq_emitted = 0u;
    uint out_emitted = 0u;
    for (uint s = 0u; s < step_count; ++s) {
        if (out_emitted >= uint(KEPT)) {
            break;
        }
        const uint base = s * STEP_STRIDE + tid * VEC_ITEMS;
        uint gt_mask = 0u;
        uint eq_mask = 0u;
        uint thread_gt_count = 0u;
        uint thread_eq_count = 0u;
        #pragma unroll
        for (uint k = 0u; k < VEC_ITEMS; ++k) {
            const uint idx = base + k;
            if (idx < active_count) {
                const uint key = astro_qsa_float_to_ordered_key(candidate_scores[row_base + idx]);
                const uint masked = key & prefix_mask;
                const uint is_gt = uint(masked > prefix_val);
                const uint is_eq = uint(masked == prefix_val);
                gt_mask |= (is_gt << k);
                eq_mask |= (is_eq << k);
                thread_gt_count += is_gt;
                thread_eq_count += is_eq;
            }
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
