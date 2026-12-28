// Pass 2 of Exact Convex Branch-and-Bound QSA (issue #3575): per-query 256-thread
// (8-simdgroup) threshold finder and super-block compactor.
//
// 1. Selects up to 32 highest-Jensen complete super-blocks via 3-pass parallel
//    radix select over `lower_bounds[q]`.
// 2. Scores only those `<= 1,024` fine blocks across the 8 simdgroups and finds
//    the exact `KEPT`-th score floor `tau_floor` via 3-pass parallel radix select.
// 3. Compacts every super-block with `upper_bounds[q, g] >= tau_floor` in
//    strictly ascending super-block order into `surviving_sbs[q, 0..surviving_counts[q])`.
//
// Grid: `[256, Q, 1]`, threadgroup `[256, 1, 1]`.
//
// @header astro_family_qwen4_flash_next_qsa_branch_and_bound.h
// @input queries T
// @input block_keys T
// @input lower_bounds float may-be-small
// @input upper_bounds float may-be-small
// @input complete_counts int32_t may-be-small
// @input dims int32_t always-small
// @input inv_sqrt_d float scalar
// @output surviving_sbs int32_t
// @output surviving_counts int32_t
// @template T typename
// @template KEPT int
// @compile-with T=bfloat16_t KEPT=512
// @compile-with T=bfloat16_t KEPT=16
// @compile-with T=bfloat16_t KEPT=4
// @contract qwen4_exp::sparse_attention_kernels::sparse_attention_kernels_tests
// @probe none, verified against flat QSA at model load (proven_sparse_attention_kernels)

    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = tid & 31u;
    const uint sg = tid >> 5u;
    const uint q_idx = threadgroup_position_in_grid.y;
    const int query_count = dims[0];
    const int block_count = dims[1];
    const int raw_sb_count = dims[2];
    const int avail_superblocks = dims[3];
    if (query_count <= 0 || block_count <= 0 || raw_sb_count <= 0 || int(q_idx) >= query_count) {
        return;
    }

    const uint sb_count = uint(raw_sb_count);
    const uint kept_k = uint(KEPT);
    const int comp = complete_counts[q_idx];
    // Cap seed candidates by `avail_superblocks` because `qsa_ball_bounds` sets
    // `lower_bounds = -INFINITY` for any super-block without pyramid metadata;
    // asking the radix pivot finder for more finite seeds than exist would leave
    // the winning simdgroup uninitialized.
    const uint avail_sbs = (avail_superblocks > 0) ? uint(avail_superblocks) : 0u;
    const uint complete_full_sbs = metal::min((comp > 0) ? (uint(comp) / 32u) : 0u, avail_sbs);
    const uint seed_target =
        metal::min(metal::min(complete_full_sbs, 32u), (kept_k + 31u) / 32u + 8u);

    threadgroup metal::atomic_uint hist[2048];
    threadgroup uint sg_totals[8];
    threadgroup uint shared_win_sg;
    threadgroup uint shared_sg_running;
    threadgroup uint shared_pivot;
    threadgroup uint shared_greater;
    threadgroup uint shared_pivot_count;
    threadgroup uint seed_sbs[32];
    threadgroup metal::atomic_uint shared_count;
    threadgroup float seed_fine_scores[1024];

    const size_t lb_base = size_t(q_idx) * size_t(sb_count);
    uint num_seeds = 0u;

    if (seed_target > 0u) {
        uint prefix_mask = 0u;
        uint prefix_val = 0u;
        uint rem = seed_target;
        for (uint pass = 0u; pass < 3u; ++pass) {
            const uint shift = (pass == 0u) ? 21u : ((pass == 1u) ? 10u : 0u);
            const uint buckets = (pass < 2u) ? 2048u : 1024u;
            const uint bmask = buckets - 1u;
            for (uint b = tid; b < buckets; b += 256u) {
                metal::atomic_store_explicit(&hist[b], 0u, metal::memory_order_relaxed);
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint g = tid; g < sb_count; g += 256u) {
                const float lv = lower_bounds[lb_base + g];
                if (lv > -INFINITY) {
                    const uint key = astro_qsa_float_to_ordered_key(lv);
                    if ((key & prefix_mask) == prefix_val) {
                        metal::atomic_fetch_add_explicit(
                            &hist[(key >> shift) & bmask],
                            1u,
                            metal::memory_order_relaxed
                        );
                    }
                }
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            astro_qsa_find_radix_pivot_256(
                lane,
                sg,
                buckets,
                rem,
                hist,
                sg_totals,
                shared_win_sg,
                shared_sg_running,
                shared_pivot,
                shared_greater,
                shared_pivot_count
            );

            prefix_val |= (shared_pivot << shift);
            prefix_mask |= (bmask << shift);
            rem -= shared_greater;
            if (shared_pivot_count == rem) {
                break;
            }
        }

        if (tid == 0u) {
            metal::atomic_store_explicit(&shared_count, 0u, metal::memory_order_relaxed);
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        for (uint g = tid; g < sb_count; g += 256u) {
            const float lv = lower_bounds[lb_base + g];
            if (lv > -INFINITY && (astro_qsa_float_to_ordered_key(lv) & prefix_mask) >= prefix_val) {
                const uint slot = metal::atomic_fetch_add_explicit(
                    &shared_count,
                    1u,
                    metal::memory_order_relaxed
                );
                if (slot < 32u) {
                    seed_sbs[slot] = g;
                }
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        num_seeds = metal::min(
            metal::atomic_load_explicit(&shared_count, metal::memory_order_relaxed),
            32u
        );
    }

    float tau_floor = -INFINITY;
    const uint total_seed_blocks = num_seeds * 32u;
    if (total_seed_blocks >= kept_k) {
        float4 q0;
        float4 q1;
        float4 q2;
        float4 q3;
        astro_qsa_load_four_query_heads_128d<T>(
            queries,
            q_idx,
            uint(query_count),
            lane,
            q0,
            q1,
            q2,
            q3
        );
        for (uint sb_local = sg; sb_local < num_seeds; sb_local += 8u) {
            const uint g = seed_sbs[sb_local];
            for (uint off = 0u; off < 32u; ++off) {
                const uint b = g * 32u + off;
                float sc = -INFINITY;
                if (int(b) < comp && int(b) < block_count) {
                    sc = astro_qsa_score_four_head_128d<T>(
                        block_keys + size_t(b) * 128ul,
                        lane,
                        inv_sqrt_d,
                        q0,
                        q1,
                        q2,
                        q3
                    );
                }
                if (lane == 0u) {
                    seed_fine_scores[sb_local * 32u + off] = sc;
                }
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        uint p_mask = 0u;
        uint p_val = 0u;
        uint r_rem = kept_k;
        for (uint pass = 0u; pass < 3u; ++pass) {
            const uint shift = (pass == 0u) ? 21u : ((pass == 1u) ? 10u : 0u);
            const uint buckets = (pass < 2u) ? 2048u : 1024u;
            const uint bmask = buckets - 1u;
            for (uint b = tid; b < buckets; b += 256u) {
                metal::atomic_store_explicit(&hist[b], 0u, metal::memory_order_relaxed);
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint idx = tid; idx < total_seed_blocks; idx += 256u) {
                const uint key = astro_qsa_float_to_ordered_key(seed_fine_scores[idx]);
                if ((key & p_mask) == p_val) {
                    metal::atomic_fetch_add_explicit(
                        &hist[(key >> shift) & bmask],
                        1u,
                        metal::memory_order_relaxed
                    );
                }
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            astro_qsa_find_radix_pivot_256(
                lane,
                sg,
                buckets,
                r_rem,
                hist,
                sg_totals,
                shared_win_sg,
                shared_sg_running,
                shared_pivot,
                shared_greater,
                shared_pivot_count
            );

            p_val |= (shared_pivot << shift);
            p_mask |= (bmask << shift);
            r_rem -= shared_greater;
        }
        tau_floor = astro_qsa_ordered_key_to_float(p_val);
    }

    if (tid == 0u) {
        metal::atomic_store_explicit(&shared_count, 0u, metal::memory_order_relaxed);
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    const size_t out_sb_base = size_t(q_idx) * size_t(sb_count);
    for (uint base_g = 0u; base_g < sb_count; base_g += 256u) {
        const uint g = base_g + tid;
        const bool keep = (g < sb_count)
            && (int(g * 32u) < comp)
            && (upper_bounds[lb_base + g] >= tau_floor);
        const uint sg_keep = metal::simd_prefix_exclusive_sum(keep ? 1u : 0u);
        const uint sg_tot = metal::simd_sum(keep ? 1u : 0u);
        if (lane == 0u) {
            sg_totals[sg] = sg_tot;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        uint sg_off = 0u;
        for (uint s = 0u; s < sg; ++s) {
            sg_off += sg_totals[s];
        }
        const uint base_out =
            metal::atomic_load_explicit(&shared_count, metal::memory_order_relaxed);
        if (keep) {
            surviving_sbs[out_sb_base + base_out + sg_off + sg_keep] = int(g);
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint chunk_tot = 0u;
            for (uint s = 0u; s < 8u; ++s) {
                chunk_tot += sg_totals[s];
            }
            metal::atomic_store_explicit(
                &shared_count,
                base_out + chunk_tot,
                metal::memory_order_relaxed
            );
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        surviving_counts[q_idx] =
            int(metal::atomic_load_explicit(&shared_count, metal::memory_order_relaxed));
    }
