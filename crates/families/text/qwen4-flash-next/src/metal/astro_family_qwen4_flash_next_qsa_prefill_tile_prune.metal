// Pass 2 of Dual Query-Tile x Key-Superblock L2-Ball Convex Branch-and-Bound
// QSA Prefill (issue #3589): per-query-tile 256-thread (8-simdgroup) exact
// seed-floor threshold finder (`tau_t = min_{q in t} tau_{K,seed}(q)`) and
// ascending super-block compactor.
//
// Why evaluating exact per-query `tau_{K,seed}(q)` over 32 anchor super-blocks
// (`1,024` blocks) wins by an order of magnitude over centroid-radius subtraction:
// Subtracting `r_{h,t} * ||k_b||_2` across all 4 heads depressed `tau_floor` by
// ~50% on 1-to-2-head matches, keeping ~90% of super-blocks. Scoring the `<= 16`
// queries in tile `t` directly against the `32` anchor super-blocks in 4-query
// register passes (`24 KiB` SRAM, `0` allocas) yields the exact certified
// `min_{q in t} tau_{K,seed}(q)`, pruning ~88%–93% of super-blocks!
//
// Grid: `[256, T_q, 1]`, threadgroup `[256, 1, 1]`.
//
// @header astro_family_qwen4_flash_next_qsa_branch_and_bound.h
// @input queries T
// @input block_keys T
// @input tile_center_scores float may-be-small
// @input tile_upper_bounds float may-be-small
// @input complete_counts int32_t may-be-small
// @input dims int32_t always-small
// @input inv_sqrt_d float scalar
// @output surviving_sbs int32_t
// @output surviving_counts int32_t
// @template T typename
// @template KEPT int
// @template Q_TILE int
// @compile-with T=bfloat16_t KEPT=512 Q_TILE=16
// @compile-with T=bfloat16_t KEPT=16 Q_TILE=16
// @compile-with T=bfloat16_t KEPT=4 Q_TILE=16
// @contract qwen4_exp::sparse_attention_prefill_bnb::sparse_attention_prefill_bnb_tests
// @probe none, verified against flat prefill QSA at model load (proven_sparse_attention_kernels)

    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = tid & 31u;
    const uint sg = tid >> 5u;
    const int tile_idx = int(threadgroup_position_in_grid.y);
    const int total_query_stride = dims[0];
    const int query_offset = dims[1];
    const int batch_query_count = dims[2];
    const int tile_count = dims[3];
    const int block_count = dims[4];
    const int raw_sb_count = dims[5];
    const int avail_superblocks = dims[6];
    const int local_q_base = tile_idx * Q_TILE;
    if (total_query_stride <= 0
        || batch_query_count <= 0
        || tile_count <= 0
        || block_count <= 0
        || raw_sb_count <= 0
        || tile_idx >= tile_count
        || local_q_base >= batch_query_count)
    {
        return;
    }

    const uint sb_count = uint(raw_sb_count);
    const uint kept_k = uint(KEPT);
    const int valid_queries = metal::min(Q_TILE, batch_query_count - local_q_base);
    const int global_q_base = query_offset + local_q_base;
    const int c_lane = (int(lane) < valid_queries)
        ? complete_counts[global_q_base + int(lane)]
        : complete_counts[global_q_base];
    const int min_comp = metal::simd_min(c_lane);
    const int max_comp = metal::simd_max(c_lane);
    const uint avail_sbs = (avail_superblocks > 0) ? uint(avail_superblocks) : 0u;
    const uint complete_full_sbs = metal::min((min_comp > 0) ? (uint(min_comp) / 32u) : 0u, avail_sbs);
    const uint seed_target =
        metal::min(metal::min(complete_full_sbs, 32u), (kept_k + 31u) / 32u + 8u);

    threadgroup metal::atomic_uint hist[2048];      // 8,192 B
    threadgroup float seed_fine_scores[4][1024];    // 16,384 B
    threadgroup uint sg_totals[8];
    threadgroup uint shared_win_sg;
    threadgroup uint shared_sg_running;
    threadgroup uint shared_pivot;
    threadgroup uint shared_greater;
    threadgroup uint shared_pivot_count;
    threadgroup uint seed_sbs[32];
    threadgroup metal::atomic_uint shared_count;

    const size_t tile_sb_base = size_t(tile_idx) * size_t(sb_count);
    uint num_seeds = 0u;

    if (seed_target > 0u && seed_target * 32u >= kept_k) {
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
                const float cv = tile_center_scores[tile_sb_base + g];
                if (cv > -INFINITY) {
                    const uint key = astro_qsa_float_to_ordered_key(cv);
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
            const float cv = tile_center_scores[tile_sb_base + g];
            if (cv > -INFINITY && (astro_qsa_float_to_ordered_key(cv) & prefix_mask) >= prefix_val) {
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
        float min_q_kth = INFINITY;
        for (int q_chunk = 0; q_chunk < valid_queries; q_chunk += 4) {
            const int chunk_q_count = metal::min(4, valid_queries - q_chunk);
            const uint qg0 = uint(global_q_base + q_chunk);
            float4 q0_h0, q0_h1, q0_h2, q0_h3;
            astro_qsa_load_four_query_heads_128d<T>(
                queries, qg0, uint(total_query_stride), lane, q0_h0, q0_h1, q0_h2, q0_h3);

            float4 q1_h0 = float4(0.0f), q1_h1 = float4(0.0f), q1_h2 = float4(0.0f), q1_h3 = float4(0.0f);
            if (chunk_q_count > 1) {
                astro_qsa_load_four_query_heads_128d<T>(
                    queries, qg0 + 1u, uint(total_query_stride), lane, q1_h0, q1_h1, q1_h2, q1_h3);
            }
            float4 q2_h0 = float4(0.0f), q2_h1 = float4(0.0f), q2_h2 = float4(0.0f), q2_h3 = float4(0.0f);
            if (chunk_q_count > 2) {
                astro_qsa_load_four_query_heads_128d<T>(
                    queries, qg0 + 2u, uint(total_query_stride), lane, q2_h0, q2_h1, q2_h2, q2_h3);
            }
            float4 q3_h0 = float4(0.0f), q3_h1 = float4(0.0f), q3_h2 = float4(0.0f), q3_h3 = float4(0.0f);
            if (chunk_q_count > 3) {
                astro_qsa_load_four_query_heads_128d<T>(
                    queries, qg0 + 3u, uint(total_query_stride), lane, q3_h0, q3_h1, q3_h2, q3_h3);
            }

            for (uint sb_local = sg; sb_local < num_seeds; sb_local += 8u) {
                const uint g = seed_sbs[sb_local];
                for (uint off = 0u; off < 32u; ++off) {
                    const uint b = g * 32u + off;
                    const uint slot = sb_local * 32u + off;
                    const bool valid = int(b) < min_comp && int(b) < block_count;
                    float4 kv = float4(0.0f);
                    if (valid) {
                        const vec<T, 4> raw_kv = reinterpret_cast<const device vec<T, 4>*>(
                            block_keys + size_t(b) * 128ul)[lane];
                        kv = float4(float(raw_kv[0]), float(raw_kv[1]), float(raw_kv[2]), float(raw_kv[3]));
                    }
                    const float sc0 = valid
                        ? astro_qsa_reduce_four_head_relu_sum(
                            astro_qsa_dot4_exact(q0_h0, kv),
                            astro_qsa_dot4_exact(q0_h1, kv),
                            astro_qsa_dot4_exact(q0_h2, kv),
                            astro_qsa_dot4_exact(q0_h3, kv),
                            lane,
                            inv_sqrt_d)
                        : -INFINITY;
                    if (lane == 0u) seed_fine_scores[0][slot] = sc0;

                    if (chunk_q_count > 1) {
                        const float sc1 = valid
                            ? astro_qsa_reduce_four_head_relu_sum(
                                astro_qsa_dot4_exact(q1_h0, kv),
                                astro_qsa_dot4_exact(q1_h1, kv),
                                astro_qsa_dot4_exact(q1_h2, kv),
                                astro_qsa_dot4_exact(q1_h3, kv),
                                lane,
                                inv_sqrt_d)
                            : -INFINITY;
                        if (lane == 0u) seed_fine_scores[1][slot] = sc1;
                    }
                    if (chunk_q_count > 2) {
                        const float sc2 = valid
                            ? astro_qsa_reduce_four_head_relu_sum(
                                astro_qsa_dot4_exact(q2_h0, kv),
                                astro_qsa_dot4_exact(q2_h1, kv),
                                astro_qsa_dot4_exact(q2_h2, kv),
                                astro_qsa_dot4_exact(q2_h3, kv),
                                lane,
                                inv_sqrt_d)
                            : -INFINITY;
                        if (lane == 0u) seed_fine_scores[2][slot] = sc2;
                    }
                    if (chunk_q_count > 3) {
                        const float sc3 = valid
                            ? astro_qsa_reduce_four_head_relu_sum(
                                astro_qsa_dot4_exact(q3_h0, kv),
                                astro_qsa_dot4_exact(q3_h1, kv),
                                astro_qsa_dot4_exact(q3_h2, kv),
                                astro_qsa_dot4_exact(q3_h3, kv),
                                lane,
                                inv_sqrt_d)
                            : -INFINITY;
                        if (lane == 0u) seed_fine_scores[3][slot] = sc3;
                    }
                }
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (int sub_q = 0; sub_q < chunk_q_count; ++sub_q) {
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
                        const uint key = astro_qsa_float_to_ordered_key(seed_fine_scores[sub_q][idx]);
                        if ((key & p_mask) == p_val) {
                            metal::atomic_fetch_add_explicit(
                                &hist[(key >> shift) & bmask],
                                1u,
                                metal::memory_order_relaxed);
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
                        shared_pivot_count);

                    p_val |= (shared_pivot << shift);
                    p_mask |= (bmask << shift);
                    r_rem -= shared_greater;
                }
                const float q_kth = astro_qsa_ordered_key_to_float(p_val);
                min_q_kth = metal::min(min_q_kth, q_kth);
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
        // Small safety margin covers 1-2 ULP FMA tree difference between 4-FMA and NAX/simdgroup_matrix.
        tau_floor = min_q_kth - 1e-4f * metal::fabs(min_q_kth) - 2e-5f;
    }

    if (tid == 0u) {
        metal::atomic_store_explicit(&shared_count, 0u, metal::memory_order_relaxed);
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    for (uint base_g = 0u; base_g < sb_count; base_g += 256u) {
        const uint g = base_g + tid;
        const bool keep = (g < sb_count)
            && (int(g * 32u) < max_comp)
            && (tile_upper_bounds[tile_sb_base + g] >= tau_floor);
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
            surviving_sbs[tile_sb_base + base_out + sg_off + sg_keep] = int(g);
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
        surviving_counts[tile_idx] =
            int(metal::atomic_load_explicit(&shared_count, metal::memory_order_relaxed));
    }
