// SPDX-License-Identifier: Apache-2.0
// Single-threadgroup GPU expert bucketizer for Inkling-2 grouped MoE decode
// and speculative verify (`T <= 32`, `TOPK = 8`, `E <= 128`, tile width = 4).
//
// Groups all `T * TOPK` routed `(token, slot)` pairs by expert id in SRAM and
// emits fixed-width tiles of 1..4 pairs sharing one expert weight matrix read.
// Replaces `SortedPairs` (two `argsort_axis`, `floor_divide`, and two
// `take_axis` launches per layer) with one ~1.5 us launch and zero host sync.
//
// @input table_rows uint32_t may-be-small
// @input expert_count int32_t scalar
// @output tile_meta uint32_t
// @output tile_pairs uint32_t
// @output active_tiles uint32_t
// @compile-with
// @contract inkling2 network::experts::grouped_fp_moe_kernels::grouped_fp_moe_kernels_tests
// @probe none, verified by GPU exactness contract against composed expert_mixture

    threadgroup uint32_t tg_rows[256];
    threadgroup uint32_t sg_totals[4];

    const uint tid = thread_position_in_threadgroup.x;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;

    const uint t_count = uint(table_rows_shape[0]);
    const uint top_k = uint(table_rows_shape[1]);
    const uint total_pairs = t_count * top_k;

    for (uint p = tid; p < total_pairs; p += 128u) {
        tg_rows[p] = table_rows[p];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint my_count = 0u;
    if (tid < uint(expert_count)) {
        for (uint p = 0u; p < total_pairs; ++p) {
            my_count += uint(tg_rows[p] == tid);
        }
    }

    const uint my_tiles = (my_count + 3u) >> 2;
    const uint sg_excl = simd_prefix_exclusive_sum(my_tiles);
    if (simd_lid == 31u) {
        sg_totals[simd_gid] = sg_excl + my_tiles;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_base = 0u;
    if (simd_gid > 0u) sg_base += sg_totals[0];
    if (simd_gid > 1u) sg_base += sg_totals[1];
    if (simd_gid > 2u) sg_base += sg_totals[2];
    const uint my_tile_base = sg_base + sg_excl;

    if (tid == 127u) {
        active_tiles[0] = my_tile_base + my_tiles;
    }

    if (my_count > 0u) {
        uint seen = 0u;
        for (uint p = 0u; p < total_pairs; ++p) {
            if (tg_rows[p] == tid) {
                const uint t_off = seen >> 2;
                const uint lane_in_tile = seen & 3u;
                const uint tile_idx = my_tile_base + t_off;
                const uint tok = p / top_k;
                const uint slot = p - tok * top_k;
                tile_pairs[tile_idx * 4u + lane_in_tile] = (tok << 8) | slot;
                if (lane_in_tile == 0u) {
                    const uint rem = my_count - (t_off << 2);
                    tile_meta[tile_idx * 2u + 0u] = tid;
                    tile_meta[tile_idx * 2u + 1u] = (rem < 4u) ? rem : 4u;
                }
                seen += 1u;
            }
        }
    }
