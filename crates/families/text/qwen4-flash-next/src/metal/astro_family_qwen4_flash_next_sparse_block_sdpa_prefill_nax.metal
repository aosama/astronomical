// Register-to-register M5 NAX matrix-unit in-place block-indexed sparse GQA
// SDPA for Qwen 4 and Flash-Next prefill (`Q > 16`, `GQA_RATIO = 8`, `D = 256`,
// `COMPRESS = 4`, `Q_TILE = 2`, `TILE_KEYS = 32`, `D_SPLITS = 4`).
//
// Why this register-to-register `(Q_TILE = 2, D_SPLITS = 4)` schedule won
// 12/12 profiler rounds against both SRAM-staged NAX and wider schedules (#3704):
// 1. Loads `Q` directly from `[1, Q_HEADS, Q, D]` once into per-simdgroup NAX
//    registers (eliminating host `pack_queries_for_nax` transpose/padding and
//    per-tile `Q` device reloads).
// 2. Loads scattered K and V blocks directly into `16 x 16` NAX fragments via
//    4 physical token row pointers per lane (`block_slot = sm >> 2`, `sub_token
//    = sm & 3`), eliminating `16 KiB` of `staged_tile` threadgroup SRAM and
//    cutting per-tile barriers from 6 to 2.
// 3. `D_SPLITS = 4` (`D_SLICE = 64` = one 128-byte Apple cache line per
//    simdgroup) halves `Q + O` live registers from 96 to 48 GPRs/thread, and
//    `Q_TILE = 2` keeps total SRAM at `12 KiB <= 16 KiB` (2 threadgroups/core)
//    with zero idle pairs or 3-bucket partitioning. 12-round profiler sweeps at
//    `Q = 2048, K = 16K` beat `(Q=2, D=2)` (`18.86/13.51/11.21 ms`), `(Q=4, D=2)`
//    (`16.93/11.50/9.04 ms`), `(Q=4, D=4)` (`16.27/10.90/8.16 ms`), and scalar
//    `HEADS=2` (`41.3 ms`) with **`11.75 ms` (0%), `7.71 ms` (50%), and `6.60 ms`
//    (75% overlap)** (`-71.7%` to `-84.0%` vs scalar, `~1.9x-2.05x` faster than
//    SRAM-staged NAX), `0 B` `-O2` AIR array `alloca`, and `max_diff = 2.44e-4`.
//
// @header astro_primitive_matrix_unit_tensor_ops.h
// @header astro_family_qwen4_flash_next_sparse_block_sdpa_prefill_nax.h
// @input queries T
// @input key_slab T
// @input value_slab T
// @input kept_blocks uint32_t
// @input query_ends int32_t may-be-small
// @input complete_counts int32_t may-be-small
// @input attention_scale float scalar
// @output attention_output T
// @template T typename
// @template GQA_RATIO int
// @template D int
// @template COMPRESS int
// @template Q_TILE int
// @template TILE_KEYS int
// @compile-with T=bfloat16_t GQA_RATIO=8 D=256 COMPRESS=4 Q_TILE=2 TILE_KEYS=32
// @contract qwen4_exp::sparse_attention_prefill_kernels::sparse_attention_prefill_kernels_tests
// @probe none, the model compares it with dense masked SDPA when it loads (proven_sparse_attention_kernels)

    constexpr int D_SPLITS = 4;
    constexpr int THREAD_COUNT = D_SPLITS * 32;
    constexpr int BLOCKS_PER_TILE = TILE_KEYS / COMPRESS;
    constexpr int D_SLICE = D / D_SPLITS;
    constexpr int MAX_KEPT_PER_QUERY = 512;
    constexpr int MAX_UNION = Q_TILE * MAX_KEPT_PER_QUERY;
    constexpr int HT_SIZE = 2 * MAX_UNION;
    constexpr uint HT_MASK = uint(HT_SIZE - 1);
    constexpr uint HT_EMPTY = 0xFFFFFFFFu;
    constexpr uint BLOCK_ID_MASK = 0x0FFFFFFFu;
    constexpr float LOG2E = 1.4426950408889634f;

    const ushort lane = thread_index_in_simdgroup;
    const ushort d_split = simdgroup_index_in_threadgroup;
    const int thread_index = int(thread_position_in_threadgroup.x);

    const int q_tile_index = int(threadgroup_position_in_grid.y);
    const int kv_head = int(threadgroup_position_in_grid.z);
    const int first_query_index = q_tile_index * Q_TILE;
    const int second_query_index = first_query_index + 1;

    const int query_count = int(kept_blocks_shape[1]);
    const int kept_block_count = int(kept_blocks_shape[2]);
    const int capacity = int(key_slab_shape[2]);
    const size_t head_offset = (size_t)kv_head * (size_t)capacity * (size_t)D;

    const short quad = short(lane >> 2);
    const short fragment_row = (quad & 4) | ((short(lane) >> 1) & 3);
    const short fragment_column = ((quad & 2) | (short(lane) & 1)) * 4;
    const int lane_block_offset = int(fragment_column / COMPRESS);

    // `ht` (Phase 1 dedup, 8 KiB) and bank-conflict-free SoA `split_scores`
    // (Phase 2, 8 KiB) share the same union alongside `union_list` (4 KiB),
    // keeping total threadgroup SRAM at 12 KiB <= 16 KiB (2 threadgroups/core).
    union SharedWorkspace {
        metal::atomic_uint ht[HT_SIZE];
        float split_scores[D_SPLITS][16 * 32];
    };
    threadgroup SharedWorkspace workspace;
    threadgroup uint union_list[MAX_UNION];
    threadgroup metal::atomic_uint union_counter;
    threadgroup int tg_complete_counts[Q_TILE];
    threadgroup int tg_tail_starts[Q_TILE];
    threadgroup int tg_tail_counts[Q_TILE];

    if (thread_index < Q_TILE) {
        const int query_index = first_query_index + thread_index;
        if (query_index < query_count) {
            const int complete_block_count = metal::max(0, complete_counts[query_index]);
            const int tail_start = complete_block_count * COMPRESS;
            tg_complete_counts[thread_index] = complete_block_count;
            tg_tail_starts[thread_index] = tail_start;
            tg_tail_counts[thread_index] = metal::min(
                COMPRESS, metal::max(0, query_ends[query_index] - tail_start));
        } else {
            tg_complete_counts[thread_index] = 0;
            tg_tail_starts[thread_index] = 0;
            tg_tail_counts[thread_index] = 0;
        }
    }

    // 1. Deduplicate `kept_blocks` across the 2 queries in SRAM.
    for (int hash_slot = thread_index; hash_slot < HT_SIZE; hash_slot += THREAD_COUNT) {
        metal::atomic_store_explicit(
            &workspace.ht[hash_slot], HT_EMPTY, metal::memory_order_relaxed);
    }
    if (thread_index == 0) {
        metal::atomic_store_explicit(&union_counter, 0u, metal::memory_order_relaxed);
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    for (int query_slot = 0; query_slot < Q_TILE; ++query_slot) {
        const int query_index = first_query_index + query_slot;
        if (query_index < query_count) {
            const uint query_bit = 1u << (28u + uint(query_slot));
            const size_t row_base = (size_t)query_index * (size_t)kept_block_count;
            const uint max_valid_block = uint(tg_complete_counts[query_slot]);
            for (int kept_index = thread_index; kept_index < kept_block_count;
                 kept_index += THREAD_COUNT) {
                const uint block_id = kept_blocks[row_base + kept_index];
                if (block_id >= max_valid_block || block_id > BLOCK_ID_MASK) {
                    continue;
                }
                uint hash_slot = (block_id * 2654435761u) & HT_MASK;
                while (true) {
                    uint current_entry = metal::atomic_load_explicit(
                        &workspace.ht[hash_slot], metal::memory_order_relaxed);
                    if (current_entry == HT_EMPTY) {
                        uint expected_empty = HT_EMPTY;
                        if (metal::atomic_compare_exchange_weak_explicit(
                                &workspace.ht[hash_slot],
                                &expected_empty,
                                block_id | query_bit,
                                metal::memory_order_relaxed,
                                metal::memory_order_relaxed)) {
                            break;
                        }
                        current_entry = expected_empty;
                    }
                    if ((current_entry & BLOCK_ID_MASK) == block_id) {
                        metal::atomic_fetch_or_explicit(
                            &workspace.ht[hash_slot], query_bit, metal::memory_order_relaxed);
                        break;
                    }
                    hash_slot = (hash_slot + 1u) & HT_MASK;
                }
            }
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    // Compact occupied hash-table slots into `union_list` with SIMD aggregation.
    for (int hash_base = 0; hash_base < HT_SIZE; hash_base += THREAD_COUNT) {
        const uint entry = metal::atomic_load_explicit(
            &workspace.ht[hash_base + thread_index], metal::memory_order_relaxed);
        const bool is_valid = (entry != HT_EMPTY);
        const uint lane_rank = metal::simd_prefix_exclusive_sum(uint(is_valid));
        const uint simd_count = metal::simd_sum(uint(is_valid));
        uint write_base = 0u;
        if (lane == 0u && simd_count > 0u) {
            write_base = metal::atomic_fetch_add_explicit(
                &union_counter, simd_count, metal::memory_order_relaxed);
        }
        write_base = metal::simd_broadcast_first(write_base);
        if (is_valid) {
            union_list[write_base + lane_rank] = entry;
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const uint total_union =
        metal::atomic_load_explicit(&union_counter, metal::memory_order_relaxed);

    // 2. Load this simdgroup's `Q` slice once from `[1, Q_HEADS, Q, D]` into
    //    registers and zero its `O` accumulators.
    const bool has_qa = first_query_index < query_count;
    const bool has_qb = second_query_index < query_count;
    const uint query_head = uint(kv_head * GQA_RATIO) + uint(fragment_row);
    const int dim_offset = int(d_split) * D_SLICE;
    const size_t q_head_stride = (size_t)query_head * (size_t)query_count;
    const size_t q_col_offset = (size_t)(dim_offset + int(fragment_column));
    const device T* qa_ptr = has_qa
        ? (queries + (q_head_stride + (size_t)first_query_index) * (size_t)D + q_col_offset)
        : nullptr;
    const device T* qb_ptr = has_qb
        ? (queries + (q_head_stride + (size_t)second_query_index) * (size_t)D + q_col_offset)
        : nullptr;

    AstroSparseNaxSlice4<T> q_slice;
    astro_sparse_nax_load_q_slice(q_slice, qa_ptr, qb_ptr, has_qa, has_qb);

    AstroSparseNaxSlice4<float> o_slice;
    astro_sparse_nax_zero_slice(o_slice);

    const float scale_log2e = attention_scale * LOG2E;
    const int first_tail_count = tg_tail_counts[0];
    const int second_tail_count = tg_tail_counts[1];
    const bool any_tail = (first_tail_count > 0) || (second_tail_count > 0);

    const int sub_token = int(fragment_row & 3);
    const int slot0 = int(fragment_row >> 2);
    const int slot1 = 2 + slot0;
    const int slot2 = 4 + slot0;
    const int slot3 = 6 + slot0;
    const device T* key_base = key_slab + head_offset + q_col_offset;
    const device T* val_base = value_slab + head_offset + q_col_offset;

    float first_maximum = -INFINITY;
    float second_maximum = -INFINITY;
    float first_sum = 0.0f;
    float second_sum = 0.0f;

    // 3. Stream over 32-key tiles directly from device K/V into NAX registers.
    const uint main_tile_count =
        (total_union + uint(BLOCKS_PER_TILE) - 1u) / uint(BLOCKS_PER_TILE);
    const uint total_tile_count = main_tile_count + (any_tail ? 1u : 0u);

    for (uint tile_index = 0u; tile_index < total_tile_count; ++tile_index) {
        const bool is_tail_tile = (tile_index == main_tile_count);
        const uint block_start = tile_index * uint(BLOCKS_PER_TILE);
        const int blocks_in_tile = is_tail_tile
            ? 0
            : int(metal::min(uint(BLOCKS_PER_TILE), total_union - block_start));
        const bool is_full_complete_tile =
            (!is_tail_tile) && (blocks_in_tile == BLOCKS_PER_TILE);

        metal::vec<float, 8> s0 = metal::vec<float, 8>(0.0f);
        metal::vec<float, 8> s1 = metal::vec<float, 8>(0.0f);

        if (is_full_complete_tile) {
            const device T* k0 = key_base
                + ((size_t)(union_list[block_start + uint(slot0)] & BLOCK_ID_MASK)
                    * (size_t)COMPRESS + (size_t)sub_token) * (size_t)D;
            const device T* k1 = key_base
                + ((size_t)(union_list[block_start + uint(slot1)] & BLOCK_ID_MASK)
                    * (size_t)COMPRESS + (size_t)sub_token) * (size_t)D;
            const device T* k2 = key_base
                + ((size_t)(union_list[block_start + uint(slot2)] & BLOCK_ID_MASK)
                    * (size_t)COMPRESS + (size_t)sub_token) * (size_t)D;
            const device T* k3 = key_base
                + ((size_t)(union_list[block_start + uint(slot3)] & BLOCK_ID_MASK)
                    * (size_t)COMPRESS + (size_t)sub_token) * (size_t)D;
            astro_sparse_nax_score_slice_valid(s0, s1, q_slice, k0, k1, k2, k3);
        } else {
            const bool ok0 = is_tail_tile
                ? ((slot0 < Q_TILE) && (sub_token < tg_tail_counts[slot0]))
                : (slot0 < blocks_in_tile);
            const bool ok1 = is_tail_tile ? false : (slot1 < blocks_in_tile);
            const bool ok2 = is_tail_tile ? false : (slot2 < blocks_in_tile);
            const bool ok3 = is_tail_tile ? false : (slot3 < blocks_in_tile);
            const device T* k0 = ok0
                ? (key_base
                    + (is_tail_tile
                        ? (size_t)(tg_tail_starts[slot0] + sub_token)
                        : ((size_t)(union_list[block_start + uint(slot0)] & BLOCK_ID_MASK)
                            * (size_t)COMPRESS + (size_t)sub_token)) * (size_t)D)
                : nullptr;
            const device T* k1 = ok1
                ? (key_base
                    + ((size_t)(union_list[block_start + uint(slot1)] & BLOCK_ID_MASK)
                        * (size_t)COMPRESS + (size_t)sub_token) * (size_t)D)
                : nullptr;
            const device T* k2 = ok2
                ? (key_base
                    + ((size_t)(union_list[block_start + uint(slot2)] & BLOCK_ID_MASK)
                        * (size_t)COMPRESS + (size_t)sub_token) * (size_t)D)
                : nullptr;
            const device T* k3 = ok3
                ? (key_base
                    + ((size_t)(union_list[block_start + uint(slot3)] & BLOCK_ID_MASK)
                        * (size_t)COMPRESS + (size_t)sub_token) * (size_t)D)
                : nullptr;
            astro_sparse_nax_score_slice_guarded(
                s0, s1, q_slice, k0, k1, k2, k3, ok0, ok1, ok2, ok3);
        }

        // Bank-conflict-free SoA score exchange across the 4 D-split simdgroups
        // summed in identical `(g0 + g1) + (g2 + g3)` order for bit-identical softmax.
        threadgroup float* my_slot = workspace.split_scores[d_split];
        #pragma unroll
        for (int element = 0; element < 8; ++element) {
            my_slot[element * 32 + int(lane)] = s0[element];
            my_slot[(8 + element) * 32 + int(lane)] = s1[element];
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const threadgroup float* g0 = workspace.split_scores[0];
        const threadgroup float* g1 = workspace.split_scores[1];
        const threadgroup float* g2 = workspace.split_scores[2];
        const threadgroup float* g3 = workspace.split_scores[3];
        #pragma unroll
        for (int element = 0; element < 8; ++element) {
            const int i0 = element * 32 + int(lane);
            const int i1 = (8 + element) * 32 + int(lane);
            s0[element] = (g0[i0] + g1[i0]) + (g2[i0] + g3[i0]);
            s1[element] = (g0[i1] + g1[i1]) + (g2[i1] + g3[i1]);
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (is_tail_tile) {
            const bool a_lo_slot = (lane_block_offset == 0);
            const bool b_lo_slot = (lane_block_offset == 1);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                s0[c] = (a_lo_slot && c < first_tail_count)
                    ? (s0[c] * scale_log2e)
                    : -INFINITY;
                s0[4 + c] = (b_lo_slot && c < second_tail_count)
                    ? (s0[4 + c] * scale_log2e)
                    : -INFINITY;
                s1[c] = -INFINITY;
                s1[4 + c] = -INFINITY;
            }
        } else {
            const int b_lo = lane_block_offset;
            const int b_hi = (16 / COMPRESS) + lane_block_offset;
            const uint mask_lo = (b_lo < blocks_in_tile)
                ? (union_list[block_start + uint(b_lo)] >> 28u)
                : 0u;
            const uint mask_hi = (b_hi < blocks_in_tile)
                ? (union_list[block_start + uint(b_hi)] >> 28u)
                : 0u;
            const bool active_a_lo = (mask_lo & 1u) != 0u;
            const bool active_b_lo = (mask_lo & 2u) != 0u;
            const bool active_a_hi = (mask_hi & 1u) != 0u;
            const bool active_b_hi = (mask_hi & 2u) != 0u;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                s0[c] = active_a_lo ? (s0[c] * scale_log2e) : -INFINITY;
                s0[4 + c] = active_b_lo ? (s0[4 + c] * scale_log2e) : -INFINITY;
                s1[c] = active_a_hi ? (s1[c] * scale_log2e) : -INFINITY;
                s1[4 + c] = active_b_hi ? (s1[4 + c] * scale_log2e) : -INFINITY;
            }
        }

        float first_tile_max = metal::max(
            metal::max(metal::max(s0[0], s0[1]), metal::max(s0[2], s0[3])),
            metal::max(metal::max(s1[0], s1[1]), metal::max(s1[2], s1[3])));
        float second_tile_max = metal::max(
            metal::max(metal::max(s0[4], s0[5]), metal::max(s0[6], s0[7])),
            metal::max(metal::max(s1[4], s1[5]), metal::max(s1[6], s1[7])));

        first_tile_max = metal::max(first_tile_max, metal::simd_shuffle_xor(first_tile_max, 1));
        first_tile_max = metal::max(first_tile_max, metal::simd_shuffle_xor(first_tile_max, 8));
        second_tile_max =
            metal::max(second_tile_max, metal::simd_shuffle_xor(second_tile_max, 1));
        second_tile_max =
            metal::max(second_tile_max, metal::simd_shuffle_xor(second_tile_max, 8));

        const float first_next = metal::max(first_maximum, first_tile_max);
        const float second_next = metal::max(second_maximum, second_tile_max);
        const float first_rescale = (first_tile_max == -INFINITY)
            ? 1.0f
            : ((first_maximum == -INFINITY)
                ? 0.0f
                : metal::fast::exp2(first_maximum - first_next));
        const float second_rescale = (second_tile_max == -INFINITY)
            ? 1.0f
            : ((second_maximum == -INFINITY)
                ? 0.0f
                : metal::fast::exp2(second_maximum - second_next));

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            s0[c] = (s0[c] == -INFINITY) ? 0.0f : metal::fast::exp2(s0[c] - first_next);
            s0[4 + c] =
                (s0[4 + c] == -INFINITY) ? 0.0f : metal::fast::exp2(s0[4 + c] - second_next);
            s1[c] = (s1[c] == -INFINITY) ? 0.0f : metal::fast::exp2(s1[c] - first_next);
            s1[4 + c] =
                (s1[4 + c] == -INFINITY) ? 0.0f : metal::fast::exp2(s1[4 + c] - second_next);
        }

        float first_tile_sum = ((s0[0] + s0[1]) + (s0[2] + s0[3]))
            + ((s1[0] + s1[1]) + (s1[2] + s1[3]));
        float second_tile_sum = ((s0[4] + s0[5]) + (s0[6] + s0[7]))
            + ((s1[4] + s1[5]) + (s1[6] + s1[7]));
        first_tile_sum += metal::simd_shuffle_xor(first_tile_sum, 1);
        first_tile_sum += metal::simd_shuffle_xor(first_tile_sum, 8);
        second_tile_sum += metal::simd_shuffle_xor(second_tile_sum, 1);
        second_tile_sum += metal::simd_shuffle_xor(second_tile_sum, 8);

        if (first_tile_max != -INFINITY) {
            first_sum = first_sum * first_rescale + first_tile_sum;
            first_maximum = first_next;
        }
        if (second_tile_max != -INFINITY) {
            second_sum = second_sum * second_rescale + second_tile_sum;
            second_maximum = second_next;
        }
        if (first_rescale != 1.0f || second_rescale != 1.0f) {
            astro_sparse_nax_rescale_slice(o_slice, first_rescale, second_rescale);
        }

        // Convert probabilities to bf16 (same exponent range as fp32, zero
        // subnormal rescaling) and stream `V` in `ik`-outer order so only two
        // device pointers are live at once per 128-byte cache-line sweep.
        const metal::vec<T, 8> p0 = metal::vec<T, 8>(s0);
        const metal::vec<T, 8> p1 = metal::vec<T, 8>(s1);
        if (is_full_complete_tile) {
            const device T* v0 = val_base
                + ((size_t)(union_list[block_start + uint(slot0)] & BLOCK_ID_MASK)
                    * (size_t)COMPRESS + (size_t)sub_token) * (size_t)D;
            const device T* v1 = val_base
                + ((size_t)(union_list[block_start + uint(slot1)] & BLOCK_ID_MASK)
                    * (size_t)COMPRESS + (size_t)sub_token) * (size_t)D;
            astro_sparse_nax_pv_half_valid(o_slice, p0, v0, v1);
            const device T* v2 = val_base
                + ((size_t)(union_list[block_start + uint(slot2)] & BLOCK_ID_MASK)
                    * (size_t)COMPRESS + (size_t)sub_token) * (size_t)D;
            const device T* v3 = val_base
                + ((size_t)(union_list[block_start + uint(slot3)] & BLOCK_ID_MASK)
                    * (size_t)COMPRESS + (size_t)sub_token) * (size_t)D;
            astro_sparse_nax_pv_half_valid(o_slice, p1, v2, v3);
        } else {
            const bool ok0 = is_tail_tile
                ? ((slot0 < Q_TILE) && (sub_token < tg_tail_counts[slot0]))
                : (slot0 < blocks_in_tile);
            const bool ok1 = is_tail_tile ? false : (slot1 < blocks_in_tile);
            const device T* v0 = ok0
                ? (val_base
                    + (is_tail_tile
                        ? (size_t)(tg_tail_starts[slot0] + sub_token)
                        : ((size_t)(union_list[block_start + uint(slot0)] & BLOCK_ID_MASK)
                            * (size_t)COMPRESS + (size_t)sub_token)) * (size_t)D)
                : nullptr;
            const device T* v1 = ok1
                ? (val_base
                    + ((size_t)(union_list[block_start + uint(slot1)] & BLOCK_ID_MASK)
                        * (size_t)COMPRESS + (size_t)sub_token) * (size_t)D)
                : nullptr;
            astro_sparse_nax_pv_half_guarded(o_slice, p0, v0, v1, ok0, ok1);
            if (!is_tail_tile) {
                const bool ok2 = slot2 < blocks_in_tile;
                const bool ok3 = slot3 < blocks_in_tile;
                const device T* v2 = ok2
                    ? (val_base
                        + ((size_t)(union_list[block_start + uint(slot2)] & BLOCK_ID_MASK)
                            * (size_t)COMPRESS + (size_t)sub_token) * (size_t)D)
                    : nullptr;
                const device T* v3 = ok3
                    ? (val_base
                        + ((size_t)(union_list[block_start + uint(slot3)] & BLOCK_ID_MASK)
                            * (size_t)COMPRESS + (size_t)sub_token) * (size_t)D)
                    : nullptr;
                astro_sparse_nax_pv_half_guarded(o_slice, p1, v2, v3, ok2, ok3);
            }
        }
    }

    // 4. Epilogue: normalize and store directly to `[1, Q_HEADS, Q, D]`.
    const float first_inverse_sum = (first_sum > 0.0f) ? (1.0f / first_sum) : 0.0f;
    const float second_inverse_sum = (second_sum > 0.0f) ? (1.0f / second_sum) : 0.0f;
    device T* oa_ptr = has_qa
        ? (attention_output + (q_head_stride + (size_t)first_query_index) * (size_t)D + q_col_offset)
        : nullptr;
    device T* ob_ptr = has_qb
        ? (attention_output + (q_head_stride + (size_t)second_query_index) * (size_t)D + q_col_offset)
        : nullptr;
    astro_sparse_nax_store_o_slice(
        o_slice, oa_ptr, ob_ptr, has_qa, has_qb, first_inverse_sum, second_inverse_sum);
