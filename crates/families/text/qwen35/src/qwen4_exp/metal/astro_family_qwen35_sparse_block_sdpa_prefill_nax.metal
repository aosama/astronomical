// M5 NAX matrix-unit in-place block-indexed sparse GQA SDPA for Qwen 4 and
// Flash-Next prefill (`Q > 16`, `GQA_RATIO = 8`, `D = 256`, `COMPRESS = 4`).
//
// Why this kernel replaces the scalar zero-SRAM prefill SDPA on M5 GPUs:
// 1. The scalar kernel ran 4 independent simdgroups per KV head (`HEADS_PER_SIMD = 2`),
//    re-reading every K/V block 4x and executing 68.9 GFLOPs/layer on ~4 TFLOP/s
//    scalar FP32 FMAs (`36.79 ms/layer` at 16K context vs `2.71 ms` NAX ceiling).
// 2. Grouping `Q_TILE = 4` consecutive queries (`32` query vectors packed into
//    two 16-row NAX tiles) deduplicates their `kept_blocks` via an on-the-fly
//    linear-probing hash table staged inside the K/V SRAM union before the
//    attention loop, sharing every K/V load across all 8 GQA heads AND across
//    overlapping consecutive queries, then scoring/accumulating on M5 NAX
//    `matmul2d` matrix units (`16 x 32 x 256` and `16 x 128 x 32`).
// 3. The compacted union is partitioned into 3 buckets (`both pairs`, `pair 0
//    only`, `pair 1 only`) so an idle pair skips `matmul2d` completely even at
//    0% cross-query overlap. 12-round `mlx-performance-profiler` schedule races
//    at `Q = 2048, K = 16K` proved `Q_TILE = 4, TILE_KEYS = 32` beats `Q_TILE = 2`
//    (64 threads/TG occupancy), `TILE_KEYS = 16` dual-KV (2x softmax passes), and
//    unbucketed `Q_TILE = 8/16` direct-bitmask variants across 0%, 50%, and 75%
//    overlap (`-13.6%`, `-42.2%`, and `-56.4%` vs scalar, 12/12 rounds).
//
// @header astro_primitive_matrix_unit_tensor_ops.h
// @input packed_queries T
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
// @compile-with T=bfloat16_t GQA_RATIO=8 D=256 COMPRESS=4 Q_TILE=4 TILE_KEYS=32
// @contract qwen4_exp::sparse_attention_prefill_kernels::sparse_attention_prefill_kernels_tests
// @probe none, the model compares it with dense masked SDPA when it loads (proven_sparse_attention_kernels)

    constexpr int ROW_TILES = Q_TILE / 2;
    constexpr int THREAD_COUNT = ROW_TILES * 64;
    constexpr int BLOCKS_PER_TILE = TILE_KEYS / COMPRESS;
    constexpr int MAX_KEPT_PER_QUERY = 512;
    constexpr int MAX_UNION = Q_TILE * MAX_KEPT_PER_QUERY;
    constexpr int HT_SIZE = 2 * MAX_UNION;
    constexpr uint HT_MASK = uint(HT_SIZE - 1);
    constexpr uint HT_EMPTY = 0xFFFFFFFFu;
    constexpr uint BLOCK_ID_MASK = 0x0FFFFFFFu;
    constexpr float LOG2E = 1.4426950408889634f;
    // Scale fp16 probabilities by 2^14 to avoid fp16 subnormal underflow on
    // small softmax weights (exact power-of-two scaling, identical to
    // `astro_family_qwen35_row_exact_tree_attention_partials.metal`).
    constexpr float PROBABILITY_SCALE = 16384.0f;

    const ushort lane = thread_index_in_simdgroup;
    const ushort simdgroup = simdgroup_index_in_threadgroup;
    const int thread_index = int(thread_position_in_threadgroup.x);
    const int row_tile = int(simdgroup >> 1);
    const bool upper_half = (simdgroup & 1) != 0;

    const int q_tile_index = int(threadgroup_position_in_grid.y);
    const int kv_head = int(threadgroup_position_in_grid.z);
    const int q_tile_base = q_tile_index * Q_TILE;

    const int query_count = int(kept_blocks_shape[1]);
    const int kept_block_count = int(kept_blocks_shape[2]);
    const int padded_vectors = int(packed_queries_shape[2]);
    const int capacity = int(key_slab_shape[2]);
    const size_t head_offset = (size_t)kv_head * (size_t)capacity * (size_t)D;

    const short quad = short(lane >> 2);
    const short fragment_row = (quad & 4) | ((short(lane) >> 1) & 3);
    const short fragment_column = ((quad & 2) | (short(lane) & 1)) * 4;
    const int lane_block_offset = int(fragment_column / COMPRESS);

    // `staged_tile` and the hash table live in the same SRAM union: the hash
    // table finishes compacting into `union_list` before the K/V loop starts,
    // saving 8-16 KiB of threadgroup SRAM.
    union SharedWorkspace {
        T staged_tile[TILE_KEYS * D];
        metal::atomic_uint ht[HT_SIZE];
    };
    threadgroup SharedWorkspace workspace;
    threadgroup uint union_list[MAX_UNION];
    threadgroup metal::atomic_uint bucket_counts[3];
    threadgroup uint tile_masks[BLOCKS_PER_TILE];

    int complete_block_counts[Q_TILE];
    int tail_starts[Q_TILE];
    int tail_counts[Q_TILE];
    #pragma unroll
    for (int query_slot = 0; query_slot < Q_TILE; ++query_slot) {
        const int query_index = q_tile_base + query_slot;
        if (query_index < query_count) {
            const int complete_block_count = complete_counts[query_index];
            complete_block_counts[query_slot] = complete_block_count;
            tail_starts[query_slot] = complete_block_count * COMPRESS;
            tail_counts[query_slot] = metal::min(
                COMPRESS, metal::max(0, query_ends[query_index] - tail_starts[query_slot]));
        } else {
            complete_block_counts[query_slot] = 0;
            tail_starts[query_slot] = 0;
            tail_counts[query_slot] = 0;
        }
    }

    // 1. Deduplicate `kept_blocks` across the `Q_TILE` queries in SRAM.
    for (int hash_slot = thread_index; hash_slot < HT_SIZE; hash_slot += THREAD_COUNT) {
        metal::atomic_store_explicit(
            &workspace.ht[hash_slot], HT_EMPTY, metal::memory_order_relaxed);
    }
    if (thread_index < 3) {
        metal::atomic_store_explicit(&bucket_counts[thread_index], 0u, metal::memory_order_relaxed);
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    for (int query_slot = 0; query_slot < Q_TILE; ++query_slot) {
        const int query_index = q_tile_base + query_slot;
        if (query_index < query_count) {
            const uint query_bit = 1u << (28u + uint(query_slot));
            const size_t row_base = (size_t)query_index * (size_t)kept_block_count;
            const int max_valid_block = complete_block_counts[query_slot];
            for (int kept_index = thread_index; kept_index < kept_block_count;
                 kept_index += THREAD_COUNT) {
                const uint block_id = kept_blocks[row_base + kept_index];
                if (int(block_id) >= max_valid_block) {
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
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    // Compact occupied hash-table slots into `union_list`, partitioned into
    // [both pairs | pair 0 only | pair 1 only] so an idle pair skips NAX
    // matmuls completely on non-shared tiles.
    for (int hash_slot = thread_index; hash_slot < HT_SIZE; hash_slot += THREAD_COUNT) {
        const uint entry = metal::atomic_load_explicit(
            &workspace.ht[hash_slot], metal::memory_order_relaxed);
        if (entry != HT_EMPTY) {
            const uint query_mask = entry >> 28u;
            const uint has_pair_zero = (query_mask & 0x3u) != 0u ? 1u : 0u;
            const uint has_pair_one = (query_mask & 0xCu) != 0u ? 1u : 0u;
            const uint bucket = (has_pair_zero & has_pair_one) ? 0u : (has_pair_zero ? 1u : 2u);
            metal::atomic_fetch_add_explicit(
                &bucket_counts[bucket], 1u, metal::memory_order_relaxed);
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const uint shared_bucket_count =
        metal::atomic_load_explicit(&bucket_counts[0], metal::memory_order_relaxed);
    const uint pair_zero_bucket_count =
        metal::atomic_load_explicit(&bucket_counts[1], metal::memory_order_relaxed);
    const uint pair_one_bucket_count =
        metal::atomic_load_explicit(&bucket_counts[2], metal::memory_order_relaxed);
    const uint total_union = shared_bucket_count + pair_zero_bucket_count + pair_one_bucket_count;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (thread_index == 0) {
        metal::atomic_store_explicit(&bucket_counts[0], 0u, metal::memory_order_relaxed);
        metal::atomic_store_explicit(
            &bucket_counts[1], shared_bucket_count, metal::memory_order_relaxed);
        metal::atomic_store_explicit(
            &bucket_counts[2],
            shared_bucket_count + pair_zero_bucket_count,
            metal::memory_order_relaxed);
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (int hash_slot = thread_index; hash_slot < HT_SIZE; hash_slot += THREAD_COUNT) {
        const uint entry = metal::atomic_load_explicit(
            &workspace.ht[hash_slot], metal::memory_order_relaxed);
        if (entry != HT_EMPTY) {
            const uint query_mask = entry >> 28u;
            const uint has_pair_zero = (query_mask & 0x3u) != 0u ? 1u : 0u;
            const uint has_pair_one = (query_mask & 0xCu) != 0u ? 1u : 0u;
            const uint bucket = (has_pair_zero & has_pair_one) ? 0u : (has_pair_zero ? 1u : 2u);
            const uint union_position = metal::atomic_fetch_add_explicit(
                &bucket_counts[bucket], 1u, metal::memory_order_relaxed);
            union_list[union_position] = entry;
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    // 2. Configure NAX `matmul2d` operations over this pair's 16 query vectors.
    tensor<device T, dextents<int32_t, 2>, tensor_inline> query_tensor(
        (device T*)packed_queries + (int64_t)kv_head * (int64_t)padded_vectors * (int64_t)D,
        dextents<int32_t, 2>(D, padded_vectors));
    tensor<threadgroup T, dextents<int32_t, 2>, tensor_inline> key_tile_tensor(
        workspace.staged_tile, dextents<int32_t, 2>(D, TILE_KEYS));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> probability_tensor(
        (threadgroup half*)workspace.staged_tile, dextents<int32_t, 2>(TILE_KEYS, 16));

    constexpr auto score_descriptor = matmul2d_descriptor(
        16, TILE_KEYS, D, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto output_descriptor = matmul2d_descriptor(
        16, 128, TILE_KEYS, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<score_descriptor, execution_simdgroup> score_operation;
    matmul2d<output_descriptor, execution_simdgroup> output_operation;

    const int pair_query_vector_base = (q_tile_base + 2 * row_tile) * GQA_RATIO;
    auto query_rows = query_tensor.slice(0, pair_query_vector_base);
    auto value_half = key_tile_tensor.slice(upper_half ? 128 : 0, 0);
    auto output = output_operation.template get_destination_cooperative_tensor<
        decltype(probability_tensor), decltype(value_half), float>();
    #pragma unroll
    for (int element = 0; element < 64; ++element) {
        output[element] = 0.0f;
    }

    const float scale_log2e = attention_scale * LOG2E;
    const uint bit_a = 1u << uint(2 * row_tile);
    const uint bit_b = 1u << uint(2 * row_tile + 1);
    const uint pair_mask_bits = bit_a | bit_b;

    float first_maximum = -INFINITY;
    float second_maximum = -INFINITY;
    float first_sum = 0.0f;
    float second_sum = 0.0f;

    // 3. Unified loop over complete-block tiles in `union_list` plus one optional
    //    final tile carrying each query's unfinished tail (`Q_TILE <= BLOCKS_PER_TILE`).
    bool any_tail = false;
    #pragma unroll
    for (int query_slot = 0; query_slot < Q_TILE; ++query_slot) {
        any_tail = any_tail || (tail_counts[query_slot] > 0);
    }
    const int first_tail_slot = 2 * row_tile;
    const int second_tail_slot = first_tail_slot + 1;
    const uint main_tile_count = (total_union + uint(BLOCKS_PER_TILE) - 1u) / uint(BLOCKS_PER_TILE);
    const uint total_tile_count = main_tile_count + (any_tail ? 1u : 0u);

    for (uint tile_index = 0u; tile_index < total_tile_count; ++tile_index) {
        const bool is_tail_tile = (tile_index == main_tile_count);
        const uint block_start = tile_index * uint(BLOCKS_PER_TILE);
        const int blocks_in_tile = is_tail_tile
            ? 0
            : int(metal::min(uint(BLOCKS_PER_TILE), total_union - block_start));
        if (!is_tail_tile && thread_index < BLOCKS_PER_TILE) {
            tile_masks[thread_index] = (thread_index < blocks_in_tile)
                ? (union_list[block_start + uint(thread_index)] >> 28u)
                : 0u;
        }
        for (int load_index = thread_index; load_index < TILE_KEYS * (D / 8);
             load_index += THREAD_COUNT) {
            const int tile_token = load_index / (D / 8);
            const int column_offset = (load_index % (D / 8)) * 8;
            const int block_slot = tile_token / COMPRESS;
            const int sub_token = tile_token % COMPRESS;
            vec<T, 8> loaded_keys = vec<T, 8>(T(0.0f));
            if (is_tail_tile) {
                if (block_slot < Q_TILE && sub_token < tail_counts[block_slot]) {
                    const size_t physical_token = (size_t)(tail_starts[block_slot] + sub_token);
                    loaded_keys = *(const device vec<T, 8>*)(
                        key_slab + head_offset + physical_token * (size_t)D + (size_t)column_offset);
                }
            } else if (block_slot < blocks_in_tile) {
                const uint block_id = union_list[block_start + uint(block_slot)] & BLOCK_ID_MASK;
                const size_t physical_token = (size_t)block_id * (size_t)COMPRESS + (size_t)sub_token;
                loaded_keys = *(const device vec<T, 8>*)(
                    key_slab + head_offset + physical_token * (size_t)D + (size_t)column_offset);
            }
            *(threadgroup vec<T, 8>*)(workspace.staged_tile + tile_token * D + column_offset) =
                loaded_keys;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        bool pair_has_work = false;
        if (is_tail_tile) {
            pair_has_work =
                (tail_counts[first_tail_slot] > 0) || (tail_counts[second_tail_slot] > 0);
        } else {
            uint tile_pair_any = 0u;
            #pragma unroll
            for (int slot_index = 0; slot_index < BLOCKS_PER_TILE; ++slot_index) {
                tile_pair_any |= tile_masks[slot_index];
            }
            pair_has_work = (tile_pair_any & pair_mask_bits) != 0u;
        }

        auto probabilities = score_operation.template get_destination_cooperative_tensor<
            decltype(query_rows), decltype(key_tile_tensor), half>();
        if (pair_has_work) {
            auto scores = score_operation.template get_destination_cooperative_tensor<
                decltype(query_rows), decltype(key_tile_tensor), float>();
            score_operation.run(query_rows, key_tile_tensor, scores);

            float tile_scores[TILE_KEYS / 2];
            #pragma unroll
            for (int element = 0; element < TILE_KEYS / 2; ++element) {
                const int block_slot = (element >> 3) * (16 / COMPRESS) + lane_block_offset;
                const bool is_second = (element & 4) != 0;
                bool is_active = false;
                if (is_tail_tile) {
                    const int sub_token = element & (COMPRESS - 1);
                    const int own_slot = is_second ? second_tail_slot : first_tail_slot;
                    is_active = (block_slot == own_slot) && (sub_token < tail_counts[own_slot]);
                } else {
                    is_active = (tile_masks[block_slot] & (is_second ? bit_b : bit_a)) != 0u;
                }
                tile_scores[element] = is_active ? (scores[element] * scale_log2e) : -INFINITY;
            }

            float first_tile_max = -INFINITY;
            float second_tile_max = -INFINITY;
            #pragma unroll
            for (int element = 0; element < TILE_KEYS / 2; ++element) {
                if (element & 4) {
                    second_tile_max = metal::max(second_tile_max, tile_scores[element]);
                } else {
                    first_tile_max = metal::max(first_tile_max, tile_scores[element]);
                }
            }
            first_tile_max = metal::max(first_tile_max, metal::simd_shuffle_xor(first_tile_max, 1));
            first_tile_max = metal::max(first_tile_max, metal::simd_shuffle_xor(first_tile_max, 8));
            second_tile_max = metal::max(second_tile_max, metal::simd_shuffle_xor(second_tile_max, 1));
            second_tile_max = metal::max(second_tile_max, metal::simd_shuffle_xor(second_tile_max, 8));

            const float first_next = metal::max(first_maximum, first_tile_max);
            const float second_next = metal::max(second_maximum, second_tile_max);
            const float first_rescale = (first_tile_max == -INFINITY)
                ? 1.0f
                : ((first_maximum == -INFINITY) ? 0.0f : metal::fast::exp2(first_maximum - first_next));
            const float second_rescale = (second_tile_max == -INFINITY)
                ? 1.0f
                : ((second_maximum == -INFINITY) ? 0.0f : metal::fast::exp2(second_maximum - second_next));

            float weights[TILE_KEYS / 2];
            #pragma unroll
            for (int element = 0; element < TILE_KEYS / 2; ++element) {
                weights[element] = (tile_scores[element] == -INFINITY)
                    ? 0.0f
                    : metal::fast::exp2(tile_scores[element] - ((element & 4) ? second_next : first_next));
            }
            float first_tile_sum = 0.0f;
            float second_tile_sum = 0.0f;
            #pragma unroll
            for (int key_half = 0; key_half < TILE_KEYS / 16; ++key_half) {
                first_tile_sum += (weights[key_half * 8] + weights[key_half * 8 + 1])
                    + (weights[key_half * 8 + 2] + weights[key_half * 8 + 3]);
                second_tile_sum += (weights[key_half * 8 + 4] + weights[key_half * 8 + 5])
                    + (weights[key_half * 8 + 6] + weights[key_half * 8 + 7]);
            }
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
            #pragma unroll
            for (int element = 0; element < TILE_KEYS / 2; ++element) {
                probabilities[element] = half(weights[element] * PROBABILITY_SCALE);
            }
            #pragma unroll
            for (int element = 0; element < 64; ++element) {
                output[element] *= (element & 4) ? second_rescale : first_rescale;
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        for (int load_index = thread_index; load_index < TILE_KEYS * (D / 8);
             load_index += THREAD_COUNT) {
            const int tile_token = load_index / (D / 8);
            const int column_offset = (load_index % (D / 8)) * 8;
            const int block_slot = tile_token / COMPRESS;
            const int sub_token = tile_token % COMPRESS;
            vec<T, 8> loaded_values = vec<T, 8>(T(0.0f));
            if (is_tail_tile) {
                if (block_slot < Q_TILE && sub_token < tail_counts[block_slot]) {
                    const size_t physical_token = (size_t)(tail_starts[block_slot] + sub_token);
                    loaded_values = *(const device vec<T, 8>*)(
                        value_slab + head_offset + physical_token * (size_t)D + (size_t)column_offset);
                }
            } else if (block_slot < blocks_in_tile) {
                const uint block_id = union_list[block_start + uint(block_slot)] & BLOCK_ID_MASK;
                const size_t physical_token = (size_t)block_id * (size_t)COMPRESS + (size_t)sub_token;
                loaded_values = *(const device vec<T, 8>*)(
                    value_slab + head_offset + physical_token * (size_t)D + (size_t)column_offset);
            }
            *(threadgroup vec<T, 8>*)(workspace.staged_tile + tile_token * D + column_offset) =
                loaded_values;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (pair_has_work) {
            auto probability_input = output_operation.template get_left_input_cooperative_tensor<
                half, T, float>(probabilities);
            output_operation.run(probability_input, value_half, output);
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    // 5. Epilogue: normalize and store directly to `[1, Q_HEADS, Q, D]`.
    const float first_inv = (first_sum > 0.0f) ? (1.0f / (first_sum * PROBABILITY_SCALE)) : 0.0f;
    const float second_inv = (second_sum > 0.0f) ? (1.0f / (second_sum * PROBABILITY_SCALE)) : 0.0f;
    const int first_query_index = q_tile_base + 2 * row_tile;
    const int second_query_index = first_query_index + 1;
    const uint query_head = uint(kv_head * GQA_RATIO) + uint(fragment_row);
    #pragma unroll
    for (int pair = 0; pair < 16; ++pair) {
        const bool is_second = (pair & 1) != 0;
        const int query_index = is_second ? second_query_index : first_query_index;
        if (query_index >= query_count) {
            continue;
        }
        const float inverse_sum = is_second ? second_inv : first_inv;
        const uint column_offset =
            (upper_half ? 128u : 0u) + uint(pair >> 1) * 16u + uint(fragment_column);
        const size_t output_offset =
            ((size_t)query_head * (size_t)query_count + (size_t)query_index) * (size_t)D
            + (size_t)column_offset;
        *(device vec<T, 4>*)(attention_output + output_offset) = vec<T, 4>(
            T(output[4 * pair] * inverse_sum),
            T(output[4 * pair + 1] * inverse_sum),
            T(output[4 * pair + 2] * inverse_sum),
            T(output[4 * pair + 3] * inverse_sum));
    }
