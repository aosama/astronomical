// Paged block-indexed sparse GQA SDPA (Launch 1: split-K partials) for
// Qwen 4 / Flash-Next with a global cross-layer exact-LRU sparse KV pool
// (`Design 2`, issue #3076).
//
// Reads completed blocks directly from `[POOL_SLOTS, KV_HEADS, COMPRESS, D]`
// physical pool slabs via `kept_physical_slots` (using `0xFFFFFFFF` as an
// inactive-entry sentinel) and reads each query's unfinished tail block from
// `tail_key_slab` / `tail_value_slab` at `(tail_offsets[q], tail_counts[q])`.
// Shares the exact online-softmax inner loop with
// `astro_family_qwen35_sparse_block_sdpa` for `0.00e0` parity and feeds the
// same Launch 2 reduction (`astro_family_qwen35_sparse_block_sdpa_reduce`).
//
// @header astro_family_qwen35_sparse_block_sdpa.h
// @input queries T
// @input key_pool T
// @input value_pool T
// @input tail_key_slab T
// @input tail_value_slab T
// @input kept_physical_slots uint32_t
// @input tail_counts int32_t may-be-small
// @input tail_offsets int32_t may-be-small
// @input attention_scale float scalar
// @output partial_out float
// @output partial_m float
// @output partial_l float
// @template T typename
// @template GQA_RATIO int
// @template D int
// @template COMPRESS int
// @template SPLIT_K int
// @compile-with T=bfloat16_t GQA_RATIO=8 D=256 COMPRESS=4 SPLIT_K=16
// @compile-with T=bfloat16_t GQA_RATIO=2 D=64 COMPRESS=4 SPLIT_K=4
// @compile-with T=bfloat16_t GQA_RATIO=2 D=64 COMPRESS=1 SPLIT_K=4
// @contract qwen4_exp::sparse_attention_kernels::sparse_attention_kernels_tests
// @probe none, the model compares it with the composed steps when it loads (proven_sparse_attention_kernels)

    constexpr uint ELEMS = uint(D) / 32u;
    constexpr uint TG_THREADS = uint(GQA_RATIO) * 32u;
    constexpr uint SKIP_PHYSICAL_SLOT = 0xFFFFFFFFu;
    const uint lane = thread_position_in_threadgroup.x;
    const uint gqa_index = thread_position_in_threadgroup.y;
    const uint thread_linear = gqa_index * 32u + lane;
    const uint split_index = threadgroup_position_in_grid.x;
    const uint kv_head = threadgroup_position_in_grid.y;
    const uint query_index = threadgroup_position_in_grid.z;

    const uint query_heads = uint(queries_shape[1]);
    const uint query_count = uint(queries_shape[2]);
    const uint kv_heads = uint(key_pool_shape[1]);
    const uint tail_capacity = uint(tail_key_slab_shape[2]);
    const uint kept_block_count = uint(kept_physical_slots_shape[2]);
    const uint q_head = kv_head * uint(GQA_RATIO) + gqa_index;

    float q_reg[ELEMS];
    float acc[ELEMS];
    const uint q_base = ((q_head * query_count + query_index) * uint(D)) + lane * ELEMS;
    #pragma unroll
    for (uint e = 0; e < ELEMS; ++e) {
        q_reg[e] = float(queries[q_base + e]) * attention_scale;
        acc[e] = 0.0f;
    }
    float m_val = -INFINITY;
    float l_val = 0.0f;

    threadgroup T k_tile[COMPRESS * D];
    threadgroup T v_tile[COMPRESS * D];

    const uint blocks_per_split = (kept_block_count + uint(SPLIT_K) - 1u) / uint(SPLIT_K);
    const uint block_start = metal::min(split_index * blocks_per_split, kept_block_count);
    const uint block_end = metal::min(block_start + blocks_per_split, kept_block_count);
    const uint owned_blocks = block_end - block_start;
    const uint kept_row_base = query_index * kept_block_count;
    const uint tile_elements = uint(COMPRESS * D);
    const uint tail_kv_head_offset = kv_head * tail_capacity * uint(D);

    const int raw_tail_count = tail_counts[query_index];
    const int tail_count = (split_index == uint(SPLIT_K - 1))
        ? metal::min(COMPRESS, metal::max(0, raw_tail_count))
        : 0;
    const uint total_steps = owned_blocks + ((tail_count > 0) ? 1u : 0u);

    for (uint step = 0u; step < total_steps; ++step) {
        const bool is_tail_step = (step == owned_blocks);
        int step_tokens = COMPRESS;
        if (is_tail_step) {
            step_tokens = tail_count;
            const uint tail_start = uint(metal::max(0, tail_offsets[query_index]));
            const uint tail_base = tail_kv_head_offset + tail_start * uint(D);
            const uint step_elements = uint(step_tokens) * uint(D);
            for (uint idx = thread_linear; idx < step_elements; idx += TG_THREADS) {
                k_tile[idx] = tail_key_slab[tail_base + idx];
                v_tile[idx] = tail_value_slab[tail_base + idx];
            }
        } else {
            const uint physical_slot = kept_physical_slots[kept_row_base + block_start + step];
            if (physical_slot == SKIP_PHYSICAL_SLOT) {
                continue;
            }
            const uint pool_base = (physical_slot * kv_heads + kv_head) * tile_elements;
            for (uint idx = thread_linear; idx < tile_elements; idx += TG_THREADS) {
                k_tile[idx] = key_pool[pool_base + idx];
                v_tile[idx] = value_pool[pool_base + idx];
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        astro_qwen35_sparse_sdpa_accumulate_tile<T, D, ELEMS>(
            step_tokens,
            lane,
            q_reg,
            k_tile,
            v_tile,
            acc,
            m_val,
            l_val
        );
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    const uint partial_index = (query_index * query_heads + q_head) * uint(SPLIT_K) + split_index;
    if (lane == 0u) {
        partial_m[partial_index] = m_val;
        partial_l[partial_index] = l_val;
    }
    const uint out_base = partial_index * uint(D) + lane * ELEMS;
    #pragma unroll
    for (uint e = 0; e < ELEMS; ++e) {
        partial_out[out_base + e] = acc[e];
    }
