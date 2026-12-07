// In-place block-indexed sparse GQA SDPA (Launch 1: split-K partials) for
// Qwen 4 and Flash-Next decode and multi-row speculative verification (`Q <= 16`).
//
// Reads `key_slab` and `value_slab` directly via `kept_blocks` without sorting
// block indices or gathering per-query K/V copies to DRAM. All `GQA_RATIO`
// query heads sharing a KV head execute in one threadgroup and cooperatively
// load each `COMPRESS`-token block once into threadgroup memory.
//
// @input queries T
// @input key_slab T
// @input value_slab T
// @input kept_blocks uint32_t
// @input query_ends int32_t may-be-small
// @input complete_counts int32_t may-be-small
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
    const uint lane = thread_position_in_threadgroup.x;
    const uint gqa_index = thread_position_in_threadgroup.y;
    const uint thread_linear = gqa_index * 32u + lane;
    const uint split_index = threadgroup_position_in_grid.x;
    const uint kv_head = threadgroup_position_in_grid.y;
    const uint query_index = threadgroup_position_in_grid.z;

    const uint query_heads = uint(queries_shape[1]);
    const uint query_count = uint(queries_shape[2]);
    const uint capacity = uint(key_slab_shape[2]);
    const uint kept_block_count = uint(kept_blocks_shape[2]);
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
    const int complete_count = complete_counts[query_index];
    const uint kv_head_offset = kv_head * capacity * uint(D);
    const uint kept_row_base = query_index * kept_block_count;
    const uint tile_elements = uint(COMPRESS * D);

    const int tail_start = complete_count * COMPRESS;
    const int tail_count = (split_index == uint(SPLIT_K - 1))
        ? metal::min(COMPRESS, metal::max(0, query_ends[query_index] - tail_start))
        : 0;
    const uint total_steps = owned_blocks + ((tail_count > 0) ? 1u : 0u);

    for (uint step = 0u; step < total_steps; ++step) {
        const bool is_tail_step = (step == owned_blocks);
        int step_tokens = COMPRESS;
        uint kv_base = 0u;
        if (is_tail_step) {
            step_tokens = tail_count;
            kv_base = kv_head_offset + uint(tail_start) * uint(D);
        } else {
            const uint block_id = kept_blocks[kept_row_base + block_start + step];
            if (int(block_id) >= complete_count) {
                continue;
            }
            kv_base = kv_head_offset + block_id * tile_elements;
        }
        const uint step_elements = uint(step_tokens) * uint(D);
        for (uint idx = thread_linear; idx < step_elements; idx += TG_THREADS) {
            k_tile[idx] = key_slab[kv_base + idx];
            v_tile[idx] = value_slab[kv_base + idx];
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (int sub = 0; sub < step_tokens; ++sub) {
            const uint tile_row = uint(sub) * uint(D) + lane * ELEMS;
            float dot = 0.0f;
            #pragma unroll
            for (uint e = 0; e < ELEMS; ++e) {
                dot = metal::fma(q_reg[e], float(k_tile[tile_row + e]), dot);
            }
            const float score = metal::simd_sum(dot);
            const float new_m = metal::max(m_val, score);
            const float rescale = (m_val == -INFINITY) ? 0.0f : metal::exp(m_val - new_m);
            const float weight = metal::exp(score - new_m);
            l_val = l_val * rescale + weight;
            #pragma unroll
            for (uint e = 0; e < ELEMS; ++e) {
                acc[e] = metal::fma(weight, float(v_tile[tile_row + e]), acc[e] * rescale);
            }
            m_val = new_m;
        }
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
