// Paged block-indexed sparse GQA SDPA (Launch 1: split-K partials) over
// packed quantized `astro_decoder_state_cache` pool slabs
// (`[POOL_SLOTS, KV_HEADS, COMPRESS, PACKED_BYTES]`) and quantized tail slabs
// (`INT8`, `K8V5`, `KV4`, issue #3176).
//
// Width-invariant across `Q = 1..16` (each query's tail count is clamped to
// `0 <= tail_counts[q] <= COMPRESS`) and feeds
// `astro_family_qwen_model_core_quantized_kv_attention_merge`.
//
// @header astro_primitive_quantized_kv_codec.h
// @input queries T
// @input key_pool uint8_t
// @input value_pool uint8_t
// @input tail_key_slab uint8_t
// @input tail_value_slab uint8_t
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
// @template KV_FORMAT int
// @template SPLIT_K int
// @compile-with T=bfloat16_t GQA_RATIO=8 D=256 COMPRESS=4 KV_FORMAT=1 SPLIT_K=32
// @compile-with T=bfloat16_t GQA_RATIO=8 D=256 COMPRESS=4 KV_FORMAT=2 SPLIT_K=32
// @compile-with T=bfloat16_t GQA_RATIO=8 D=256 COMPRESS=4 KV_FORMAT=3 SPLIT_K=32
// @compile-with T=bfloat16_t GQA_RATIO=2 D=64 COMPRESS=4 KV_FORMAT=2 SPLIT_K=4
// @contract qwen4_exp::sparse_attention_quantized_kernels_tests
// @probe quantized_kv_attention

    constexpr uint ELEMS = uint(D) / 32u;
    constexpr uint KEY_BYTES = astro_kv_packed_key_bytes<KV_FORMAT, D>();
    constexpr uint VAL_BYTES = astro_kv_packed_value_bytes<KV_FORMAT, D>();
    constexpr uint KEY_WORDS = KEY_BYTES / 4u;
    constexpr uint VAL_WORDS = VAL_BYTES / 4u;
    constexpr uint TILE_K_WORDS = uint(COMPRESS) * KEY_WORDS;
    constexpr uint TILE_V_WORDS = uint(COMPRESS) * VAL_WORDS;
    constexpr uint TG_THREADS = uint(GQA_RATIO) * 32u;
    constexpr uint SKIP_PHYSICAL_SLOT = 0xFFFFFFFFu;
    constexpr float LOG2E = 1.4426950408889634f;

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
    const uint elem_base = lane * ELEMS;
    const float scale_log2e = attention_scale * LOG2E;

    float q_reg[ELEMS];
    float acc[ELEMS];
    const size_t q_base = ((size_t)q_head * query_count + query_index) * uint(D) + elem_base;
#pragma clang loop unroll(full)
    for (uint e = 0u; e < ELEMS; ++e) {
        q_reg[e] = float(queries[q_base + e]) * scale_log2e;
        acc[e] = 0.0f;
    }
    float m_val = -INFINITY;
    float l_val = 0.0f;

    const device uint* key_pool_words = reinterpret_cast<const device uint*>(key_pool);
    const device uint* val_pool_words = reinterpret_cast<const device uint*>(value_pool);
    const device uint* tail_key_words =
        reinterpret_cast<const device uint*>(tail_key_slab) + (size_t)kv_head * tail_capacity * KEY_WORDS;
    const device uint* tail_val_words =
        reinterpret_cast<const device uint*>(tail_value_slab) + (size_t)kv_head * tail_capacity * VAL_WORDS;
    threadgroup uint k_tile[TILE_K_WORDS];
    threadgroup uint v_tile[TILE_V_WORDS];

    const uint blocks_per_split = (kept_block_count + uint(SPLIT_K) - 1u) / uint(SPLIT_K);
    const uint block_start = metal::min(split_index * blocks_per_split, kept_block_count);
    const uint block_end = metal::min(block_start + blocks_per_split, kept_block_count);
    const uint owned_blocks = block_end - block_start;
    const uint kept_row_base = query_index * kept_block_count;

    const int tail_count = (split_index == uint(SPLIT_K - 1))
        ? metal::min(COMPRESS, metal::max(0, tail_counts[query_index]))
        : 0;
    const uint total_steps = owned_blocks + ((tail_count > 0) ? 1u : 0u);

    for (uint step = 0u; step < total_steps; ++step) {
        const bool is_tail_step = (step == owned_blocks);
        uint step_tokens = uint(COMPRESS);
        if (is_tail_step) {
            step_tokens = uint(tail_count);
            const size_t tail_start = size_t(metal::max(0, tail_offsets[query_index]));
            const uint step_k_words = step_tokens * KEY_WORDS;
            const uint step_v_words = step_tokens * VAL_WORDS;
            for (uint w = thread_linear; w < step_k_words; w += TG_THREADS) {
                k_tile[w] = tail_key_words[tail_start * KEY_WORDS + w];
            }
            for (uint w = thread_linear; w < step_v_words; w += TG_THREADS) {
                v_tile[w] = tail_val_words[tail_start * VAL_WORDS + w];
            }
        } else {
            const uint physical_slot = kept_physical_slots[kept_row_base + block_start + step];
            if (physical_slot == SKIP_PHYSICAL_SLOT) {
                continue;
            }
            const size_t slot_head = (size_t)physical_slot * kv_heads + kv_head;
            for (uint w = thread_linear; w < TILE_K_WORDS; w += TG_THREADS) {
                k_tile[w] = key_pool_words[slot_head * TILE_K_WORDS + w];
            }
            for (uint w = thread_linear; w < TILE_V_WORDS; w += TG_THREADS) {
                v_tile[w] = val_pool_words[slot_head * TILE_V_WORDS + w];
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (uint t = 0u; t < step_tokens; ++t) {
            astro_kv_accumulate_token_tg<KV_FORMAT, D, int(ELEMS)>(
                k_tile + t * KEY_WORDS, v_tile + t * VAL_WORDS, lane, q_reg, acc, m_val, l_val);
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    const size_t partial_index = ((size_t)query_index * query_heads + q_head) * uint(SPLIT_K) + split_index;
    if (lane == 0u) {
        partial_m[partial_index] = m_val;
        partial_l[partial_index] = l_val;
    }
    const size_t out_base = partial_index * uint(D) + elem_base;
#pragma clang loop unroll(full)
    for (uint e = 0u; e < ELEMS; ++e) {
        partial_out[out_base + e] = acc[e];
    }
