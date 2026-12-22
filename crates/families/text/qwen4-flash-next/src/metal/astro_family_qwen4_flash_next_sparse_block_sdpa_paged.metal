// Paged block-indexed sparse GQA SDPA (Launch 1: split-K partials) for
// Qwen 4 / Flash-Next with a global cross-layer exact-LRU sparse KV pool
// (`Design 2`, issues #3076, #3101).
//
// Reads completed blocks directly from `[POOL_SLOTS, KV_HEADS, COMPRESS, D]`
// physical pool slabs via `kept_physical_slots` (using `0xFFFFFFFF` as an
// inactive-entry sentinel) and reads each query's unfinished tail block from
// `tail_key_slab` / `tail_value_slab` at `(tail_offsets[q], tail_counts[q])`.
// Shares the vectorized tile layout (`4 KB` at `D=256, COMPRESS=4, bf16`) and
// per-block `fast::exp2` online-softmax helper with
// `astro_family_qwen4_flash_next_sparse_block_sdpa` for `0.00e0` parity and feeds the
// same Launch 2 reduction.
//
// @header astro_family_qwen4_flash_next_sparse_block_sdpa.h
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
// @compile-with T=bfloat16_t GQA_RATIO=8 D=256 COMPRESS=4 SPLIT_K=32
// @compile-with T=bfloat16_t GQA_RATIO=8 D=256 COMPRESS=4 SPLIT_K=16
// @compile-with T=bfloat16_t GQA_RATIO=2 D=64 COMPRESS=4 SPLIT_K=4
// @compile-with T=bfloat16_t GQA_RATIO=2 D=64 COMPRESS=1 SPLIT_K=4
// @contract qwen4_exp::sparse_attention_kernels::sparse_attention_kernels_tests
// @probe none, the model compares it with the composed steps when it loads (proven_sparse_attention_kernels)

    constexpr uint ELEMS = uint(D) / 32u;
    constexpr uint VEC_W = ((ELEMS % 4u) == 0u) ? 4u : ((ELEMS % 2u) == 0u ? 2u : 1u);
    constexpr uint CHUNKS = ELEMS / VEC_W;
    constexpr uint D_VECS = uint(D) / VEC_W;
    constexpr uint TILE_VECS = uint(COMPRESS) * D_VECS;
    constexpr uint TG_THREADS = uint(GQA_RATIO) * 32u;
    constexpr uint SKIP_PHYSICAL_SLOT = 0xFFFFFFFFu;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint lane = thread_position_in_threadgroup.x;
    const uint gqa_index = thread_position_in_threadgroup.y;
    const uint thread_linear = gqa_index * 32u + lane;
    // Grid axes `(query_index, kv_head, split_index)` match `split_k_grid` so
    // multi-row verify queries share L2/SLC on overlapping kept blocks.
    const uint query_index = threadgroup_position_in_grid.x;
    const uint kv_head = threadgroup_position_in_grid.y;
    const uint split_index = threadgroup_position_in_grid.z;

    const uint query_heads = uint(queries_shape[1]);
    const uint query_count = uint(queries_shape[2]);
    const uint kv_heads = uint(key_pool_shape[1]);
    const uint tail_capacity = uint(tail_key_slab_shape[2]);
    const uint kept_block_count = uint(kept_physical_slots_shape[2]);
    const uint q_head = kv_head * uint(GQA_RATIO) + gqa_index;

    const float scale_log2e = attention_scale * LOG2E;
    const device vec<T, VEC_W>* queries_vec =
        reinterpret_cast<const device vec<T, VEC_W>*>(queries);
    const device vec<T, VEC_W>* key_pool_vec =
        reinterpret_cast<const device vec<T, VEC_W>*>(key_pool);
    const device vec<T, VEC_W>* val_pool_vec =
        reinterpret_cast<const device vec<T, VEC_W>*>(value_pool);
    const device vec<T, VEC_W>* tail_key_vec =
        reinterpret_cast<const device vec<T, VEC_W>*>(tail_key_slab);
    const device vec<T, VEC_W>* tail_val_vec =
        reinterpret_cast<const device vec<T, VEC_W>*>(tail_value_slab);

    float q_reg[ELEMS];
    float acc[ELEMS];
    const uint q_vec_base = (q_head * query_count + query_index) * D_VECS;
    #pragma unroll
    for (uint c = 0u; c < CHUNKS; ++c) {
        const vec<T, VEC_W> qv = queries_vec[q_vec_base + c * 32u + lane];
        #pragma unroll
        for (uint w = 0u; w < VEC_W; ++w) {
            q_reg[c * VEC_W + w] = float(qv[w]) * scale_log2e;
            acc[c * VEC_W + w] = 0.0f;
        }
    }
    float m_val = -INFINITY;
    float l_val = 0.0f;

    threadgroup vec<T, VEC_W> k_tile[TILE_VECS];
    threadgroup vec<T, VEC_W> v_tile[TILE_VECS];

    const uint blocks_per_split = (kept_block_count + uint(SPLIT_K) - 1u) / uint(SPLIT_K);
    const uint block_start = metal::min(split_index * blocks_per_split, kept_block_count);
    const uint block_end = metal::min(block_start + blocks_per_split, kept_block_count);
    const uint owned_blocks = block_end - block_start;
    const size_t kept_row_base = size_t(query_index) * size_t(kept_block_count);
    const size_t tail_kv_head_vecs = size_t(kv_head) * size_t(tail_capacity) * size_t(D_VECS);

    const int raw_tail_count = tail_counts[query_index];
    const int tail_count = (split_index == uint(SPLIT_K - 1))
        ? metal::min(COMPRESS, metal::max(0, raw_tail_count))
        : 0;
    const uint total_steps = owned_blocks + ((tail_count > 0) ? 1u : 0u);

    for (uint step = 0u; step < total_steps; ++step) {
        const bool is_tail_step = (step == owned_blocks);
        uint step_tokens = uint(COMPRESS);
        if (is_tail_step) {
            step_tokens = uint(tail_count);
            const uint tail_start = uint(metal::max(0, tail_offsets[query_index]));
            const size_t tail_vec_base = tail_kv_head_vecs + size_t(tail_start) * size_t(D_VECS);
            const uint step_vecs = step_tokens * D_VECS;
            for (uint vec_idx = thread_linear; vec_idx < step_vecs; vec_idx += TG_THREADS) {
                k_tile[vec_idx] = tail_key_vec[tail_vec_base + size_t(vec_idx)];
                v_tile[vec_idx] = tail_val_vec[tail_vec_base + size_t(vec_idx)];
            }
        } else {
            const uint physical_slot =
                kept_physical_slots[kept_row_base + size_t(block_start + step)];
            if (physical_slot == SKIP_PHYSICAL_SLOT) {
                continue;
            }
            const size_t pool_vec_base =
                (size_t(physical_slot) * size_t(kv_heads) + size_t(kv_head)) * size_t(TILE_VECS);
            if (TILE_VECS == TG_THREADS) {
                k_tile[thread_linear] = key_pool_vec[pool_vec_base + size_t(thread_linear)];
                v_tile[thread_linear] = val_pool_vec[pool_vec_base + size_t(thread_linear)];
            } else {
                for (uint vec_idx = thread_linear; vec_idx < TILE_VECS; vec_idx += TG_THREADS) {
                    k_tile[vec_idx] = key_pool_vec[pool_vec_base + size_t(vec_idx)];
                    v_tile[vec_idx] = val_pool_vec[pool_vec_base + size_t(vec_idx)];
                }
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        astro_qwen35_sparse_sdpa_accumulate_tile<T, D, COMPRESS, ELEMS, VEC_W>(
            step_tokens,
            lane,
            q_reg,
            k_tile,
            v_tile,
            acc,
            m_val,
            l_val
        );
        if (step + 1u < total_steps) {
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }

    const uint partial_index = (query_index * query_heads + q_head) * uint(SPLIT_K) + split_index;
    if (lane == 0u) {
        partial_m[partial_index] = m_val;
        partial_l[partial_index] = l_val;
    }
    device vec<float, VEC_W>* out_vec =
        reinterpret_cast<device vec<float, VEC_W>*>(partial_out);
    const size_t out_vec_base = size_t(partial_index) * size_t(D_VECS);
    #pragma unroll
    for (uint c = 0u; c < CHUNKS; ++c) {
        vec<float, VEC_W> packed;
        #pragma unroll
        for (uint w = 0u; w < VEC_W; ++w) {
            packed[w] = acc[c * VEC_W + w];
        }
        out_vec[out_vec_base + size_t(c * 32u + lane)] = packed;
    }
