// In-place block-indexed sparse GQA SDPA (Launch 1: split-K partials) for
// Qwen 4 and Flash-Next decode and multi-row speculative verification (`Q <= 16`).
//
// Reads `key_slab` and `value_slab` directly via `kept_blocks` without sorting
// block indices or gathering per-query K/V copies to DRAM. All `GQA_RATIO`
// query heads sharing a KV head execute in one threadgroup and cooperatively
// load each `COMPRESS`-token block into double-buffered threadgroup memory
// (`8 KB` at `D=256, COMPRESS=4, bf16`) via coalesced `vec<T, VEC_W>` loads
// per-block `fast::exp2` online softmax (issue #3101).
//
// @header astro_family_qwen4_flash_next_sparse_block_sdpa.h
// @input queries T
// @input key_slab T
// @input value_slab T
// @input kept_blocks uint32_t may-be-small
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
// @compile-with T=bfloat16_t GQA_RATIO=8 D=256 COMPRESS=4 SPLIT_K=32
// @compile-with T=bfloat16_t GQA_RATIO=8 D=256 COMPRESS=4 SPLIT_K=16
// @compile-with T=bfloat16_t GQA_RATIO=2 D=64 COMPRESS=4 SPLIT_K=16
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
    constexpr float LOG2E = 1.4426950408889634f;

    const uint lane = thread_position_in_threadgroup.x;
    const uint gqa_index = thread_position_in_threadgroup.y;
    const uint thread_linear = gqa_index * 32u + lane;
    // Dispatch `query_index` along the fastest-varying grid.x axis so multi-row
    // verify queries (Q = 2..16) sharing ~90% of `kept_blocks` execute together
    // on neighboring cores for the same `(kv_head, split_index)` and reuse L2/SLC.
    const uint query_index = threadgroup_position_in_grid.x;
    const uint kv_head = threadgroup_position_in_grid.y;
    const uint split_index = threadgroup_position_in_grid.z;

    const uint query_heads = uint(queries_shape[1]);
    const uint query_count = uint(queries_shape[2]);
    const uint capacity = uint(key_slab_shape[2]);
    const uint kept_block_count = uint(kept_blocks_shape[2]);
    const uint q_head = kv_head * uint(GQA_RATIO) + gqa_index;

    const float scale_log2e = attention_scale * LOG2E;
    const device vec<T, VEC_W>* queries_vec =
        reinterpret_cast<const device vec<T, VEC_W>*>(queries);
    const device vec<T, VEC_W>* key_vec =
        reinterpret_cast<const device vec<T, VEC_W>*>(key_slab);
    const device vec<T, VEC_W>* val_vec =
        reinterpret_cast<const device vec<T, VEC_W>*>(value_slab);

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

    // Double-buffered K/V tiles (`8 KB` total at D=256, COMPRESS=4, bf16 —
    // still well under the 16 KB occupancy cliff) cut threadgroup barriers from
    // 2 to 1 per block and overlap the next block's DRAM prefetch with Q*K + P*V.
    threadgroup vec<T, VEC_W> k_tile[2][TILE_VECS];
    threadgroup vec<T, VEC_W> v_tile[2][TILE_VECS];

    const uint blocks_per_split = (kept_block_count + uint(SPLIT_K) - 1u) / uint(SPLIT_K);
    const uint block_start = metal::min(split_index * blocks_per_split, kept_block_count);
    const uint block_end = metal::min(block_start + blocks_per_split, kept_block_count);
    const uint owned_blocks = block_end - block_start;
    const int complete_count = metal::max(0, complete_counts[query_index]);
    const size_t kv_head_vecs = size_t(kv_head) * size_t(capacity) * size_t(D_VECS);
    const size_t kept_row_base = size_t(query_index) * size_t(kept_block_count);

    const int tail_start = complete_count * COMPRESS;
    const int tail_count = (split_index == uint(SPLIT_K - 1))
        ? metal::min(COMPRESS, metal::max(0, query_ends[query_index] - tail_start))
        : 0;
    const uint total_steps = owned_blocks + ((tail_count > 0) ? 1u : 0u);

    uint cur_tokens = 0u;
    size_t cur_base = 0u;
    bool cur_is_tail = false;
    uint cur_step = astro_qwen35_sparse_sdpa_next_step(
        0u, owned_blocks, total_steps, block_start, kept_row_base, kv_head_vecs,
        complete_count, tail_start, tail_count, uint(COMPRESS), D_VECS, TILE_VECS,
        kept_blocks, cur_tokens, cur_base, cur_is_tail
    );
    uint buf = 0u;
    if (cur_step < total_steps) {
        if (!cur_is_tail && TILE_VECS == TG_THREADS) {
            k_tile[0][thread_linear] = key_vec[cur_base + size_t(thread_linear)];
            v_tile[0][thread_linear] = val_vec[cur_base + size_t(thread_linear)];
        } else {
            const uint step_vecs = cur_tokens * D_VECS;
            for (uint vec_idx = thread_linear; vec_idx < step_vecs; vec_idx += TG_THREADS) {
                k_tile[0][vec_idx] = key_vec[cur_base + size_t(vec_idx)];
                v_tile[0][vec_idx] = val_vec[cur_base + size_t(vec_idx)];
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    while (cur_step < total_steps) {
        uint next_tokens = 0u;
        size_t next_base = 0u;
        bool next_is_tail = false;
        const uint next_step = astro_qwen35_sparse_sdpa_next_step(
            cur_step + 1u, owned_blocks, total_steps, block_start, kept_row_base, kv_head_vecs,
            complete_count, tail_start, tail_count, uint(COMPRESS), D_VECS, TILE_VECS,
            kept_blocks, next_tokens, next_base, next_is_tail
        );
        const bool has_next = (next_step < total_steps);
        const bool fast_prefetch = has_next && !next_is_tail && (TILE_VECS == TG_THREADS);
        vec<T, VEC_W> prefetched_k;
        vec<T, VEC_W> prefetched_v;
        if (fast_prefetch) {
            prefetched_k = key_vec[next_base + size_t(thread_linear)];
            prefetched_v = val_vec[next_base + size_t(thread_linear)];
        }

        astro_qwen35_sparse_sdpa_accumulate_tile<T, D, COMPRESS, ELEMS, VEC_W>(
            cur_tokens,
            lane,
            q_reg,
            k_tile[buf],
            v_tile[buf],
            acc,
            m_val,
            l_val
        );

        if (has_next) {
            const uint next_buf = buf ^ 1u;
            if (fast_prefetch) {
                k_tile[next_buf][thread_linear] = prefetched_k;
                v_tile[next_buf][thread_linear] = prefetched_v;
            } else {
                const uint step_vecs = next_tokens * D_VECS;
                for (uint vec_idx = thread_linear; vec_idx < step_vecs; vec_idx += TG_THREADS) {
                    k_tile[next_buf][vec_idx] = key_vec[next_base + size_t(vec_idx)];
                    v_tile[next_buf][vec_idx] = val_vec[next_base + size_t(vec_idx)];
                }
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            buf = next_buf;
        }
        cur_step = next_step;
        cur_tokens = next_tokens;
        cur_base = next_base;
        cur_is_tail = next_is_tail;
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
