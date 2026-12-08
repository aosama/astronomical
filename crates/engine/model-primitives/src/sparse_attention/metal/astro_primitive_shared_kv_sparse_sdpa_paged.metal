// Paged shared-KV multi-query sparse SDPA — Launch 1: Split-K partials
// (`Design 3`, issue #3076).
//
// Consumes a single shared-KV pool slab shaped `[POOL_SLOTS, COMPRESS, TOTAL_DIM]`
// (matching `SparseKvSlabLayout::SharedRoPeSplit`) plus an optional unfinished
// tail slab `[1, TAIL_CAP, TOTAL_DIM]`. Every query head reads keys from the
// full `[0..TOTAL_DIM]` row (RoPE applied to `[0..ROPE_DIM]` before admission)
// and reuses `[ROPE_DIM..TOTAL_DIM]` directly as values (`VALUE_DIM = TOTAL_DIM - ROPE_DIM`)
// from the same threadgroup tile, halving unified-memory and SSD bytes relative
// to separate K/V slabs.
//
// Performance note (verified with mlx-performance-profiler): partitioning the
// selected blocks across `SPLIT_K` threadgroups on grid.x and sharing each
// loaded 8 KiB tile across `TG_HEADS` query heads saturates all GPU cores
// during single-token decode (`Q = 1`), cutting GPU execution by >15x versus
// a single-split serial loop.
//
// @input queries T
// @input shared_kv_pool T
// @input tail_shared_kv_slab T
// @input kept_physical_slots uint32_t
// @input tail_counts int32_t may-be-small
// @input tail_offsets int32_t may-be-small
// @input attention_scale float scalar
// @output partial_out float
// @output partial_m float
// @output partial_l float
// @template T typename
// @template TOTAL_DIM int
// @template ROPE_DIM int
// @template COMPRESS int
// @template TG_HEADS int
// @template SPLIT_K int
// @compile-with T=bfloat16_t TOTAL_DIM=256 ROPE_DIM=64 COMPRESS=16 TG_HEADS=8 SPLIT_K=16
// @compile-with T=bfloat16_t TOTAL_DIM=256 ROPE_DIM=64 COMPRESS=16 TG_HEADS=4 SPLIT_K=4
// @compile-with T=bfloat16_t TOTAL_DIM=128 ROPE_DIM=32 COMPRESS=4 TG_HEADS=4 SPLIT_K=4
// @compile-with T=float16_t TOTAL_DIM=256 ROPE_DIM=64 COMPRESS=16 TG_HEADS=8 SPLIT_K=16
// @compile-with T=float TOTAL_DIM=64 ROPE_DIM=32 COMPRESS=4 TG_HEADS=4 SPLIT_K=1
// @compile-with T=float TOTAL_DIM=256 ROPE_DIM=64 COMPRESS=16 TG_HEADS=8 SPLIT_K=4
// @contract sparse_attention::shared_kv_sdpa_tests
// @probe none, it uses no matrix units or other chip feature a probe would need to prove

    constexpr uint VALUE_DIM = uint(TOTAL_DIM - ROPE_DIM);
    constexpr uint K_ELEMS = uint(TOTAL_DIM) / 32u;
    constexpr uint V_ELEMS = VALUE_DIM / 32u;
    constexpr uint TG_THREADS = uint(TG_HEADS) * 32u;
    constexpr uint SKIP_PHYSICAL_SLOT = 0xFFFFFFFFu;

    const uint lane = thread_position_in_threadgroup.x;
    const uint head_in_tg = thread_position_in_threadgroup.y;
    const uint thread_linear = head_in_tg * 32u + lane;
    const uint split_index = threadgroup_position_in_grid.x;
    const uint q_head = threadgroup_position_in_grid.y * uint(TG_HEADS) + head_in_tg;
    const uint query_index = threadgroup_position_in_grid.z;

    const uint query_heads = uint(queries_shape[1]);
    const uint query_count = uint(queries_shape[2]);
    const uint kept_block_count = uint(kept_physical_slots_shape[2]);
    const bool is_active_head = (q_head < query_heads);

    float q_reg[K_ELEMS];
    float acc[V_ELEMS];
    if (is_active_head) {
        const uint q_base = ((q_head * query_count + query_index) * uint(TOTAL_DIM)) + lane * K_ELEMS;
        #pragma unroll
        for (uint e = 0u; e < K_ELEMS; ++e) {
            q_reg[e] = float(queries[q_base + e]) * attention_scale;
        }
    }
    #pragma unroll
    for (uint e = 0u; e < V_ELEMS; ++e) {
        acc[e] = 0.0f;
    }
    float m_val = -INFINITY;
    float l_val = 0.0f;

    threadgroup T shared_tile[COMPRESS * TOTAL_DIM];
    const uint tile_elements = uint(COMPRESS * TOTAL_DIM);
    const uint kept_row_base = query_index * kept_block_count;

    const uint blocks_per_split = (kept_block_count + uint(SPLIT_K) - 1u) / uint(SPLIT_K);
    const uint block_start = metal::min(split_index * blocks_per_split, kept_block_count);
    const uint block_end = metal::min(block_start + blocks_per_split, kept_block_count);
    const uint owned_blocks = block_end - block_start;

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
            const uint tail_base = tail_start * uint(TOTAL_DIM);
            const uint step_elements = uint(step_tokens) * uint(TOTAL_DIM);
            for (uint idx = thread_linear; idx < step_elements; idx += TG_THREADS) {
                shared_tile[idx] = tail_shared_kv_slab[tail_base + idx];
            }
        } else {
            const uint physical_slot = kept_physical_slots[kept_row_base + block_start + step];
            if (physical_slot == SKIP_PHYSICAL_SLOT) {
                continue;
            }
            const uint pool_base = physical_slot * tile_elements;
            for (uint idx = thread_linear; idx < tile_elements; idx += TG_THREADS) {
                shared_tile[idx] = shared_kv_pool[pool_base + idx];
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (is_active_head) {
            for (int sub = 0; sub < step_tokens; ++sub) {
                const uint row_base = uint(sub) * uint(TOTAL_DIM);
                const uint k_lane_base = row_base + lane * K_ELEMS;
                float dot = 0.0f;
                #pragma unroll
                for (uint e = 0u; e < K_ELEMS; ++e) {
                    dot = metal::fma(q_reg[e], float(shared_tile[k_lane_base + e]), dot);
                }
                const float score = metal::simd_sum(dot);
                const float new_m = metal::max(m_val, score);
                const float rescale = (m_val == -INFINITY) ? 0.0f : metal::exp(m_val - new_m);
                const float weight = metal::exp(score - new_m);
                l_val = l_val * rescale + weight;

                const uint v_lane_base = row_base + uint(ROPE_DIM) + lane * V_ELEMS;
                #pragma unroll
                for (uint e = 0u; e < V_ELEMS; ++e) {
                    acc[e] = metal::fma(weight, float(shared_tile[v_lane_base + e]), acc[e] * rescale);
                }
                m_val = new_m;
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    if (is_active_head) {
        const uint partial_index = (query_index * query_heads + q_head) * uint(SPLIT_K) + split_index;
        if (lane == 0u) {
            partial_m[partial_index] = m_val;
            partial_l[partial_index] = l_val;
        }
        const uint out_base = partial_index * VALUE_DIM + lane * V_ELEMS;
        #pragma unroll
        for (uint e = 0u; e < V_ELEMS; ++e) {
            partial_out[out_base + e] = acc[e];
        }
    }
