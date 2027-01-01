// Single-launch, zero-SRAM in-place block-indexed sparse GQA SDPA for Qwen 4
// and Flash-Next prefill (`Q > 16`).
//
// Reads `key_slab` and `value_slab` directly via `kept_blocks` without
// constructing a `[1, 1, Q, K]` boolean mask or scanning keys outside each
// query's sparse budget. Each simdgroup serves `HEADS_PER_SIMD` query heads
// sharing the same KV head, reusing every coalesced `vec<T, VEC_W>` K/V load
// across those query heads directly in registers with zero threadgroup SRAM
// and zero threadgroup barriers.
//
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
// @template HEADS_PER_SIMD int
// @compile-with T=bfloat16_t GQA_RATIO=8 D=256 COMPRESS=4 HEADS_PER_SIMD=1
// @compile-with T=bfloat16_t GQA_RATIO=8 D=256 COMPRESS=4 HEADS_PER_SIMD=2
// @compile-with T=bfloat16_t GQA_RATIO=8 D=256 COMPRESS=4 HEADS_PER_SIMD=4
// @compile-with T=bfloat16_t GQA_RATIO=2 D=64 COMPRESS=4 HEADS_PER_SIMD=1
// @compile-with T=bfloat16_t GQA_RATIO=2 D=64 COMPRESS=4 HEADS_PER_SIMD=2
// @compile-with T=bfloat16_t GQA_RATIO=2 D=64 COMPRESS=1 HEADS_PER_SIMD=1
// @contract qwen4_exp::sparse_attention_prefill_kernels::sparse_attention_prefill_kernels_tests
// @probe none, the model compares it with the composed steps when it loads (proven_sparse_attention_kernels)

    constexpr uint ELEMS = uint(D) / 32u;
    constexpr uint VEC_W = ((ELEMS % 4u) == 0u) ? 4u : ((ELEMS % 2u) == 0u ? 2u : 1u);
    constexpr uint CHUNKS = ELEMS / VEC_W;
    constexpr uint STRIDE_ELEMS = 32u * VEC_W;
    constexpr uint D_VECS = uint(D) / VEC_W;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint lane = thread_position_in_threadgroup.x;
    const uint simd_group = thread_position_in_threadgroup.y;
    const uint kv_head = threadgroup_position_in_grid.y;
    const uint query_index = threadgroup_position_in_grid.z;

    const uint query_count = uint(queries_shape[2]);
    const uint capacity = uint(key_slab_shape[2]);
    const uint kept_block_count = uint(kept_blocks_shape[2]);
    const uint q_head_base = kv_head * uint(GQA_RATIO) + simd_group * uint(HEADS_PER_SIMD);

    const float scale_log2e = attention_scale * LOG2E;
    float q_reg[HEADS_PER_SIMD][ELEMS];
    float acc[HEADS_PER_SIMD][ELEMS];
    float m_val[HEADS_PER_SIMD];
    float l_val[HEADS_PER_SIMD];

    #pragma unroll
    for (uint h = 0u; h < uint(HEADS_PER_SIMD); ++h) {
        const uint q_row_base = ((q_head_base + h) * query_count + query_index) * uint(D);
        #pragma unroll
        for (uint c = 0u; c < CHUNKS; ++c) {
            const uint col_base = c * STRIDE_ELEMS + lane * VEC_W;
            #pragma unroll
            for (uint w = 0u; w < VEC_W; ++w) {
                q_reg[h][c * VEC_W + w] = float(queries[q_row_base + col_base + w]) * scale_log2e;
                acc[h][c * VEC_W + w] = 0.0f;
            }
        }
        m_val[h] = -INFINITY;
        l_val[h] = 0.0f;
    }

    const int complete_count = complete_counts[query_index];
    const uint kv_head_vecs = kv_head * capacity * D_VECS;
    const uint kept_row_base = query_index * kept_block_count;
    const int tail_start = complete_count * COMPRESS;
    const int tail_count =
        metal::min(COMPRESS, metal::max(0, query_ends[query_index] - tail_start));

    const device vec<T, VEC_W>* key_vec =
        reinterpret_cast<const device vec<T, VEC_W>*>(key_slab);
    const device vec<T, VEC_W>* val_vec =
        reinterpret_cast<const device vec<T, VEC_W>*>(value_slab);

    const uint total_steps = kept_block_count + ((tail_count > 0) ? 1u : 0u);
    for (uint step = 0u; step < total_steps; ++step) {
        uint block_vec_base = 0u;
        uint sub_count = uint(COMPRESS);
        if (step == kept_block_count) {
            block_vec_base = kv_head_vecs + uint(tail_start) * D_VECS;
            sub_count = uint(tail_count);
        } else {
            const uint block_id = kept_blocks[kept_row_base + step];
            if (int(block_id) >= complete_count) {
                continue;
            }
            block_vec_base = kv_head_vecs + block_id * uint(COMPRESS) * D_VECS;
        }

        float scores[HEADS_PER_SIMD][COMPRESS];
        float block_m[HEADS_PER_SIMD];
        #pragma unroll
        for (uint h = 0u; h < uint(HEADS_PER_SIMD); ++h) {
            block_m[h] = -INFINITY;
        }

        for (uint sub = 0u; sub < sub_count; ++sub) {
            const uint row_vec_base = block_vec_base + sub * D_VECS;
            float dots[HEADS_PER_SIMD];
            #pragma unroll
            for (uint h = 0u; h < uint(HEADS_PER_SIMD); ++h) {
                dots[h] = 0.0f;
            }
            #pragma unroll
            for (uint c = 0u; c < CHUNKS; ++c) {
                const vec<T, VEC_W> kv = key_vec[row_vec_base + c * 32u + lane];
                #pragma unroll
                for (uint w = 0u; w < VEC_W; ++w) {
                    const float kf = float(kv[w]);
                    #pragma unroll
                    for (uint h = 0u; h < uint(HEADS_PER_SIMD); ++h) {
                        dots[h] = metal::fma(q_reg[h][c * VEC_W + w], kf, dots[h]);
                    }
                }
            }
            #pragma unroll
            for (uint h = 0u; h < uint(HEADS_PER_SIMD); ++h) {
                const float s = metal::simd_sum(dots[h]);
                scores[h][sub] = s;
                block_m[h] = metal::max(block_m[h], s);
            }
        }

        #pragma unroll
        for (uint h = 0u; h < uint(HEADS_PER_SIMD); ++h) {
            const float new_m = metal::max(m_val[h], block_m[h]);
            const float rescale =
                (m_val[h] == -INFINITY) ? 0.0f : metal::fast::exp2(m_val[h] - new_m);
            l_val[h] *= rescale;
            #pragma unroll
            for (uint e = 0u; e < ELEMS; ++e) {
                acc[h][e] *= rescale;
            }
            m_val[h] = new_m;
        }

        for (uint sub = 0u; sub < sub_count; ++sub) {
            float weights[HEADS_PER_SIMD];
            #pragma unroll
            for (uint h = 0u; h < uint(HEADS_PER_SIMD); ++h) {
                const float w_h = metal::fast::exp2(scores[h][sub] - m_val[h]);
                weights[h] = w_h;
                l_val[h] += w_h;
            }
            const uint row_vec_base = block_vec_base + sub * D_VECS;
            #pragma unroll
            for (uint c = 0u; c < CHUNKS; ++c) {
                const vec<T, VEC_W> vv = val_vec[row_vec_base + c * 32u + lane];
                #pragma unroll
                for (uint w = 0u; w < VEC_W; ++w) {
                    const float vf = float(vv[w]);
                    #pragma unroll
                    for (uint h = 0u; h < uint(HEADS_PER_SIMD); ++h) {
                        acc[h][c * VEC_W + w] =
                            metal::fma(weights[h], vf, acc[h][c * VEC_W + w]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (uint h = 0u; h < uint(HEADS_PER_SIMD); ++h) {
        const float inv_l = (l_val[h] > 0.0f) ? (1.0f / l_val[h]) : 0.0f;
        const uint dst_row_base = ((q_head_base + h) * query_count + query_index) * uint(D);
        #pragma unroll
        for (uint c = 0u; c < CHUNKS; ++c) {
            const uint col_base = c * STRIDE_ELEMS + lane * VEC_W;
            #pragma unroll
            for (uint w = 0u; w < VEC_W; ++w) {
                attention_output[dst_row_base + col_base + w] = T(acc[h][c * VEC_W + w] * inv_l);
            }
        }
    }
