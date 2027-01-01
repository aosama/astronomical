// Register-resident multi-query bfloat16-to-float32 sparse-attention indexer
// block scoring for Qwen 4 and Flash-Next decode/verify windows (`Q = 1..=8`,
// issues #3092, #3175).
//
// Tiles queries in register-safe chunks of at most `Q_TILE = min(NQ, 4)` across
// `grid.z = ceil(NQ / 4)` within one Metal launch so `NQ = 5..=8` verify windows
// keep the same 64-float register footprint (`4 * 4 * 4`) as `NQ = 4` with zero
// stack spills while sharing L2/SLC `block_keys` reads across `grid.z` planes.
// When `H_IDX == 4`, replaces 4 separate `simd_sum` calls (20 warp shuffles)
// with a 6-shuffle 4-way butterfly reduce-scatter + 2-shuffle lane-0 sum.
//
// @input queries T
// @input block_keys T
// @input complete_counts int32_t may-be-small
// @input block_count_input int32_t always-small
// @input inv_sqrt_d float scalar
// @output block_scores float
// @template T typename
// @template H_IDX int
// @template D int
// @template NQ int
// @template BLOCKS_PER_SIMD int
// @compile-with T=bfloat16_t H_IDX=4 D=128 NQ=1 BLOCKS_PER_SIMD=16
// @compile-with T=bfloat16_t H_IDX=4 D=128 NQ=2 BLOCKS_PER_SIMD=16
// @compile-with T=bfloat16_t H_IDX=4 D=128 NQ=3 BLOCKS_PER_SIMD=16
// @compile-with T=bfloat16_t H_IDX=4 D=128 NQ=4 BLOCKS_PER_SIMD=16
// @compile-with T=bfloat16_t H_IDX=4 D=128 NQ=5 BLOCKS_PER_SIMD=16
// @compile-with T=bfloat16_t H_IDX=4 D=128 NQ=6 BLOCKS_PER_SIMD=16
// @compile-with T=bfloat16_t H_IDX=4 D=128 NQ=7 BLOCKS_PER_SIMD=16
// @compile-with T=bfloat16_t H_IDX=4 D=128 NQ=8 BLOCKS_PER_SIMD=16
// @compile-with T=bfloat16_t H_IDX=4 D=64 NQ=1 BLOCKS_PER_SIMD=16
// @compile-with T=bfloat16_t H_IDX=4 D=64 NQ=3 BLOCKS_PER_SIMD=16
// @compile-with T=bfloat16_t H_IDX=4 D=64 NQ=8 BLOCKS_PER_SIMD=16
// @compile-with T=bfloat16_t H_IDX=2 D=64 NQ=2 BLOCKS_PER_SIMD=16
// @contract qwen4_exp::sparse_attention_kernels::sparse_attention_kernels_tests
// @probe none, the model compares it with the composed steps when it loads (proven_sparse_attention_kernels)

    constexpr uint ELEMS = uint(D) / 32u;
    constexpr uint VEC_W = ((ELEMS % 4u) == 0u) ? 4u : ((ELEMS % 2u) == 0u ? 2u : 1u);
    constexpr uint CHUNKS = ELEMS / VEC_W;
    constexpr uint D_VECS = uint(D) / VEC_W;
    constexpr int Q_TILE = (NQ <= 4) ? NQ : 4;

    const uint lane = thread_position_in_threadgroup.x;
    const uint simd_block_group = thread_position_in_grid.y;
    const int query_base = int(thread_position_in_grid.z) * Q_TILE;
    const int block_count = block_count_input[0];
    const uint first_block = simd_block_group * uint(BLOCKS_PER_SIMD);
    if (block_count <= 0 || first_block >= uint(block_count) || query_base >= NQ) {
        return;
    }

    const device vec<T, VEC_W>* queries_vec =
        reinterpret_cast<const device vec<T, VEC_W>*>(queries);
    const device vec<T, VEC_W>* keys_vec =
        reinterpret_cast<const device vec<T, VEC_W>*>(block_keys);

    float q_reg[Q_TILE][H_IDX][ELEMS];
    int comp[Q_TILE];
    #pragma unroll
    for (int ql = 0; ql < Q_TILE; ++ql) {
        const int q = query_base + ql;
        if (q < NQ) {
            comp[ql] = complete_counts[q];
            #pragma unroll
            for (int h = 0; h < H_IDX; ++h) {
                const uint q_vec_base = uint(h * NQ + q) * D_VECS;
                #pragma unroll
                for (uint c = 0u; c < CHUNKS; ++c) {
                    const vec<T, VEC_W> qv = queries_vec[q_vec_base + c * 32u + lane];
                    #pragma unroll
                    for (uint w = 0u; w < VEC_W; ++w) {
                        q_reg[ql][h][c * VEC_W + w] = float(qv[w]);
                    }
                }
            }
        } else {
            comp[ql] = 0;
        }
    }

    const uint block_end = metal::min(first_block + uint(BLOCKS_PER_SIMD), uint(block_count));
    for (uint block_index = first_block; block_index < block_end; ++block_index) {
        const size_t key_vec_base = size_t(block_index) * size_t(D_VECS);
        float key_values[ELEMS];
        #pragma unroll
        for (uint c = 0u; c < CHUNKS; ++c) {
            const vec<T, VEC_W> kv = keys_vec[key_vec_base + c * 32u + lane];
            #pragma unroll
            for (uint w = 0u; w < VEC_W; ++w) {
                key_values[c * VEC_W + w] = float(kv[w]);
            }
        }

        #pragma unroll
        for (int ql = 0; ql < Q_TILE; ++ql) {
            const int q = query_base + ql;
            if (q >= NQ) {
                continue;
            }
            const size_t output_offset =
                size_t(q) * size_t(block_count) + size_t(block_index);
            if (int(block_index) >= comp[ql]) {
                if (lane == 0u) {
                    block_scores[output_offset] = -INFINITY;
                }
                continue;
            }
            if constexpr (H_IDX == 4) {
                float d0 = 0.0f;
                float d1 = 0.0f;
                float d2 = 0.0f;
                float d3 = 0.0f;
                #pragma unroll
                for (uint e = 0u; e < ELEMS; ++e) {
                    const float kv = key_values[e];
                    d0 = metal::fma(q_reg[ql][0][e], kv, d0);
                    d1 = metal::fma(q_reg[ql][1][e], kv, d1);
                    d2 = metal::fma(q_reg[ql][2][e], kv, d2);
                    d3 = metal::fma(q_reg[ql][3][e], kv, d3);
                }
                const bool hi16 = (lane & 16u) != 0u;
                const bool hi8 = (lane & 8u) != 0u;
                float p0 = hi16 ? d2 : d0;
                float p1 = hi16 ? d3 : d1;
                p0 += metal::simd_shuffle_xor(hi16 ? d0 : d2, 16u);
                p1 += metal::simd_shuffle_xor(hi16 ? d1 : d3, 16u);
                float ph = hi8 ? p1 : p0;
                ph += metal::simd_shuffle_xor(hi8 ? p0 : p1, 8u);
                ph += metal::simd_shuffle_xor(ph, 4u);
                ph += metal::simd_shuffle_xor(ph, 2u);
                ph += metal::simd_shuffle_xor(ph, 1u);
                const float relu_h = (ph > 0.0f) ? ph : 0.0f;
                const float sum_01 = relu_h + metal::simd_shuffle_down(relu_h, 8u);
                const float total_score = sum_01 + metal::simd_shuffle_down(sum_01, 16u);
                if (lane == 0u) {
                    block_scores[output_offset] = total_score * inv_sqrt_d;
                }
            } else {
                float score_sum = 0.0f;
                #pragma unroll
                for (int h = 0; h < H_IDX; ++h) {
                    float partial_dot = 0.0f;
                    #pragma unroll
                    for (uint e = 0u; e < ELEMS; ++e) {
                        partial_dot = metal::fma(q_reg[ql][h][e], key_values[e], partial_dot);
                    }
                    const float dot = metal::simd_sum(partial_dot);
                    score_sum += (dot > 0.0f) ? dot : 0.0f;
                }
                if (lane == 0u) {
                    block_scores[output_offset] = score_sum * inv_sqrt_d;
                }
            }
        }
    }
