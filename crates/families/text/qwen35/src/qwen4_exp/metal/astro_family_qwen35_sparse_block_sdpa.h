// Shared vectorized per-block online-softmax tile accumulation helper for
// Qwen 4 / Flash-Next contiguous and paged block-indexed sparse GQA SDPA
// kernels (issue #3101).
//
// Sharing this inner loop guarantees bit-exact (`0.00e0`) parity between
// `astro_family_qwen35_sparse_block_sdpa` and
// `astro_family_qwen35_sparse_block_sdpa_paged` when all selected blocks are
// resident in the global sparse KV pool.
//
// Operates in base-2 (`log2`) score space (`q_reg` pre-multiplied by
// `attention_scale * LOG2E`), computes all `step_tokens` scores in a
// `COMPRESS`-token block before applying a single `fast::exp2` accumulator
// rescale per block instead of rescaling on every token, and reads
// threadgroup K/V tiles through coalesced `vec<T, VEC_W>` loads.

template <typename T, int D, int COMPRESS, uint ELEMS, uint VEC_W>
inline void astro_qwen35_sparse_sdpa_accumulate_tile(
    uint step_tokens,
    uint lane,
    const thread float (&q_reg)[ELEMS],
    const threadgroup vec<T, VEC_W>* k_tile,
    const threadgroup vec<T, VEC_W>* v_tile,
    thread float (&acc)[ELEMS],
    thread float& m_val,
    thread float& l_val
) {
    constexpr uint CHUNKS = ELEMS / VEC_W;
    constexpr uint D_VECS = uint(D) / VEC_W;

    float scores[COMPRESS];
    float block_m = -INFINITY;
    for (uint sub = 0u; sub < step_tokens; ++sub) {
        const uint tile_vec_base = sub * D_VECS;
        float dot = 0.0f;
        #pragma unroll
        for (uint c = 0u; c < CHUNKS; ++c) {
            const vec<T, VEC_W> kv = k_tile[tile_vec_base + c * 32u + lane];
            #pragma unroll
            for (uint w = 0u; w < VEC_W; ++w) {
                dot = metal::fma(q_reg[c * VEC_W + w], float(kv[w]), dot);
            }
        }
        const float score = metal::simd_sum(dot);
        scores[sub] = score;
        block_m = metal::max(block_m, score);
    }

    const float new_m = metal::max(m_val, block_m);
    const float rescale = (m_val == -INFINITY) ? 0.0f : metal::fast::exp2(m_val - new_m);
    l_val *= rescale;
    #pragma unroll
    for (uint e = 0u; e < ELEMS; ++e) {
        acc[e] *= rescale;
    }
    m_val = new_m;

    for (uint sub = 0u; sub < step_tokens; ++sub) {
        const float weight = metal::fast::exp2(scores[sub] - m_val);
        l_val += weight;
        const uint tile_vec_base = sub * D_VECS;
        #pragma unroll
        for (uint c = 0u; c < CHUNKS; ++c) {
            const vec<T, VEC_W> vv = v_tile[tile_vec_base + c * 32u + lane];
            #pragma unroll
            for (uint w = 0u; w < VEC_W; ++w) {
                acc[c * VEC_W + w] = metal::fma(weight, float(vv[w]), acc[c * VEC_W + w]);
            }
        }
    }
}
