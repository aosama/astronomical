// Shared online-softmax tile accumulation helper for Qwen 4 / Flash-Next
// contiguous and paged block-indexed sparse GQA SDPA kernels.
//
// Sharing this inner loop guarantees bit-exact (`0.00e0`) parity between
// `astro_family_qwen35_sparse_block_sdpa` and
// `astro_family_qwen35_sparse_block_sdpa_paged` when all selected blocks are
// resident in the global sparse KV pool.

template <typename T, int D, uint ELEMS>
inline void astro_qwen35_sparse_sdpa_accumulate_tile(
    int step_tokens,
    uint lane,
    const thread float (&q_reg)[ELEMS],
    const threadgroup T* k_tile,
    const threadgroup T* v_tile,
    thread float (&acc)[ELEMS],
    thread float& m_val,
    thread float& l_val
) {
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
}
