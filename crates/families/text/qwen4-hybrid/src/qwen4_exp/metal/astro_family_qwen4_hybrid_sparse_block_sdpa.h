// Shared vectorized per-block online-softmax tile accumulation helper for
// Qwen 4 / Flash-Next contiguous and paged block-indexed sparse GQA SDPA
// kernels (issue #3101).
//
// Sharing this inner loop guarantees bit-exact (`0.00e0`) parity between
// `astro_family_qwen4_hybrid_sparse_block_sdpa` and
// `astro_family_qwen4_hybrid_sparse_block_sdpa_paged` when all selected blocks are
// resident in the global sparse KV pool.
//
// Operates in base-2 (`log2`) score space (`q_reg` pre-multiplied by
// `attention_scale * LOG2E`), computes all `step_tokens` scores in a
// `COMPRESS`-token block before applying a single `fast::exp2` accumulator
// rescale per block instead of rescaling on every token, and reads
// threadgroup K/V tiles through coalesced `vec<T, VEC_W>` loads.

// Compile-time unrolled tile accumulation parameterized on `IS_FULL_BLOCK` so
// `float scores[COMPRESS]` stays 100% scalar-replaced in registers without
// duplicating the scoring, rescaling, and value-accumulation loops.
template <bool IS_FULL_BLOCK, typename T, int D, int COMPRESS, uint ELEMS, uint VEC_W>
inline void astro_qwen35_sparse_sdpa_accumulate_tile_impl(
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
    #pragma unroll
    for (uint sub = 0u; sub < uint(COMPRESS); ++sub) {
        if (IS_FULL_BLOCK || sub < step_tokens) {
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
        } else {
            scores[sub] = -INFINITY;
        }
    }

    const float new_m = metal::max(m_val, block_m);
    const float rescale = (m_val == -INFINITY) ? 0.0f : metal::fast::exp2(m_val - new_m);
    l_val *= rescale;
    #pragma unroll
    for (uint e = 0u; e < ELEMS; ++e) {
        acc[e] *= rescale;
    }
    m_val = new_m;

    #pragma unroll
    for (uint sub = 0u; sub < uint(COMPRESS); ++sub) {
        if (IS_FULL_BLOCK || sub < step_tokens) {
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
}

// Contiguous-slab helper: advances `from_step` to the next in-bounds sparse
// block or tail step so `astro_family_qwen4_hybrid_sparse_block_sdpa` can prefetch
// the next live K/V tile while computing the current tile. Templated on
// `KeptPtr` because MLX binds small `kept_blocks` arrays in `constant` space.
template <typename KeptPtr>
inline uint astro_qwen35_sparse_sdpa_next_step(
    uint from_step,
    uint owned_blocks,
    uint total_steps,
    uint block_start,
    size_t kept_row_base,
    size_t kv_head_vecs,
    int complete_count,
    int tail_start,
    int tail_count,
    uint compress,
    uint d_vecs,
    uint tile_vecs,
    KeptPtr kept_blocks,
    thread uint& out_tokens,
    thread size_t& out_base,
    thread bool& out_is_tail
) {
    for (uint s = from_step; s < total_steps; ++s) {
        if (s == owned_blocks) {
            out_tokens = uint(tail_count);
            out_base = kv_head_vecs + size_t(tail_start) * size_t(d_vecs);
            out_is_tail = true;
            return s;
        }
        const uint block_id = kept_blocks[kept_row_base + size_t(block_start + s)];
        if (block_id < uint(complete_count)) {
            out_tokens = compress;
            out_base = kv_head_vecs + size_t(block_id) * size_t(tile_vecs);
            out_is_tail = false;
            return s;
        }
    }
    return total_steps;
}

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
    if (step_tokens == uint(COMPRESS)) {
        astro_qwen35_sparse_sdpa_accumulate_tile_impl<true, T, D, COMPRESS, ELEMS, VEC_W>(
            step_tokens, lane, q_reg, k_tile, v_tile, acc, m_val, l_val
        );
    } else {
        astro_qwen35_sparse_sdpa_accumulate_tile_impl<false, T, D, COMPRESS, ELEMS, VEC_W>(
            step_tokens, lane, q_reg, k_tile, v_tile, acc, m_val, l_val
        );
    }
}

// Masked suffix tile accumulation for branching draft-tree sparse SDPA (#3778):
// bit `sub` of `token_mask` selects whether token `sub` in `k_tile`/`v_tile`
// is visible to the current tree query row.
template <typename T, int D, int COMPRESS, uint ELEMS, uint VEC_W>
inline void astro_qwen35_sparse_sdpa_accumulate_masked_tile(
    uint token_mask,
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
    #pragma unroll
    for (uint sub = 0u; sub < uint(COMPRESS); ++sub) {
        if ((token_mask & (1u << sub)) != 0u) {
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
        } else {
            scores[sub] = -INFINITY;
        }
    }

    if (block_m == -INFINITY) {
        return;
    }
    const float new_m = metal::max(m_val, block_m);
    const float rescale = (m_val == -INFINITY) ? 0.0f : metal::fast::exp2(m_val - new_m);
    l_val *= rescale;
    #pragma unroll
    for (uint e = 0u; e < ELEMS; ++e) {
        acc[e] *= rescale;
    }
    m_val = new_m;

    #pragma unroll
    for (uint sub = 0u; sub < uint(COMPRESS); ++sub) {
        if ((token_mask & (1u << sub)) != 0u) {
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
}
