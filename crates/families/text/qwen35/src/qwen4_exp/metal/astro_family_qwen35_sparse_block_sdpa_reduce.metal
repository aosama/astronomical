// In-place block-indexed sparse GQA SDPA (Launch 2: split-K reduction) for
// Qwen 4 and Flash-Next.
//
// Merges `SPLIT_K` base-2 (`log2`) online-softmax partials
// `(partial_out, partial_m, partial_l)` in float32 using coalesced
// `vec<float, VEC_W>` loads and `fast::exp2`, and writes the final
// `[1, Q_HEADS, Q, D]` bfloat16 output directly via coalesced `vec<T, VEC_W>`
// stores (issue #3101).
//
// @input partial_out float
// @input partial_m float
// @input partial_l float
// @output attention_output T
// @template T typename
// @template D int
// @template SPLIT_K int
// @compile-with T=bfloat16_t D=256 SPLIT_K=32
// @compile-with T=bfloat16_t D=256 SPLIT_K=16
// @compile-with T=bfloat16_t D=64 SPLIT_K=4
// @contract qwen4_exp::sparse_attention_kernels::sparse_attention_kernels_tests
// @probe none, the model compares it with the composed steps when it loads (proven_sparse_attention_kernels)

    constexpr uint ELEMS = uint(D) / 32u;
    constexpr uint VEC_W = ((ELEMS % 4u) == 0u) ? 4u : ((ELEMS % 2u) == 0u ? 2u : 1u);
    constexpr uint CHUNKS = ELEMS / VEC_W;
    constexpr uint D_VECS = uint(D) / VEC_W;

    const uint lane = thread_position_in_threadgroup.x;
    const uint q_head = threadgroup_position_in_grid.y;
    const uint query_index = threadgroup_position_in_grid.z;
    const uint query_count = uint(partial_m_shape[0]);
    const uint query_heads = uint(partial_m_shape[1]);
    const uint ml_base = (query_index * query_heads + q_head) * uint(SPLIT_K);

    float global_m = -INFINITY;
    #pragma unroll
    for (uint p = 0u; p < uint(SPLIT_K); ++p) {
        global_m = metal::max(global_m, partial_m[ml_base + p]);
    }

    float global_l = 0.0f;
    float out_acc[ELEMS];
    #pragma unroll
    for (uint e = 0u; e < ELEMS; ++e) {
        out_acc[e] = 0.0f;
    }

    const device vec<float, VEC_W>* partial_out_vec =
        reinterpret_cast<const device vec<float, VEC_W>*>(partial_out);
    for (uint p = 0u; p < uint(SPLIT_K); ++p) {
        const float lp = partial_l[ml_base + p];
        if (lp <= 0.0f) {
            continue;
        }
        const float mp = partial_m[ml_base + p];
        const float weight = metal::fast::exp2(mp - global_m);
        global_l += lp * weight;
        const uint p_vec_base = (ml_base + p) * D_VECS;
        #pragma unroll
        for (uint c = 0u; c < CHUNKS; ++c) {
            const vec<float, VEC_W> pv = partial_out_vec[p_vec_base + c * 32u + lane];
            #pragma unroll
            for (uint w = 0u; w < VEC_W; ++w) {
                out_acc[c * VEC_W + w] = metal::fma(weight, pv[w], out_acc[c * VEC_W + w]);
            }
        }
    }

    const float inv_l = (global_l > 0.0f) ? (1.0f / global_l) : 0.0f;
    device vec<T, VEC_W>* dst_vec =
        reinterpret_cast<device vec<T, VEC_W>*>(attention_output);
    const uint dst_vec_base = (q_head * query_count + query_index) * D_VECS;
    #pragma unroll
    for (uint c = 0u; c < CHUNKS; ++c) {
        vec<T, VEC_W> packed;
        #pragma unroll
        for (uint w = 0u; w < VEC_W; ++w) {
            packed[w] = T(out_acc[c * VEC_W + w] * inv_l);
        }
        dst_vec[dst_vec_base + c * 32u + lane] = packed;
    }
