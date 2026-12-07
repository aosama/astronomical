// In-place block-indexed sparse GQA SDPA (Launch 2: split-K reduction) for
// Qwen 4 and Flash-Next.
//
// Merges `SPLIT_K` online-softmax partials `(partial_out, partial_m, partial_l)`
// in float32 and writes the final `[1, Q_HEADS, Q, D]` bfloat16 output directly.
//
// @input partial_out float
// @input partial_m float
// @input partial_l float
// @output attention_output T
// @template T typename
// @template D int
// @template SPLIT_K int
// @compile-with T=bfloat16_t D=256 SPLIT_K=16
// @compile-with T=bfloat16_t D=64 SPLIT_K=4
// @contract qwen4_exp::sparse_attention_kernels::sparse_attention_kernels_tests
// @probe none, the model compares it with the composed steps when it loads (proven_sparse_attention_kernels)

    constexpr uint ELEMS = uint(D) / 32u;
    const uint lane = thread_position_in_threadgroup.x;
    const uint q_head = threadgroup_position_in_grid.y;
    const uint query_index = threadgroup_position_in_grid.z;
    const uint query_count = uint(partial_m_shape[0]);
    const uint query_heads = uint(partial_m_shape[1]);
    const uint ml_base = (query_index * query_heads + q_head) * uint(SPLIT_K);

    float global_m = -INFINITY;
    #pragma unroll
    for (uint p = 0; p < uint(SPLIT_K); ++p) {
        global_m = metal::max(global_m, partial_m[ml_base + p]);
    }

    float global_l = 0.0f;
    float out_acc[ELEMS];
    #pragma unroll
    for (uint e = 0; e < ELEMS; ++e) {
        out_acc[e] = 0.0f;
    }

    for (uint p = 0; p < uint(SPLIT_K); ++p) {
        const float lp = partial_l[ml_base + p];
        if (lp <= 0.0f) {
            continue;
        }
        const float mp = partial_m[ml_base + p];
        const float weight = metal::exp(mp - global_m);
        global_l += lp * weight;
        const uint p_out_base = (ml_base + p) * uint(D) + lane * ELEMS;
        #pragma unroll
        for (uint e = 0; e < ELEMS; ++e) {
            out_acc[e] = metal::fma(weight, partial_out[p_out_base + e], out_acc[e]);
        }
    }

    const float inv_l = (global_l > 0.0f) ? (1.0f / global_l) : 0.0f;
    const uint dst_base = (q_head * query_count + query_index) * uint(D) + lane * ELEMS;
    #pragma unroll
    for (uint e = 0; e < ELEMS; ++e) {
        attention_output[dst_base + e] = T(out_acc[e] * inv_l);
    }
