// Paged shared-KV multi-query sparse SDPA — Launch 2: Split-K reduction
// (`Design 3`, issue #3076).
//
// Merges `SPLIT_K` partial online-softmax accumulators (`partial_out`,
// `partial_m`, `partial_l`) into the final `[1, query_heads, query_count, VALUE_DIM]`
// output tensor in dtype `T`.
//
// @input partial_out float
// @input partial_m float
// @input partial_l float
// @output output T
// @template T typename
// @template VALUE_DIM int
// @template SPLIT_K int
// @compile-with T=bfloat16_t VALUE_DIM=192 SPLIT_K=16
// @compile-with T=bfloat16_t VALUE_DIM=192 SPLIT_K=4
// @compile-with T=bfloat16_t VALUE_DIM=96 SPLIT_K=4
// @compile-with T=float16_t VALUE_DIM=192 SPLIT_K=16
// @compile-with T=float VALUE_DIM=32 SPLIT_K=1
// @compile-with T=float VALUE_DIM=192 SPLIT_K=4
// @contract sparse_attention::shared_kv_sdpa_tests
// @probe none, it uses no matrix units or other chip feature a probe would need to prove

    constexpr uint V_ELEMS = uint(VALUE_DIM) / 32u;
    const uint lane = thread_position_in_threadgroup.x;
    const uint q_head = threadgroup_position_in_grid.y;
    const uint query_index = threadgroup_position_in_grid.z;
    const uint query_count = uint(partial_m_shape[1]);
    const uint query_heads = uint(partial_m_shape[2]);

    const uint split_base = (query_index * query_heads + q_head) * uint(SPLIT_K);
    float global_m = -INFINITY;
    for (int s = 0; s < SPLIT_K; ++s) {
        global_m = metal::max(global_m, partial_m[split_base + uint(s)]);
    }

    float acc[V_ELEMS];
    #pragma unroll
    for (uint e = 0u; e < V_ELEMS; ++e) {
        acc[e] = 0.0f;
    }
    float global_l = 0.0f;

    for (int s = 0; s < SPLIT_K; ++s) {
        const float local_m = partial_m[split_base + uint(s)];
        const float local_l = partial_l[split_base + uint(s)];
        if (local_m == -INFINITY || local_l == 0.0f) {
            continue;
        }
        const float rescale = metal::exp(local_m - global_m);
        global_l += local_l * rescale;
        const uint partial_out_base = (split_base + uint(s)) * uint(VALUE_DIM) + lane * V_ELEMS;
        #pragma unroll
        for (uint e = 0u; e < V_ELEMS; ++e) {
            acc[e] = metal::fma(rescale, partial_out[partial_out_base + e], acc[e]);
        }
    }

    const float inv_l = (global_l > 0.0f) ? (1.0f / global_l) : 0.0f;
    const uint out_base = (q_head * query_count + query_index) * uint(VALUE_DIM) + lane * V_ELEMS;
    #pragma unroll
    for (uint e = 0u; e < V_ELEMS; ++e) {
        output[out_base + e] = T(acc[e] * inv_l);
    }
