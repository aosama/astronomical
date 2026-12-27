// Pass 2 of fused circular ring-buffer 8:1 GQA sliding-window Flash attention
// for DFlash2 speculative drafters (#3576): reduces `SPLITS` online-softmax
// partial accumulators in registers into `[1, H_q, Q, 256]`.
//
// @input out_partials float
// @input max_partials float
// @input sum_partials float
// @output outputs InT
// @template InT typename
// @template SPLITS int
// @compile-with InT=bfloat16_t SPLITS=8
// @compile-with InT=float16_t SPLITS=8
// @contract model_primitives::drafter_ring_gqa::drafter_ring_gqa_tests
// @probe none, verified against composed masked SDPA across warmup and wrap-around

    const uint lane = thread_position_in_threadgroup.x;
    const uint q_head = threadgroup_position_in_grid.x;
    const uint q_row = threadgroup_position_in_grid.y;
    const uint q_heads = uint(out_partials_shape[1]);
    const uint q_rows = uint(out_partials_shape[2]);
    const ulong stride_split = ulong(q_heads) * ulong(q_rows);
    const ulong qh_idx = ulong(q_head) * ulong(q_rows) + ulong(q_row);

    const uint col_lo = lane * 4u;
    const uint col_hi = 128u + lane * 4u;

    float global_max = -INFINITY;
    #pragma unroll
    for (uint split_idx = 0u; split_idx < uint(SPLITS); ++split_idx) {
        global_max = metal::max(global_max, max_partials[ulong(split_idx) * stride_split + qh_idx]);
    }

    float total_sum = 0.0f;
    float4 acc_lo = 0.0f;
    float4 acc_hi = 0.0f;
    #pragma unroll
    for (uint split_idx = 0u; split_idx < uint(SPLITS); ++split_idx) {
        const ulong s_qh = ulong(split_idx) * stride_split + qh_idx;
        const float split_max = max_partials[s_qh];
        const float split_sum = sum_partials[s_qh];
        if (split_sum > 0.0f && split_max > -INFINITY && global_max > -INFINITY) {
            const float rescale = metal::exp(split_max - global_max);
            total_sum = metal::fma(split_sum, rescale, total_sum);
            const device float* p_ptr = out_partials + s_qh * 256ul;
            acc_lo = metal::fma(*(const device float4*)(p_ptr + col_lo), float4(rescale), acc_lo);
            acc_hi = metal::fma(*(const device float4*)(p_ptr + col_hi), float4(rescale), acc_hi);
        }
    }

    const float inv_sum = (total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f;
    const float4 norm_lo = acc_lo * inv_sum;
    const float4 norm_hi = acc_hi * inv_sum;
    device InT* dst = outputs + qh_idx * 256ul;
    *(device vec<InT, 4>*)(dst + col_lo) =
        vec<InT, 4>(InT(norm_lo.x), InT(norm_lo.y), InT(norm_lo.z), InT(norm_lo.w));
    *(device vec<InT, 4>*)(dst + col_hi) =
        vec<InT, 4>(InT(norm_hi.x), InT(norm_hi.y), InT(norm_hi.z), InT(norm_hi.w));
