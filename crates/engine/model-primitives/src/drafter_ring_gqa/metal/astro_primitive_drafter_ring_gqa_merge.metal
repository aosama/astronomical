// Pass 2 of template-generalized circular ring-buffer GQA sliding-window Flash
// attention for DFlash2 speculative drafters (#3576, #3590): reduces `SPLITS`
// online-softmax partial accumulators in registers into `[1, H_q, Q, HEAD_DIM]`.
//
// @input out_partials float
// @input max_partials float
// @input sum_partials float
// @output outputs InT
// @template InT typename
// @template HEAD_DIM int
// @template SPLITS int
// @compile-with InT=bfloat16_t HEAD_DIM=64 SPLITS=8
// @compile-with InT=bfloat16_t HEAD_DIM=128 SPLITS=8
// @compile-with InT=bfloat16_t HEAD_DIM=256 SPLITS=8
// @compile-with InT=float16_t HEAD_DIM=64 SPLITS=8
// @compile-with InT=float16_t HEAD_DIM=128 SPLITS=8
// @compile-with InT=float16_t HEAD_DIM=256 SPLITS=8
// @contract model_primitives::drafter_ring_gqa::drafter_ring_gqa_tests
// @probe none, verified on GPU by prove_drafter_ring_gqa_kernels at drafter load

    constexpr int VEC_WIDTH = (HEAD_DIM == 64) ? 2 : 4;
    constexpr bool HAS_HI_HALF = (HEAD_DIM == 256);
    constexpr ulong DIM_UL = ulong(HEAD_DIM);
    using AccVec = vec<float, VEC_WIDTH>;
    using InVec = vec<InT, VEC_WIDTH>;

    const uint lane = thread_position_in_threadgroup.x;
    const uint q_head = threadgroup_position_in_grid.x;
    const uint q_row = threadgroup_position_in_grid.y;
    const uint q_heads = uint(out_partials_shape[1]);
    const uint q_rows = uint(out_partials_shape[2]);
    const ulong stride_split = ulong(q_heads) * ulong(q_rows);
    const ulong qh_idx = ulong(q_head) * ulong(q_rows) + ulong(q_row);

    const uint col_lo = lane * uint(VEC_WIDTH);
    const uint col_hi = HAS_HI_HALF ? (128u + lane * 4u) : col_lo;

    float global_max = -INFINITY;
    #pragma unroll
    for (uint split_idx = 0u; split_idx < uint(SPLITS); ++split_idx) {
        global_max = metal::max(global_max, max_partials[ulong(split_idx) * stride_split + qh_idx]);
    }

    float total_sum = 0.0f;
    AccVec acc_lo = AccVec(0.0f);
    AccVec acc_hi = AccVec(0.0f);
    #pragma unroll
    for (uint split_idx = 0u; split_idx < uint(SPLITS); ++split_idx) {
        const ulong s_qh = ulong(split_idx) * stride_split + qh_idx;
        const float split_max = max_partials[s_qh];
        const float split_sum = sum_partials[s_qh];
        if (split_sum > 0.0f && split_max > -INFINITY && global_max > -INFINITY) {
            const float rescale = metal::exp(split_max - global_max);
            total_sum = metal::fma(split_sum, rescale, total_sum);
            const device float* p_ptr = out_partials + s_qh * DIM_UL;
            acc_lo = metal::fma(*(const device AccVec*)(p_ptr + col_lo), AccVec(rescale), acc_lo);
            if (HAS_HI_HALF) {
                acc_hi = metal::fma(*(const device AccVec*)(p_ptr + col_hi), AccVec(rescale), acc_hi);
            }
        }
    }

    const float inv_sum = (total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f;
    const AccVec norm_lo = acc_lo * inv_sum;
    device InT* dst = outputs + qh_idx * DIM_UL;
    *(device InVec*)(dst + col_lo) = InVec(norm_lo);
    if (HAS_HI_HALF) {
        const AccVec norm_hi = acc_hi * inv_sum;
        *(device InVec*)(dst + col_hi) = InVec(norm_hi);
    }
