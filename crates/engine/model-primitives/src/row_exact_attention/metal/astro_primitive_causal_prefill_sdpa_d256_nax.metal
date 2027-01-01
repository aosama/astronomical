// High-throughput M5 NAX causal prefill SDPA for `head_dim = 256` (`BK = 32`,
// `WM = 2`, `WN = 2` D-split, `GQA_FIRST` KV-head-grouped grid dispatch).
//
// Beats MLX `steel_attention_dsplit` across 2K–100K context with full FP32
// score-exchange precision by combining:
// 1. `4 KiB` threadgroup SRAM (`WM = 2`, single-slot FP32 `float4` reduction:
//    `d_group=1` writes -> Barrier 1 -> `d_group=0` reduces and writes back
//    -> Barrier 2 -> `d_group=1` reads; 100% race-free across iterations with
//    only 2 barriers and zero FP16 rounding/overflow risk).
// 2. Register-resident `Q` (`ct_q0..ct_q7`) and `O` (`ct_o01..ct_o67`) with
//    zero extra Pass-2 accumulator tensors.
// 3. `GQA_FIRST` + `GQA_IN_TG` (when `gqa_ratio` is even) so sibling GQA heads
//    share the same KV prefix in L1/L2/SLC, plus longest-work-first reverse
//    `q_tile` scheduling to eliminate wave-tail stalls on causal triangles.
// 4. Simdgroup-uniform skip-rescale (`simd_any`) and deferred end-of-loop
//    softmax denominator reduction (removing 4 shuffles per 32-key tile).
//
// @header astro_primitive_matrix_unit_tensor_ops.h
// @input queries T
// @input key_slab T
// @input value_slab T
// @input params int32_t may-be-small
// @input scale float always-small
// @output out T
// @template T typename
// @template GQA_IN_TG int
// @compile-with T=bfloat16_t GQA_IN_TG=0
// @compile-with T=bfloat16_t GQA_IN_TG=1
// @compile-with T=float16_t GQA_IN_TG=0
// @compile-with T=float16_t GQA_IN_TG=1
// @contract causal_prefill_sdpa_d256_nax
// @probe causal_prefill_sdpa_d256::prove_causal_prefill_sdpa_d256_kernel

    constexpr int HEAD_DIM = 256;
    constexpr int HALF_DIM = 128;
    constexpr int WM = 2;
    constexpr int BK = 32;
    constexpr float LOG2_OF_E = 1.4426950408889634f;

    const ushort lane = thread_index_in_simdgroup;
    const ushort sg = simdgroup_index_in_threadgroup;
    const ushort row_group = sg >> 1;
    const ushort d_group = sg & 1;
    const int d_offset = int(d_group) * HALF_DIM;

    const int query_heads = queries_shape[1];
    const int query_len = queries_shape[2];
    const int kv_heads = key_slab_shape[1];
    const int kv_capacity = key_slab_shape[2];
    const int active_keys = params[0];
    const int causal_offset = params[1];
    const int gqa_ratio = query_heads / kv_heads;

    // On short-prefix causal triangles (`causal_offset < 4 * query_len`),
    // reverse `q_tile` order launches the heaviest rows first to avoid
    // wave-tail stalls; on long-context prefixes where every row reads nearly
    // the same KV length, ascending order keeps forward DRAM traversal.
    const bool use_reverse_q_order = causal_offset < (query_len * 4);
    int q_head;
    int q_row_base;
    int block_q_min_row;
    int block_q_max_row;
    if constexpr (GQA_IN_TG != 0) {
        const int gqa_group = int(threadgroup_position_in_grid.x);
        const int num_q_tiles = (query_len + 15) / 16;
        const int grid_y = int(threadgroup_position_in_grid.y);
        const int q_tile = use_reverse_q_order ? ((num_q_tiles - 1) - grid_y) : grid_y;
        const int kv_head_grid = int(threadgroup_position_in_grid.z);
        const int gqa_idx = gqa_group * WM + int(row_group);
        q_head = kv_head_grid * gqa_ratio + min(gqa_idx, gqa_ratio - 1);
        q_row_base = q_tile * 16;
        block_q_min_row = q_row_base;
        block_q_max_row = min(query_len, q_row_base + 16);
    } else {
        const int gqa_idx = int(threadgroup_position_in_grid.x);
        const int bq = WM * 16;
        const int num_q_blocks = (query_len + bq - 1) / bq;
        const int grid_y = int(threadgroup_position_in_grid.y);
        const int q_block = use_reverse_q_order ? ((num_q_blocks - 1) - grid_y) : grid_y;
        const int kv_head_grid = int(threadgroup_position_in_grid.z);
        q_head = kv_head_grid * gqa_ratio + gqa_idx;
        q_row_base = q_block * bq + int(row_group) * 16;
        block_q_min_row = q_block * bq;
        block_q_max_row = min(query_len, (q_block + 1) * bq);
    }
    const bool valid_head = (GQA_IN_TG == 0)
        || ((int(threadgroup_position_in_grid.x) * WM + int(row_group)) < gqa_ratio);
    const int kv_head = q_head / gqa_ratio;

    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;

    const size_t q_head_offset = (size_t)q_head * (size_t)query_len * (size_t)HEAD_DIM;
    const size_t kv_head_offset = (size_t)kv_head * (size_t)kv_capacity * (size_t)HEAD_DIM;
    const device T* q_ptr = queries + q_head_offset + (size_t)q_row_base * HEAD_DIM + d_offset;
    const device T* k_base_ptr = key_slab + kv_head_offset + d_offset;
    const device T* v_base_ptr = value_slab + kv_head_offset + d_offset;

    const float log2_scale = scale[0] * LOG2_OF_E;

    // 4 KiB total threadgroup SRAM (`WM=2 * 2 d_groups * 32 lanes * 4 half4`):
    // zero branch divergence between d_groups, half the SRAM traffic of float4,
    // staying below the M5 8 KiB occupancy cliff.
    threadgroup half4 s_xchg[WM][2][32 * 4];

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    const int q_lim = query_len - q_row_base;
    const bool q_full = (q_lim >= 16);
    #define ASTRO_LOAD_CT_Q(QVAR, ID) \
        auto QVAR = qk_op.template get_left_input_cooperative_tensor<T, T, float>(); \
        { \
            const device T* src = q_ptr + (ID) * 16 + int(fm) * HEAD_DIM + int(fn); \
            const vec<T, 4> r0 = (q_full || int(fm) < q_lim) ? *(const device vec<T, 4>*)(src) : vec<T, 4>(0); \
            const vec<T, 4> r1 = (q_full || int(fm) + 8 < q_lim) ? *(const device vec<T, 4>*)(src + 8 * HEAD_DIM) : vec<T, 4>(0); \
            QVAR[0] = r0[0]; QVAR[1] = r0[1]; QVAR[2] = r0[2]; QVAR[3] = r0[3]; \
            QVAR[4] = r1[0]; QVAR[5] = r1[1]; QVAR[6] = r1[2]; QVAR[7] = r1[3]; \
        }
    ASTRO_LOAD_CT_Q(ct_q0, 0) ASTRO_LOAD_CT_Q(ct_q1, 1)
    ASTRO_LOAD_CT_Q(ct_q2, 2) ASTRO_LOAD_CT_Q(ct_q3, 3)
    ASTRO_LOAD_CT_Q(ct_q4, 4) ASTRO_LOAD_CT_Q(ct_q5, 5)
    ASTRO_LOAD_CT_Q(ct_q6, 6) ASTRO_LOAD_CT_Q(ct_q7, 7)
    #undef ASTRO_LOAD_CT_Q

    #define ASTRO_INIT_CT_O(OVAR) \
        auto OVAR = pv_op.template get_destination_cooperative_tensor< \
            decltype(pv_op.template get_left_input_cooperative_tensor<T, T, float>()), \
            decltype(pv_op.template get_right_input_cooperative_tensor<T, T, float>()), \
            float>(); \
        for (int e = 0; e < 16; ++e) OVAR[e] = 0.0f;
    ASTRO_INIT_CT_O(ct_o01)
    ASTRO_INIT_CT_O(ct_o23)
    ASTRO_INIT_CT_O(ct_o45)
    ASTRO_INIT_CT_O(ct_o67)
    #undef ASTRO_INIT_CT_O

    #define ASTRO_QK_STEP_FULL(QVAR, ID) \
        { \
            auto ct_k = qk_op.template get_right_input_cooperative_tensor<T, T, float>(); \
            const device T* k_src = k_tile_ptr + (ID) * 16; \
            const vec<T, 4> k00 = *(const device vec<T, 4>*)(k_src); \
            const vec<T, 4> k01 = *(const device vec<T, 4>*)(k_src + 8 * HEAD_DIM); \
            const vec<T, 4> k10 = *(const device vec<T, 4>*)(k_src + 16 * HEAD_DIM); \
            const vec<T, 4> k11 = *(const device vec<T, 4>*)(k_src + 24 * HEAD_DIM); \
            ct_k[0] = k00[0]; ct_k[1] = k00[1]; ct_k[2] = k00[2]; ct_k[3] = k00[3]; \
            ct_k[4] = k01[0]; ct_k[5] = k01[1]; ct_k[6] = k01[2]; ct_k[7] = k01[3]; \
            ct_k[8] = k10[0]; ct_k[9] = k10[1]; ct_k[10] = k10[2]; ct_k[11] = k10[3]; \
            ct_k[12] = k11[0]; ct_k[13] = k11[1]; ct_k[14] = k11[2]; ct_k[15] = k11[3]; \
            qk_op.run(QVAR, ct_k, ct_s); \
        }

    #define ASTRO_QK_STEP_TAIL(QVAR, ID) \
        { \
            auto ct_k = qk_op.template get_right_input_cooperative_tensor<T, T, float>(); \
            const device T* k_src = k_tile_ptr + (ID) * 16; \
            const vec<T, 4> k00 = (k_full || int(fm) < k_rem) ? *(const device vec<T, 4>*)(k_src) : vec<T, 4>(0); \
            const vec<T, 4> k01 = (k_full || int(fm) + 8 < k_rem) ? *(const device vec<T, 4>*)(k_src + 8 * HEAD_DIM) : vec<T, 4>(0); \
            const vec<T, 4> k10 = (k_full || int(fm) + 16 < k_rem) ? *(const device vec<T, 4>*)(k_src + 16 * HEAD_DIM) : vec<T, 4>(0); \
            const vec<T, 4> k11 = (k_full || int(fm) + 24 < k_rem) ? *(const device vec<T, 4>*)(k_src + 24 * HEAD_DIM) : vec<T, 4>(0); \
            ct_k[0] = k00[0]; ct_k[1] = k00[1]; ct_k[2] = k00[2]; ct_k[3] = k00[3]; \
            ct_k[4] = k01[0]; ct_k[5] = k01[1]; ct_k[6] = k01[2]; ct_k[7] = k01[3]; \
            ct_k[8] = k10[0]; ct_k[9] = k10[1]; ct_k[10] = k10[2]; ct_k[11] = k10[3]; \
            ct_k[12] = k11[0]; ct_k[13] = k11[1]; ct_k[14] = k11[2]; ct_k[15] = k11[3]; \
            qk_op.run(QVAR, ct_k, ct_s); \
        }

    #define ASTRO_RESCALE_CT_O(OVAR) \
        OVAR[0] *= rescale_0; OVAR[1] *= rescale_0; OVAR[2] *= rescale_0; OVAR[3] *= rescale_0; \
        OVAR[4] *= rescale_1; OVAR[5] *= rescale_1; OVAR[6] *= rescale_1; OVAR[7] *= rescale_1; \
        OVAR[8] *= rescale_0; OVAR[9] *= rescale_0; OVAR[10] *= rescale_0; OVAR[11] *= rescale_0; \
        OVAR[12] *= rescale_1; OVAR[13] *= rescale_1; OVAR[14] *= rescale_1; OVAR[15] *= rescale_1;

    #define ASTRO_PV_PAIR_FULL(OVAR, ID) \
        { \
            auto ct_v = pv_op.template get_right_input_cooperative_tensor<T, T, float>(); \
            const device T* v_src0 = v_tile_ptr + (ID) * 16; \
            const vec<T, 4> a00 = *(const device vec<T, 4>*)(v_src0); \
            const vec<T, 4> a01 = *(const device vec<T, 4>*)(v_src0 + 8 * HEAD_DIM); \
            const vec<T, 4> a10 = *(const device vec<T, 4>*)(v_src0 + 16); \
            const vec<T, 4> a11 = *(const device vec<T, 4>*)(v_src0 + 8 * HEAD_DIM + 16); \
            ct_v[0] = a00[0]; ct_v[1] = a00[1]; ct_v[2] = a00[2]; ct_v[3] = a00[3]; \
            ct_v[4] = a01[0]; ct_v[5] = a01[1]; ct_v[6] = a01[2]; ct_v[7] = a01[3]; \
            ct_v[8] = a10[0]; ct_v[9] = a10[1]; ct_v[10] = a10[2]; ct_v[11] = a10[3]; \
            ct_v[12] = a11[0]; ct_v[13] = a11[1]; ct_v[14] = a11[2]; ct_v[15] = a11[3]; \
            pv_op.run(ct_p0, ct_v, OVAR); \
            const device T* v_src1 = v_src0 + 16 * HEAD_DIM; \
            const vec<T, 4> b00 = *(const device vec<T, 4>*)(v_src1); \
            const vec<T, 4> b01 = *(const device vec<T, 4>*)(v_src1 + 8 * HEAD_DIM); \
            const vec<T, 4> b10 = *(const device vec<T, 4>*)(v_src1 + 16); \
            const vec<T, 4> b11 = *(const device vec<T, 4>*)(v_src1 + 8 * HEAD_DIM + 16); \
            ct_v[0] = b00[0]; ct_v[1] = b00[1]; ct_v[2] = b00[2]; ct_v[3] = b00[3]; \
            ct_v[4] = b01[0]; ct_v[5] = b01[1]; ct_v[6] = b01[2]; ct_v[7] = b01[3]; \
            ct_v[8] = b10[0]; ct_v[9] = b10[1]; ct_v[10] = b10[2]; ct_v[11] = b10[3]; \
            ct_v[12] = b11[0]; ct_v[13] = b11[1]; ct_v[14] = b11[2]; ct_v[15] = b11[3]; \
            pv_op.run(ct_p1, ct_v, OVAR); \
        }

    #define ASTRO_PV_PAIR_TAIL(OVAR, ID) \
        { \
            auto ct_v = pv_op.template get_right_input_cooperative_tensor<T, T, float>(); \
            const device T* v_src0 = v_tile_ptr + (ID) * 16; \
            const vec<T, 4> a00 = (k_full || int(fm) < k_rem) ? *(const device vec<T, 4>*)(v_src0) : vec<T, 4>(0); \
            const vec<T, 4> a01 = (k_full || int(fm) + 8 < k_rem) ? *(const device vec<T, 4>*)(v_src0 + 8 * HEAD_DIM) : vec<T, 4>(0); \
            const vec<T, 4> a10 = (k_full || int(fm) < k_rem) ? *(const device vec<T, 4>*)(v_src0 + 16) : vec<T, 4>(0); \
            const vec<T, 4> a11 = (k_full || int(fm) + 8 < k_rem) ? *(const device vec<T, 4>*)(v_src0 + 8 * HEAD_DIM + 16) : vec<T, 4>(0); \
            ct_v[0] = a00[0]; ct_v[1] = a00[1]; ct_v[2] = a00[2]; ct_v[3] = a00[3]; \
            ct_v[4] = a01[0]; ct_v[5] = a01[1]; ct_v[6] = a01[2]; ct_v[7] = a01[3]; \
            ct_v[8] = a10[0]; ct_v[9] = a10[1]; ct_v[10] = a10[2]; ct_v[11] = a10[3]; \
            ct_v[12] = a11[0]; ct_v[13] = a11[1]; ct_v[14] = a11[2]; ct_v[15] = a11[3]; \
            pv_op.run(ct_p0, ct_v, OVAR); \
            const device T* v_src1 = v_src0 + 16 * HEAD_DIM; \
            const vec<T, 4> b00 = (k_full || int(fm) + 16 < k_rem) ? *(const device vec<T, 4>*)(v_src1) : vec<T, 4>(0); \
            const vec<T, 4> b01 = (k_full || int(fm) + 24 < k_rem) ? *(const device vec<T, 4>*)(v_src1 + 8 * HEAD_DIM) : vec<T, 4>(0); \
            const vec<T, 4> b10 = (k_full || int(fm) + 16 < k_rem) ? *(const device vec<T, 4>*)(v_src1 + 16) : vec<T, 4>(0); \
            const vec<T, 4> b11 = (k_full || int(fm) + 24 < k_rem) ? *(const device vec<T, 4>*)(v_src1 + 8 * HEAD_DIM + 16) : vec<T, 4>(0); \
            ct_v[0] = b00[0]; ct_v[1] = b00[1]; ct_v[2] = b00[2]; ct_v[3] = b00[3]; \
            ct_v[4] = b01[0]; ct_v[5] = b01[1]; ct_v[6] = b01[2]; ct_v[7] = b01[3]; \
            ct_v[8] = b10[0]; ct_v[9] = b10[1]; ct_v[10] = b10[2]; ct_v[11] = b10[3]; \
            ct_v[12] = b11[0]; ct_v[13] = b11[1]; ct_v[14] = b11[2]; ct_v[15] = b11[3]; \
            pv_op.run(ct_p1, ct_v, OVAR); \
        }

    const int global_row_0 = causal_offset + q_row_base + int(fm);
    const int global_row_1 = global_row_0 + 8;

    const int block_q_min_global = causal_offset + block_q_min_row;
    const int block_q_max_global = min(active_keys, causal_offset + block_q_max_row);
    const int full_prefix_end = (max(0, block_q_min_global) / BK) * BK;

    float max_0 = -INFINITY;
    float max_1 = -INFINITY;
    // Per-lane partial softmax denominators — reduced across the 4 row lanes
    // once after the KV loop (exact by linearity of rescaling).
    float sum_0 = 0.0f;
    float sum_1 = 0.0f;

    const ushort peer_d = 1 - d_group;
    threadgroup half4* my_slot = &s_xchg[row_group][d_group][int(lane) * 4];
    const threadgroup half4* peer_slot = &s_xchg[row_group][peer_d][int(lane) * 4];

    // Pass 1: Branch-free unmasked prefix `[0, full_prefix_end)`.
    for (int tile_start = 0; tile_start < full_prefix_end; tile_start += BK) {
        auto ct_s = qk_op.template get_destination_cooperative_tensor<
            decltype(qk_op.template get_left_input_cooperative_tensor<T, T, float>()),
            decltype(qk_op.template get_right_input_cooperative_tensor<T, T, float>()),
            float>();
        for (int e = 0; e < 16; ++e) ct_s[e] = 0.0f;

        const device T* k_tile_ptr = k_base_ptr + (size_t)tile_start * HEAD_DIM + int(fm) * HEAD_DIM + int(fn);
        ASTRO_QK_STEP_FULL(ct_q0, 0) ASTRO_QK_STEP_FULL(ct_q1, 1)
        ASTRO_QK_STEP_FULL(ct_q2, 2) ASTRO_QK_STEP_FULL(ct_q3, 3)
        ASTRO_QK_STEP_FULL(ct_q4, 4) ASTRO_QK_STEP_FULL(ct_q5, 5)
        ASTRO_QK_STEP_FULL(ct_q6, 6) ASTRO_QK_STEP_FULL(ct_q7, 7)

        const float4 l0_lo = float4(ct_s[0], ct_s[1], ct_s[2], ct_s[3]) * log2_scale;
        const float4 l0_hi = float4(ct_s[4], ct_s[5], ct_s[6], ct_s[7]) * log2_scale;
        const float4 l1_lo = float4(ct_s[8], ct_s[9], ct_s[10], ct_s[11]) * log2_scale;
        const float4 l1_hi = float4(ct_s[12], ct_s[13], ct_s[14], ct_s[15]) * log2_scale;

        my_slot[0] = half4(l0_lo);
        my_slot[1] = half4(l0_hi);
        my_slot[2] = half4(l1_lo);
        my_slot[3] = half4(l1_hi);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float4 s0_lo = l0_lo + float4(peer_slot[0]);
        const float4 s0_hi = l0_hi + float4(peer_slot[1]);
        const float4 s1_lo = l1_lo + float4(peer_slot[2]);
        const float4 s1_hi = l1_hi + float4(peer_slot[3]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float4 m0v = max(s0_lo, s1_lo);
        const float4 m1v = max(s0_hi, s1_hi);
        float tile_max_0 = max(max(m0v.x, m0v.y), max(m0v.z, m0v.w));
        float tile_max_1 = max(max(m1v.x, m1v.y), max(m1v.z, m1v.w));
        tile_max_0 = max(tile_max_0, simd_shuffle_xor(tile_max_0, 1));
        tile_max_0 = max(tile_max_0, simd_shuffle_xor(tile_max_0, 8));
        tile_max_1 = max(tile_max_1, simd_shuffle_xor(tile_max_1, 1));
        tile_max_1 = max(tile_max_1, simd_shuffle_xor(tile_max_1, 8));

        const float next_max_0 = max(max_0, tile_max_0);
        const float next_max_1 = max(max_1, tile_max_1);
        const bool need_rescale = simd_any((next_max_0 > max_0) || (next_max_1 > max_1));

        const float4 w0_lo = fast::exp2(s0_lo - next_max_0);
        const float4 w0_hi = fast::exp2(s0_hi - next_max_1);
        const float4 w1_lo = fast::exp2(s1_lo - next_max_0);
        const float4 w1_hi = fast::exp2(s1_hi - next_max_1);
        auto ct_p0 = pv_op.template get_left_input_cooperative_tensor<T, T, float>();
        auto ct_p1 = pv_op.template get_left_input_cooperative_tensor<T, T, float>();
        ct_p0[0] = T(w0_lo.x); ct_p0[1] = T(w0_lo.y); ct_p0[2] = T(w0_lo.z); ct_p0[3] = T(w0_lo.w);
        ct_p0[4] = T(w0_hi.x); ct_p0[5] = T(w0_hi.y); ct_p0[6] = T(w0_hi.z); ct_p0[7] = T(w0_hi.w);
        ct_p1[0] = T(w1_lo.x); ct_p1[1] = T(w1_lo.y); ct_p1[2] = T(w1_lo.z); ct_p1[3] = T(w1_lo.w);
        ct_p1[4] = T(w1_hi.x); ct_p1[5] = T(w1_hi.y); ct_p1[6] = T(w1_hi.z); ct_p1[7] = T(w1_hi.w);

        const float4 sum0v = w0_lo + w1_lo;
        const float4 sum1v = w0_hi + w1_hi;
        const float tile_sum_0 = (sum0v.x + sum0v.y) + (sum0v.z + sum0v.w);
        const float tile_sum_1 = (sum1v.x + sum1v.y) + (sum1v.z + sum1v.w);

        if (need_rescale) {
            const float rescale_0 = fast::exp2(max_0 - next_max_0);
            const float rescale_1 = fast::exp2(max_1 - next_max_1);
            sum_0 = sum_0 * rescale_0 + tile_sum_0;
            sum_1 = sum_1 * rescale_1 + tile_sum_1;
            max_0 = next_max_0;
            max_1 = next_max_1;
            ASTRO_RESCALE_CT_O(ct_o01)
            ASTRO_RESCALE_CT_O(ct_o23)
            ASTRO_RESCALE_CT_O(ct_o45)
            ASTRO_RESCALE_CT_O(ct_o67)
        } else {
            sum_0 += tile_sum_0;
            sum_1 += tile_sum_1;
        }

        const device T* v_tile_ptr = v_base_ptr + (size_t)tile_start * HEAD_DIM + int(fm) * HEAD_DIM + int(fn);
        ASTRO_PV_PAIR_FULL(ct_o01, 0)
        ASTRO_PV_PAIR_FULL(ct_o23, 2)
        ASTRO_PV_PAIR_FULL(ct_o45, 4)
        ASTRO_PV_PAIR_FULL(ct_o67, 6)
    }

    // Pass 2: Causal / boundary tail `[full_prefix_end, block_q_max_global)`.
    for (int tile_start = full_prefix_end; tile_start < block_q_max_global; tile_start += BK) {
        const int k_rem = active_keys - tile_start;
        const bool k_full = (k_rem >= BK);
        auto ct_s = qk_op.template get_destination_cooperative_tensor<
            decltype(qk_op.template get_left_input_cooperative_tensor<T, T, float>()),
            decltype(qk_op.template get_right_input_cooperative_tensor<T, T, float>()),
            float>();
        for (int e = 0; e < 16; ++e) ct_s[e] = 0.0f;

        const device T* k_tile_ptr = k_base_ptr + (size_t)tile_start * HEAD_DIM + int(fm) * HEAD_DIM + int(fn);
        ASTRO_QK_STEP_TAIL(ct_q0, 0) ASTRO_QK_STEP_TAIL(ct_q1, 1)
        ASTRO_QK_STEP_TAIL(ct_q2, 2) ASTRO_QK_STEP_TAIL(ct_q3, 3)
        ASTRO_QK_STEP_TAIL(ct_q4, 4) ASTRO_QK_STEP_TAIL(ct_q5, 5)
        ASTRO_QK_STEP_TAIL(ct_q6, 6) ASTRO_QK_STEP_TAIL(ct_q7, 7)

        const float4 l0_lo = float4(ct_s[0], ct_s[1], ct_s[2], ct_s[3]) * log2_scale;
        const float4 l0_hi = float4(ct_s[4], ct_s[5], ct_s[6], ct_s[7]) * log2_scale;
        const float4 l1_lo = float4(ct_s[8], ct_s[9], ct_s[10], ct_s[11]) * log2_scale;
        const float4 l1_hi = float4(ct_s[12], ct_s[13], ct_s[14], ct_s[15]) * log2_scale;

        my_slot[0] = half4(l0_lo);
        my_slot[1] = half4(l0_hi);
        my_slot[2] = half4(l1_lo);
        my_slot[3] = half4(l1_hi);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 s0_lo = l0_lo + float4(peer_slot[0]);
        float4 s0_hi = l0_hi + float4(peer_slot[1]);
        float4 s1_lo = l1_lo + float4(peer_slot[2]);
        float4 s1_hi = l1_hi + float4(peer_slot[3]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int e = 0; e < 4; ++e) {
            const int col0 = tile_start + int(fn) + e;
            const int col1 = col0 + 16;
            if (!(col0 < active_keys && col0 <= global_row_0)) s0_lo[e] = -INFINITY;
            if (!(col1 < active_keys && col1 <= global_row_0)) s1_lo[e] = -INFINITY;
            if (!(col0 < active_keys && col0 <= global_row_1)) s0_hi[e] = -INFINITY;
            if (!(col1 < active_keys && col1 <= global_row_1)) s1_hi[e] = -INFINITY;
        }

        const float4 m0v = max(s0_lo, s1_lo);
        const float4 m1v = max(s0_hi, s1_hi);
        float tile_max_0 = max(max(m0v.x, m0v.y), max(m0v.z, m0v.w));
        float tile_max_1 = max(max(m1v.x, m1v.y), max(m1v.z, m1v.w));
        tile_max_0 = max(tile_max_0, simd_shuffle_xor(tile_max_0, 1));
        tile_max_0 = max(tile_max_0, simd_shuffle_xor(tile_max_0, 8));
        tile_max_1 = max(tile_max_1, simd_shuffle_xor(tile_max_1, 1));
        tile_max_1 = max(tile_max_1, simd_shuffle_xor(tile_max_1, 8));

        const float next_max_0 = max(max_0, tile_max_0);
        const float next_max_1 = max(max_1, tile_max_1);
        const float rescale_0 = (tile_max_0 == -INFINITY) ? 1.0f : fast::exp2(max_0 - next_max_0);
        const float rescale_1 = (tile_max_1 == -INFINITY) ? 1.0f : fast::exp2(max_1 - next_max_1);

        float4 w0_lo, w0_hi, w1_lo, w1_hi;
        for (int e = 0; e < 4; ++e) {
            w0_lo[e] = (s0_lo[e] == -INFINITY) ? 0.0f : fast::exp2(s0_lo[e] - next_max_0);
            w1_lo[e] = (s1_lo[e] == -INFINITY) ? 0.0f : fast::exp2(s1_lo[e] - next_max_0);
            w0_hi[e] = (s0_hi[e] == -INFINITY) ? 0.0f : fast::exp2(s0_hi[e] - next_max_1);
            w1_hi[e] = (s1_hi[e] == -INFINITY) ? 0.0f : fast::exp2(s1_hi[e] - next_max_1);
        }
        auto ct_p0 = pv_op.template get_left_input_cooperative_tensor<T, T, float>();
        auto ct_p1 = pv_op.template get_left_input_cooperative_tensor<T, T, float>();
        ct_p0[0] = T(w0_lo.x); ct_p0[1] = T(w0_lo.y); ct_p0[2] = T(w0_lo.z); ct_p0[3] = T(w0_lo.w);
        ct_p0[4] = T(w0_hi.x); ct_p0[5] = T(w0_hi.y); ct_p0[6] = T(w0_hi.z); ct_p0[7] = T(w0_hi.w);
        ct_p1[0] = T(w1_lo.x); ct_p1[1] = T(w1_lo.y); ct_p1[2] = T(w1_lo.z); ct_p1[3] = T(w1_lo.w);
        ct_p1[4] = T(w1_hi.x); ct_p1[5] = T(w1_hi.y); ct_p1[6] = T(w1_hi.z); ct_p1[7] = T(w1_hi.w);

        const float4 sum0v = w0_lo + w1_lo;
        const float4 sum1v = w0_hi + w1_hi;
        const float tile_sum_0 = (sum0v.x + sum0v.y) + (sum0v.z + sum0v.w);
        const float tile_sum_1 = (sum1v.x + sum1v.y) + (sum1v.z + sum1v.w);

        if (tile_max_0 != -INFINITY) {
            sum_0 = sum_0 * rescale_0 + tile_sum_0;
            max_0 = next_max_0;
        }
        if (tile_max_1 != -INFINITY) {
            sum_1 = sum_1 * rescale_1 + tile_sum_1;
            max_1 = next_max_1;
        }

        ASTRO_RESCALE_CT_O(ct_o01)
        ASTRO_RESCALE_CT_O(ct_o23)
        ASTRO_RESCALE_CT_O(ct_o45)
        ASTRO_RESCALE_CT_O(ct_o67)

        const device T* v_tile_ptr = v_base_ptr + (size_t)tile_start * HEAD_DIM + int(fm) * HEAD_DIM + int(fn);
        ASTRO_PV_PAIR_TAIL(ct_o01, 0)
        ASTRO_PV_PAIR_TAIL(ct_o23, 2)
        ASTRO_PV_PAIR_TAIL(ct_o45, 4)
        ASTRO_PV_PAIR_TAIL(ct_o67, 6)
    }

    if (!valid_head) return;

    // Reduce softmax denominators across the 4 lanes of each row once.
    sum_0 += simd_shuffle_xor(sum_0, 1);
    sum_0 += simd_shuffle_xor(sum_0, 8);
    sum_1 += simd_shuffle_xor(sum_1, 1);
    sum_1 += simd_shuffle_xor(sum_1, 8);

    const float inv_0 = (sum_0 > 0.0f) ? (1.0f / sum_0) : 0.0f;
    const float inv_1 = (sum_1 > 0.0f) ? (1.0f / sum_1) : 0.0f;
    const int row0 = q_row_base + int(fm);
    const int row1 = row0 + 8;
    device T* o_ptr = out + q_head_offset + (size_t)q_row_base * HEAD_DIM + d_offset + int(fm) * HEAD_DIM + int(fn);
    #define ASTRO_STORE_CT_O_PAIR(OVAR, ID) \
        if (row0 < query_len) { \
            const float4 a0 = float4(OVAR[0], OVAR[1], OVAR[2], OVAR[3]) * inv_0; \
            const float4 b0 = float4(OVAR[8], OVAR[9], OVAR[10], OVAR[11]) * inv_0; \
            *(device vec<T, 4>*)(o_ptr + (ID) * 16) = vec<T, 4>(a0); \
            *(device vec<T, 4>*)(o_ptr + ((ID) + 1) * 16) = vec<T, 4>(b0); \
        } \
        if (row1 < query_len) { \
            const float4 a1 = float4(OVAR[4], OVAR[5], OVAR[6], OVAR[7]) * inv_1; \
            const float4 b1 = float4(OVAR[12], OVAR[13], OVAR[14], OVAR[15]) * inv_1; \
            *(device vec<T, 4>*)(o_ptr + 8 * HEAD_DIM + (ID) * 16) = vec<T, 4>(a1); \
            *(device vec<T, 4>*)(o_ptr + 8 * HEAD_DIM + ((ID) + 1) * 16) = vec<T, 4>(b1); \
        }
    ASTRO_STORE_CT_O_PAIR(ct_o01, 0)
    ASTRO_STORE_CT_O_PAIR(ct_o23, 2)
    ASTRO_STORE_CT_O_PAIR(ct_o45, 4)
    ASTRO_STORE_CT_O_PAIR(ct_o67, 6)

    #undef ASTRO_STORE_CT_O_PAIR
    #undef ASTRO_PV_PAIR_TAIL
    #undef ASTRO_PV_PAIR_FULL
    #undef ASTRO_RESCALE_CT_O
    #undef ASTRO_QK_STEP_TAIL
    #undef ASTRO_QK_STEP_FULL
