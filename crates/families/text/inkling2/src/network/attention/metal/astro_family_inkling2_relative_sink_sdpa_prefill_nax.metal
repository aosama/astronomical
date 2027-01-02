// High-throughput M5 NAX fused relative-distance-bias + learnable-sink GQA
// prefill SDPA for Inkling-2 (`head_dim = 128`, `GQA = 3`, `BK = 32`).
//
// Because `head_dim = 128` fits in a single simdgroup's cooperative tensors
// (`ct_q0..ct_q7` and `ct_o01..ct_o67`), each threadgroup packs all 3 GQA
// query heads of one KV head (`WM = 3`, 96 threads) with **0 B threadgroup
// SRAM** and **0 threadgroup barriers**, sharing L1 K/V cache lines 3x across
// sibling heads while running both `Q @ K^T` and `P @ V` on Metal 4 NAX tensor
// units.
//
// The learnable attention sink is folded into online softmax at zero cost by
// initializing `max = sink_logit * LOG2_OF_E` and `sum = 0.25f` per row lane
// (so the deferred 4-lane end-of-loop sum reduction yields `1.0f` for the sink
// denominator while contributing `0` to `O`).
//
// @header astro_primitive_matrix_unit_tensor_ops.h
// @input queries T
// @input keys T
// @input values T
// @input distance_bias T may-be-small
// @input sink_logits T may-be-small
// @input query_positions float may-be-small
// @input key_positions float may-be-small
// @input score_scale float scalar
// @input visible_window int32_t scalar
// @input is_monotonic_causal int32_t scalar
// @output attention_output T
// @template T typename
// @compile-with T=bfloat16_t
// @compile-with T=float16_t
// @contract inkling2 network::attention::relative_sink_sdpa_kernels::relative_sink_sdpa_kernels_tests
// @probe inkling2::network::attention::relative_sink_sdpa_kernels::prove_nax_prefill_kernel

    constexpr int HEAD_DIM = 128;
    constexpr int GQA_RATIO = 3;
    constexpr int BK = 32;
    constexpr float LOG2_OF_E = 1.4426950408889634f;

    const ushort lane = thread_index_in_simdgroup;
    const ushort sg = simdgroup_index_in_threadgroup;
    const int kv_head = int(threadgroup_position_in_grid.y);
    const int q_tile = int(threadgroup_position_in_grid.z);
    const int q_head = kv_head * GQA_RATIO + int(sg);
    const int q_row_base = q_tile * 16;

    const int query_heads = queries_shape[1];
    const int query_len = queries_shape[2];
    const int active_keys = key_positions_shape[0];
    const int key_capacity = keys_shape[2];
    const int rel_extent = distance_bias_shape[3];

    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;

    const size_t q_head_offset = (size_t)q_head * (size_t)query_len * (size_t)HEAD_DIM;
    const size_t kv_head_offset = (size_t)kv_head * (size_t)key_capacity * (size_t)HEAD_DIM;
    const device T* q_ptr = queries + q_head_offset + (size_t)q_row_base * HEAD_DIM;
    const device T* k_base_ptr = keys + kv_head_offset;
    const device T* v_base_ptr = values + kv_head_offset;

    const float log2_scale = score_scale * LOG2_OF_E;
    const float window_f = float(visible_window);
    const bool has_window = visible_window > 0;
    const bool monotonic = is_monotonic_causal != 0;

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    const int q_lim = query_len - q_row_base;
    const bool q_full = (q_lim >= 16);
    #define ASTRO_INK_LOAD_CT_Q(QVAR, ID) \
        auto QVAR = qk_op.template get_left_input_cooperative_tensor<T, T, float>(); \
        { \
            const device T* src = q_ptr + (ID) * 16 + int(fm) * HEAD_DIM + int(fn); \
            const vec<T, 4> r0 = (q_full || int(fm) < q_lim) ? *(const device vec<T, 4>*)(src) : vec<T, 4>(0); \
            const vec<T, 4> r1 = (q_full || int(fm) + 8 < q_lim) ? *(const device vec<T, 4>*)(src + 8 * HEAD_DIM) : vec<T, 4>(0); \
            QVAR[0] = r0[0]; QVAR[1] = r0[1]; QVAR[2] = r0[2]; QVAR[3] = r0[3]; \
            QVAR[4] = r1[0]; QVAR[5] = r1[1]; QVAR[6] = r1[2]; QVAR[7] = r1[3]; \
        }
    ASTRO_INK_LOAD_CT_Q(ct_q0, 0) ASTRO_INK_LOAD_CT_Q(ct_q1, 1)
    ASTRO_INK_LOAD_CT_Q(ct_q2, 2) ASTRO_INK_LOAD_CT_Q(ct_q3, 3)
    ASTRO_INK_LOAD_CT_Q(ct_q4, 4) ASTRO_INK_LOAD_CT_Q(ct_q5, 5)
    ASTRO_INK_LOAD_CT_Q(ct_q6, 6) ASTRO_INK_LOAD_CT_Q(ct_q7, 7)
    #undef ASTRO_INK_LOAD_CT_Q

    #define ASTRO_INK_INIT_CT_O(OVAR) \
        auto OVAR = pv_op.template get_destination_cooperative_tensor< \
            decltype(pv_op.template get_left_input_cooperative_tensor<T, T, float>()), \
            decltype(pv_op.template get_right_input_cooperative_tensor<T, T, float>()), \
            float>(); \
        for (int e = 0; e < 16; ++e) OVAR[e] = 0.0f;
    ASTRO_INK_INIT_CT_O(ct_o01)
    ASTRO_INK_INIT_CT_O(ct_o23)
    ASTRO_INK_INIT_CT_O(ct_o45)
    ASTRO_INK_INIT_CT_O(ct_o67)
    #undef ASTRO_INK_INIT_CT_O

    #define ASTRO_INK_QK_STEP(QVAR, ID) \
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

    #define ASTRO_INK_RESCALE_CT_O(OVAR) \
        OVAR[0] *= rescale_0; OVAR[1] *= rescale_0; OVAR[2] *= rescale_0; OVAR[3] *= rescale_0; \
        OVAR[4] *= rescale_1; OVAR[5] *= rescale_1; OVAR[6] *= rescale_1; OVAR[7] *= rescale_1; \
        OVAR[8] *= rescale_0; OVAR[9] *= rescale_0; OVAR[10] *= rescale_0; OVAR[11] *= rescale_0; \
        OVAR[12] *= rescale_1; OVAR[13] *= rescale_1; OVAR[14] *= rescale_1; OVAR[15] *= rescale_1;

    #define ASTRO_INK_PV_PAIR(OVAR, ID) \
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

    const int row0 = q_row_base + int(fm);
    const int row1 = row0 + 8;
    const bool r0_valid = row0 < query_len;
    const bool r1_valid = row1 < query_len;
    const float q_pos0 = r0_valid ? query_positions[row0] : -1.0f;
    const float q_pos1 = r1_valid ? query_positions[row1] : -1.0f;
    const int last_tile_row = min(query_len - 1, q_row_base + 15);
    const float max_q_pos_tile = query_positions[last_tile_row];

    const size_t bias0_base = r0_valid
        ? (((size_t)row0 * (size_t)query_heads + (size_t)q_head) * (size_t)rel_extent)
        : 0u;
    const size_t bias1_base = r1_valid
        ? (((size_t)row1 * (size_t)query_heads + (size_t)q_head) * (size_t)rel_extent)
        : 0u;

    // Initialize online softmax with the learnable attention sink. Each row's
    // `sum` is distributed across 4 lanes and reduced once after the KV loop,
    // so seeding `0.25f` per lane adds `4 * 0.25f = 1.0f` for the sink.
    float max_0 = r0_valid
        ? (float(sink_logits[(size_t)row0 * (size_t)query_heads + (size_t)q_head]) * LOG2_OF_E)
        : -INFINITY;
    float max_1 = r1_valid
        ? (float(sink_logits[(size_t)row1 * (size_t)query_heads + (size_t)q_head]) * LOG2_OF_E)
        : -INFINITY;
    float sum_0 = r0_valid ? 0.25f : 0.0f;
    float sum_1 = r1_valid ? 0.25f : 0.0f;

    const int k_loop_end = monotonic
        ? min(active_keys, int(max_q_pos_tile) + 1)
        : active_keys;

    for (int tile_start = 0; tile_start < k_loop_end; tile_start += BK) {
        const int k_rem = active_keys - tile_start;
        const bool k_full = (k_rem >= BK);
        auto ct_s = qk_op.template get_destination_cooperative_tensor<
            decltype(qk_op.template get_left_input_cooperative_tensor<T, T, float>()),
            decltype(qk_op.template get_right_input_cooperative_tensor<T, T, float>()),
            float>();
        for (int e = 0; e < 16; ++e) ct_s[e] = 0.0f;

        const device T* k_tile_ptr = k_base_ptr + (size_t)tile_start * HEAD_DIM + int(fm) * HEAD_DIM + int(fn);
        ASTRO_INK_QK_STEP(ct_q0, 0) ASTRO_INK_QK_STEP(ct_q1, 1)
        ASTRO_INK_QK_STEP(ct_q2, 2) ASTRO_INK_QK_STEP(ct_q3, 3)
        ASTRO_INK_QK_STEP(ct_q4, 4) ASTRO_INK_QK_STEP(ct_q5, 5)
        ASTRO_INK_QK_STEP(ct_q6, 6) ASTRO_INK_QK_STEP(ct_q7, 7)

        float4 s0_lo = float4(ct_s[0], ct_s[1], ct_s[2], ct_s[3]) * log2_scale;
        float4 s0_hi = float4(ct_s[4], ct_s[5], ct_s[6], ct_s[7]) * log2_scale;
        float4 s1_lo = float4(ct_s[8], ct_s[9], ct_s[10], ct_s[11]) * log2_scale;
        float4 s1_hi = float4(ct_s[12], ct_s[13], ct_s[14], ct_s[15]) * log2_scale;

        for (int e = 0; e < 4; ++e) {
            const int c0 = tile_start + int(fn) + e;
            const int c1 = c0 + 16;
            if (c0 < active_keys) {
                const float kp0 = key_positions[c0];
                const float d00 = q_pos0 - kp0;
                if (r0_valid && d00 >= 0.0f && (!has_window || d00 < window_f)) {
                    const int di = int(d00);
                    if (di < rel_extent) {
                        s0_lo[e] += float(distance_bias[bias0_base + (size_t)di]) * LOG2_OF_E;
                    }
                } else {
                    s0_lo[e] = -INFINITY;
                }
                const float d10 = q_pos1 - kp0;
                if (r1_valid && d10 >= 0.0f && (!has_window || d10 < window_f)) {
                    const int di = int(d10);
                    if (di < rel_extent) {
                        s0_hi[e] += float(distance_bias[bias1_base + (size_t)di]) * LOG2_OF_E;
                    }
                } else {
                    s0_hi[e] = -INFINITY;
                }
            } else {
                s0_lo[e] = -INFINITY;
                s0_hi[e] = -INFINITY;
            }
            if (c1 < active_keys) {
                const float kp1 = key_positions[c1];
                const float d01 = q_pos0 - kp1;
                if (r0_valid && d01 >= 0.0f && (!has_window || d01 < window_f)) {
                    const int di = int(d01);
                    if (di < rel_extent) {
                        s1_lo[e] += float(distance_bias[bias0_base + (size_t)di]) * LOG2_OF_E;
                    }
                } else {
                    s1_lo[e] = -INFINITY;
                }
                const float d11 = q_pos1 - kp1;
                if (r1_valid && d11 >= 0.0f && (!has_window || d11 < window_f)) {
                    const int di = int(d11);
                    if (di < rel_extent) {
                        s1_hi[e] += float(distance_bias[bias1_base + (size_t)di]) * LOG2_OF_E;
                    }
                } else {
                    s1_hi[e] = -INFINITY;
                }
            } else {
                s1_lo[e] = -INFINITY;
                s1_hi[e] = -INFINITY;
            }
        }

        const float4 m0v = max(s0_lo, s1_lo);
        const float4 m1v = max(s0_hi, s1_hi);
        float tile_max_0 = max(max(m0v.x, m0v.y), max(m0v.z, m0v.w));
        float tile_max_1 = max(max(m1v.x, m1v.y), max(m1v.z, m1v.w));
        tile_max_0 = max(tile_max_0, simd_shuffle_xor(tile_max_0, 1));
        tile_max_0 = max(tile_max_0, simd_shuffle_xor(tile_max_0, 8));
        tile_max_1 = max(tile_max_1, simd_shuffle_xor(tile_max_1, 1));
        tile_max_1 = max(tile_max_1, simd_shuffle_xor(tile_max_1, 8));

        if (!simd_any((tile_max_0 > -INFINITY) || (tile_max_1 > -INFINITY))) {
            continue;
        }

        const float next_max_0 = max(max_0, tile_max_0);
        const float next_max_1 = max(max_1, tile_max_1);
        const bool need_rescale = simd_any((next_max_0 > max_0) || (next_max_1 > max_1));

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

        if (need_rescale) {
            const float rescale_0 = (tile_max_0 == -INFINITY) ? 1.0f : fast::exp2(max_0 - next_max_0);
            const float rescale_1 = (tile_max_1 == -INFINITY) ? 1.0f : fast::exp2(max_1 - next_max_1);
            if (tile_max_0 != -INFINITY) {
                sum_0 = sum_0 * rescale_0 + tile_sum_0;
                max_0 = next_max_0;
            }
            if (tile_max_1 != -INFINITY) {
                sum_1 = sum_1 * rescale_1 + tile_sum_1;
                max_1 = next_max_1;
            }
            ASTRO_INK_RESCALE_CT_O(ct_o01)
            ASTRO_INK_RESCALE_CT_O(ct_o23)
            ASTRO_INK_RESCALE_CT_O(ct_o45)
            ASTRO_INK_RESCALE_CT_O(ct_o67)
        } else {
            sum_0 += tile_sum_0;
            sum_1 += tile_sum_1;
        }

        const device T* v_tile_ptr = v_base_ptr + (size_t)tile_start * HEAD_DIM + int(fm) * HEAD_DIM + int(fn);
        ASTRO_INK_PV_PAIR(ct_o01, 0)
        ASTRO_INK_PV_PAIR(ct_o23, 2)
        ASTRO_INK_PV_PAIR(ct_o45, 4)
        ASTRO_INK_PV_PAIR(ct_o67, 6)
    }

    sum_0 += simd_shuffle_xor(sum_0, 1);
    sum_0 += simd_shuffle_xor(sum_0, 8);
    sum_1 += simd_shuffle_xor(sum_1, 1);
    sum_1 += simd_shuffle_xor(sum_1, 8);

    const float inv_0 = (sum_0 > 0.0f) ? (1.0f / sum_0) : 0.0f;
    const float inv_1 = (sum_1 > 0.0f) ? (1.0f / sum_1) : 0.0f;

    // Write directly in `[1, Q, H_q, 128]` output layout.
    const size_t out_row_stride = (size_t)query_heads * (size_t)HEAD_DIM;
    device T* out0 = attention_output + (size_t)row0 * out_row_stride + (size_t)q_head * (size_t)HEAD_DIM + int(fn);
    device T* out1 = attention_output + (size_t)row1 * out_row_stride + (size_t)q_head * (size_t)HEAD_DIM + int(fn);
    #define ASTRO_INK_STORE_CT_O(OVAR, ID) \
        if (r0_valid) { \
            const float4 a0 = float4(OVAR[0], OVAR[1], OVAR[2], OVAR[3]) * inv_0; \
            const float4 b0 = float4(OVAR[8], OVAR[9], OVAR[10], OVAR[11]) * inv_0; \
            *(device vec<T, 4>*)(out0 + (ID) * 16) = vec<T, 4>(a0); \
            *(device vec<T, 4>*)(out0 + ((ID) + 1) * 16) = vec<T, 4>(b0); \
        } \
        if (r1_valid) { \
            const float4 a1 = float4(OVAR[4], OVAR[5], OVAR[6], OVAR[7]) * inv_1; \
            const float4 b1 = float4(OVAR[12], OVAR[13], OVAR[14], OVAR[15]) * inv_1; \
            *(device vec<T, 4>*)(out1 + (ID) * 16) = vec<T, 4>(a1); \
            *(device vec<T, 4>*)(out1 + ((ID) + 1) * 16) = vec<T, 4>(b1); \
        }
    ASTRO_INK_STORE_CT_O(ct_o01, 0)
    ASTRO_INK_STORE_CT_O(ct_o23, 2)
    ASTRO_INK_STORE_CT_O(ct_o45, 4)
    ASTRO_INK_STORE_CT_O(ct_o67, 6)

    #undef ASTRO_INK_STORE_CT_O
    #undef ASTRO_INK_PV_PAIR
    #undef ASTRO_INK_RESCALE_CT_O
    #undef ASTRO_INK_QK_STEP
