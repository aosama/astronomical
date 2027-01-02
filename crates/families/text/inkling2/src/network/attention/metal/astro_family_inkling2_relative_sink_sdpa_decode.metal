// Split-K cooperative fused relative-distance-bias + learnable-sink GQA flash
// SDPA for Inkling-2 decode (`Q = 1`) and DFlash2 verify (`Q = 2..16`).
//
// Eight simdgroups (256 threads) cooperate across keys `k = simd_id; k < K; k += 8`
// for each `(kv_head, q_idx)` while sharing every K/V vector across all 3 query
// heads in registers (`GQA = 3`, `D = 128`). Only `simd_id == 0` seeds the
// learnable attention sink so the sink enters the merged softmax exactly once.
// One threadgroup barrier merges the 8 partial online-softmax accumulators in
// ~4.1 KiB of threadgroup memory (one head at a time for peak occupancy).
//
// @input queries T
// @input keys T
// @input values T
// @input distance_bias T may-be-small
// @input sink_logits T may-be-small
// @input query_positions float may-be-small
// @input key_positions float may-be-small
// @input score_scale float scalar
// @input visible_window int32_t scalar
// @output attention_output T
// @template T typename
// @template D int
// @compile-with T=bfloat16_t D=128
// @compile-with T=float16_t D=128
// @contract inkling2 network::attention::relative_sink_sdpa_kernels::relative_sink_sdpa_kernels_tests
// @probe none, verified by GPU exactness contract against composed relative_scoring

    constexpr uint GQA = 3u;
    constexpr uint SPLIT_K = 8u;
    constexpr uint VEC_W = 4u;
    constexpr uint D_VECS = uint(D) / VEC_W;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint lane = thread_position_in_threadgroup.x;
    const uint simd_id = thread_position_in_threadgroup.y;
    const uint kv_head = threadgroup_position_in_grid.y;
    const uint q_idx = threadgroup_position_in_grid.z;

    const uint q_count = uint(queries_shape[2]);
    // Read active key count from `key_positions` while striding heads by the
    // backing KV slab capacity `keys_shape[2]` so whole-context growing slabs
    // pass directly as row-contiguous tensors with zero hidden MLX copies.
    const uint k_count = uint(key_positions_shape[0]);
    const uint k_capacity = uint(keys_shape[2]);
    const uint rel_extent = uint(distance_bias_shape[3]);
    const uint h_q = kv_head * GQA;
    const uint total_q_heads = uint(queries_shape[1]);

    const float q_pos = query_positions[q_idx];
    const float scale_log2e = score_scale * LOG2E;
    const float window_f = float(visible_window);
    const bool has_window = visible_window > 0;

    const size_t q0_base = ((size_t)(h_q + 0u) * (size_t)q_count + (size_t)q_idx) * (size_t)D + (size_t)(lane * VEC_W);
    const size_t q1_base = ((size_t)(h_q + 1u) * (size_t)q_count + (size_t)q_idx) * (size_t)D + (size_t)(lane * VEC_W);
    const size_t q2_base = ((size_t)(h_q + 2u) * (size_t)q_count + (size_t)q_idx) * (size_t)D + (size_t)(lane * VEC_W);

    const float4 q0 = float4(
        float(queries[q0_base + 0u]),
        float(queries[q0_base + 1u]),
        float(queries[q0_base + 2u]),
        float(queries[q0_base + 3u])
    ) * scale_log2e;
    const float4 q1 = float4(
        float(queries[q1_base + 0u]),
        float(queries[q1_base + 1u]),
        float(queries[q1_base + 2u]),
        float(queries[q1_base + 3u])
    ) * scale_log2e;
    const float4 q2 = float4(
        float(queries[q2_base + 0u]),
        float(queries[q2_base + 1u]),
        float(queries[q2_base + 2u]),
        float(queries[q2_base + 3u])
    ) * scale_log2e;

    const size_t sink_base = (size_t)q_idx * (size_t)total_q_heads + (size_t)h_q;
    float m0 = (simd_id == 0u) ? (float(sink_logits[sink_base + 0u]) * LOG2E) : -INFINITY;
    float m1 = (simd_id == 0u) ? (float(sink_logits[sink_base + 1u]) * LOG2E) : -INFINITY;
    float m2 = (simd_id == 0u) ? (float(sink_logits[sink_base + 2u]) * LOG2E) : -INFINITY;
    float l0 = (simd_id == 0u) ? 1.0f : 0.0f;
    float l1 = (simd_id == 0u) ? 1.0f : 0.0f;
    float l2 = (simd_id == 0u) ? 1.0f : 0.0f;
    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);
    float4 o2 = float4(0.0f);

    const size_t bias0_base = ((size_t)q_idx * (size_t)total_q_heads + (size_t)(h_q + 0u)) * (size_t)rel_extent;
    const size_t bias1_base = ((size_t)q_idx * (size_t)total_q_heads + (size_t)(h_q + 1u)) * (size_t)rel_extent;
    const size_t bias2_base = ((size_t)q_idx * (size_t)total_q_heads + (size_t)(h_q + 2u)) * (size_t)rel_extent;

    const device vec<T, VEC_W>* key_vec = reinterpret_cast<const device vec<T, VEC_W>*>(keys);
    const device vec<T, VEC_W>* val_vec = reinterpret_cast<const device vec<T, VEC_W>*>(values);
    const size_t kv_base = (size_t)kv_head * (size_t)k_capacity * (size_t)D_VECS + (size_t)lane;

    for (uint k = simd_id; k < k_count; k += SPLIT_K) {
        const float dist = q_pos - key_positions[k];
        if (dist < 0.0f) {
            continue;
        }
        if (has_window && dist >= window_f) {
            continue;
        }
        const size_t kv_offset = kv_base + (size_t)k * (size_t)D_VECS;
        const vec<T, VEC_W> k_raw = key_vec[kv_offset];
        const float4 kv = float4(float(k_raw[0]), float(k_raw[1]), float(k_raw[2]), float(k_raw[3]));

        float s0 = simd_sum(dot(q0, kv));
        float s1 = simd_sum(dot(q1, kv));
        float s2 = simd_sum(dot(q2, kv));

        const uint d_u = uint(dist);
        if (d_u < rel_extent) {
            s0 += float(distance_bias[bias0_base + (size_t)d_u]) * LOG2E;
            s1 += float(distance_bias[bias1_base + (size_t)d_u]) * LOG2E;
            s2 += float(distance_bias[bias2_base + (size_t)d_u]) * LOG2E;
        }

        const vec<T, VEC_W> v_raw = val_vec[kv_offset];
        const float4 vv = float4(float(v_raw[0]), float(v_raw[1]), float(v_raw[2]), float(v_raw[3]));

        const float m0_new = max(m0, s0);
        const float a0 = (m0 == -INFINITY) ? 0.0f : metal::exp2(m0 - m0_new);
        const float p0 = metal::exp2(s0 - m0_new);
        o0 = fma(o0, float4(a0), vv * p0);
        l0 = fma(l0, a0, p0);
        m0 = m0_new;

        const float m1_new = max(m1, s1);
        const float a1 = (m1 == -INFINITY) ? 0.0f : metal::exp2(m1 - m1_new);
        const float p1 = metal::exp2(s1 - m1_new);
        o1 = fma(o1, float4(a1), vv * p1);
        l1 = fma(l1, a1, p1);
        m1 = m1_new;

        const float m2_new = max(m2, s2);
        const float a2 = (m2 == -INFINITY) ? 0.0f : metal::exp2(m2 - m2_new);
        const float p2 = metal::exp2(s2 - m2_new);
        o2 = fma(o2, float4(a2), vv * p2);
        l2 = fma(l2, a2, p2);
        m2 = m2_new;
    }

    // Merge the 8 split-K partial accumulators one head at a time in 4.1 KiB
    // of threadgroup memory so occupancy stays high.
    threadgroup float tg_m[SPLIT_K];
    threadgroup float tg_l[SPLIT_K];
    threadgroup float4 tg_o[SPLIT_K][32];

    for (uint head_offset = 0u; head_offset < GQA; ++head_offset) {
        const float cur_m = (head_offset == 0u) ? m0 : ((head_offset == 1u) ? m1 : m2);
        const float cur_l = (head_offset == 0u) ? l0 : ((head_offset == 1u) ? l1 : l2);
        const float4 cur_o = (head_offset == 0u) ? o0 : ((head_offset == 1u) ? o1 : o2);
        if (lane == 0u) {
            tg_m[simd_id] = cur_m;
            tg_l[simd_id] = cur_l;
        }
        tg_o[simd_id][lane] = cur_o;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            float m_all = tg_m[0];
            #pragma unroll
            for (uint s = 1u; s < SPLIT_K; ++s) {
                m_all = max(m_all, tg_m[s]);
            }
            float l_all = 0.0f;
            float4 o_all = float4(0.0f);
            #pragma unroll
            for (uint s = 0u; s < SPLIT_K; ++s) {
                const float ms = tg_m[s];
                if (ms > -INFINITY) {
                    const float w = metal::exp2(ms - m_all);
                    l_all = fma(tg_l[s], w, l_all);
                    o_all = fma(tg_o[s][lane], float4(w), o_all);
                }
            }
            const float4 final_v = o_all * (1.0f / l_all);
            const size_t out_base =
                ((size_t)q_idx * (size_t)total_q_heads + (size_t)(h_q + head_offset)) * (size_t)D
                + (size_t)(lane * VEC_W);
            attention_output[out_base + 0u] = T(final_v.x);
            attention_output[out_base + 1u] = T(final_v.y);
            attention_output[out_base + 2u] = T(final_v.z);
            attention_output[out_base + 3u] = T(final_v.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
