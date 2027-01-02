// Single-launch, zero-SRAM fused relative-distance-bias + learnable-sink GQA
// flash SDPA for Inkling-2 prompt prefill (`Q > 16`, `D = 128`, `GQA_RATIO = 3`).
//
// Why this exists: Inkling-2's composed attention (`relative_scoring.rs`)
// materializes `[1, 24, Q, K]` float32 scores, distance-bias gathers, causal /
// sliding masks, and concatenated sink logits (~24 ms/layer, 57% of a T=1024
// prefill layer in `mlx-performance-profiler`). Online softmax initialized at
// `(m = sink_logit * LOG2E, l = 1.0)` with per-key distance-bias lookup eliminates
// all intermediate score buffers, sink concatenation, and output transposes.
//
// Each simdgroup serves all 3 query heads sharing one KV head for one query in
// explicit `float4` registers (0 B `alloca`, 0 B threadgroup SRAM, 0 barriers),
// while 4 simdgroups per threadgroup walk keys in lockstep for L1 K/V reuse.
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
// @input is_monotonic_causal int32_t scalar
// @output attention_output T
// @template T typename
// @template D int
// @compile-with T=bfloat16_t D=128
// @compile-with T=float16_t D=128
// @contract inkling2 network::attention::relative_sink_sdpa_kernels::relative_sink_sdpa_kernels_tests
// @probe none, verified by GPU exactness contract against composed relative_scoring

    constexpr uint GQA = 3u;
    constexpr uint VEC_W = 4u;
    constexpr uint D_VECS = uint(D) / VEC_W;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint lane = thread_position_in_threadgroup.x;
    const uint simd_in_tg = thread_position_in_threadgroup.y;
    const uint q_idx = threadgroup_position_in_grid.z * 4u + simd_in_tg;
    const uint kv_head = threadgroup_position_in_grid.y;

    const uint q_count = uint(queries_shape[2]);
    if (q_idx >= q_count) {
        return;
    }
    const uint k_count = uint(key_positions_shape[0]);
    const uint k_capacity = uint(keys_shape[2]);
    const uint rel_extent = uint(distance_bias_shape[3]);
    const uint h_q = kv_head * GQA;
    const uint total_q_heads = uint(queries_shape[1]);

    const float q_pos = query_positions[q_idx];
    const float scale_log2e = score_scale * LOG2E;
    const float window_f = float(visible_window);
    const bool has_window = visible_window > 0;
    const bool monotonic = is_monotonic_causal != 0;

    // Load all 3 query heads sharing `kv_head` into explicit scalar float4
    // registers (zero `alloca`).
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

    // Initialize online softmax with the learnable attention sink (contributes
    // `exp(sink)` to denominator and `0` to value sum).
    const size_t sink_base = (size_t)q_idx * (size_t)total_q_heads + (size_t)h_q;
    float m0 = float(sink_logits[sink_base + 0u]) * LOG2E;
    float m1 = float(sink_logits[sink_base + 1u]) * LOG2E;
    float m2 = float(sink_logits[sink_base + 2u]) * LOG2E;
    float l0 = 1.0f;
    float l1 = 1.0f;
    float l2 = 1.0f;
    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);
    float4 o2 = float4(0.0f);

    const size_t bias0_base = ((size_t)q_idx * (size_t)total_q_heads + (size_t)(h_q + 0u)) * (size_t)rel_extent;
    const size_t bias1_base = ((size_t)q_idx * (size_t)total_q_heads + (size_t)(h_q + 1u)) * (size_t)rel_extent;
    const size_t bias2_base = ((size_t)q_idx * (size_t)total_q_heads + (size_t)(h_q + 2u)) * (size_t)rel_extent;

    const device vec<T, VEC_W>* key_vec = reinterpret_cast<const device vec<T, VEC_W>*>(keys);
    const device vec<T, VEC_W>* val_vec = reinterpret_cast<const device vec<T, VEC_W>*>(values);
    const size_t kv_base = (size_t)kv_head * (size_t)k_capacity * (size_t)D_VECS + (size_t)lane;

    for (uint k = 0u; k < k_count; ++k) {
        const float dist = q_pos - key_positions[k];
        if (dist < 0.0f) {
            if (monotonic) {
                break;
            }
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
        const float a0 = metal::exp2(m0 - m0_new);
        const float p0 = metal::exp2(s0 - m0_new);
        o0 = fma(o0, float4(a0), vv * p0);
        l0 = fma(l0, a0, p0);
        m0 = m0_new;

        const float m1_new = max(m1, s1);
        const float a1 = metal::exp2(m1 - m1_new);
        const float p1 = metal::exp2(s1 - m1_new);
        o1 = fma(o1, float4(a1), vv * p1);
        l1 = fma(l1, a1, p1);
        m1 = m1_new;

        const float m2_new = max(m2, s2);
        const float a2 = metal::exp2(m2 - m2_new);
        const float p2 = metal::exp2(s2 - m2_new);
        o2 = fma(o2, float4(a2), vv * p2);
        l2 = fma(l2, a2, p2);
        m2 = m2_new;
    }

    const float4 res0 = o0 * (1.0f / l0);
    const float4 res1 = o1 * (1.0f / l1);
    const float4 res2 = o2 * (1.0f / l2);

    // Output layout is `[1, Q, H_q, D]`, eliminating post-attention transpose.
    const size_t out0_base = ((size_t)q_idx * (size_t)total_q_heads + (size_t)(h_q + 0u)) * (size_t)D + (size_t)(lane * VEC_W);
    const size_t out1_base = ((size_t)q_idx * (size_t)total_q_heads + (size_t)(h_q + 1u)) * (size_t)D + (size_t)(lane * VEC_W);
    const size_t out2_base = ((size_t)q_idx * (size_t)total_q_heads + (size_t)(h_q + 2u)) * (size_t)D + (size_t)(lane * VEC_W);

    attention_output[out0_base + 0u] = T(res0.x);
    attention_output[out0_base + 1u] = T(res0.y);
    attention_output[out0_base + 2u] = T(res0.z);
    attention_output[out0_base + 3u] = T(res0.w);

    attention_output[out1_base + 0u] = T(res1.x);
    attention_output[out1_base + 1u] = T(res1.y);
    attention_output[out1_base + 2u] = T(res1.z);
    attention_output[out1_base + 3u] = T(res1.w);

    attention_output[out2_base + 0u] = T(res2.x);
    attention_output[out2_base + 1u] = T(res2.y);
    attention_output[out2_base + 2u] = T(res2.z);
    attention_output[out2_base + 3u] = T(res2.w);
