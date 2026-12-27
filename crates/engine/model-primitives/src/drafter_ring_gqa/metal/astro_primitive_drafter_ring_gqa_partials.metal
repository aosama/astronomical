// Pass 1 of fused circular ring-buffer 8:1 GQA sliding-window Flash attention
// for DFlash2 speculative drafters (#3576, H_q / H_kv = 8, D = 256).
//
// Zero threadgroup SRAM, zero barriers, zero stack allocas, and zero DRAM mask
// buffer reads: each 32-lane simdgroup owns 4 of the 8 GQA query heads for one
// block query row (`half_gqa in {0, 1}`), sharing every ring and block K/V
// vector load across 4 query heads in registers via 10-shuffle butterfly dots.
// Enforces exact DFlash2 sliding-window (`cap + 1`), `trained_block_rows`, and
// optional causal block visibility directly through loop bounds.
//
// @input block_queries InT
// @input ring_keys InT
// @input ring_values InT
// @input block_keys InT
// @input block_values InT
// @input meta_ints int32_t always-small
// @input logit_scale float scalar
// @output out_partials float
// @output max_partials float
// @output sum_partials float
// @template InT typename
// @template SPLITS int
// @compile-with InT=bfloat16_t SPLITS=8
// @compile-with InT=float16_t SPLITS=8
// @contract model_primitives::drafter_ring_gqa::drafter_ring_gqa_tests
// @probe none, verified against composed masked SDPA across warmup and wrap-around

    const uint lane = thread_position_in_threadgroup.x;
    const uint split_idx = threadgroup_position_in_grid.x;
    const uint kv_head = threadgroup_position_in_grid.y;
    const uint q_and_half = threadgroup_position_in_grid.z;
    const uint q_row = q_and_half >> 1u;
    const uint half_gqa = q_and_half & 1u;

    const uint q_heads = uint(block_queries_shape[1]);
    const uint q_rows = uint(block_queries_shape[2]);
    const uint cap = uint(ring_keys_shape[2]);
    const uint block_kv_stride_rows = uint(block_keys_shape[2]);
    if (q_row >= q_rows) {
        return;
    }

    const uint filled = uint(meta_ints[0]);
    const uint write_cursor = uint(meta_ints[1]);
    const uint block_row_offset = uint(meta_ints[2]);
    const bool block_is_causal = (meta_ints[3] != 0);
    const int trained_block_rows = meta_ints[4];

    const uint q_head_base = kv_head * 8u + half_gqa * 4u;
    const uint col_lo = lane * 4u;
    const uint col_hi = 128u + lane * 4u;
    const ulong q_row_stride = ulong(q_rows) * 256ul;
    const ulong q_base_0 = (ulong(q_head_base + 0u) * ulong(q_rows) + ulong(q_row)) * 256ul;

    const float4 q0_lo = float4(*(const device vec<InT, 4>*)(block_queries + q_base_0 + 0ul * q_row_stride + col_lo));
    const float4 q0_hi = float4(*(const device vec<InT, 4>*)(block_queries + q_base_0 + 0ul * q_row_stride + col_hi));
    const float4 q1_lo = float4(*(const device vec<InT, 4>*)(block_queries + q_base_0 + 1ul * q_row_stride + col_lo));
    const float4 q1_hi = float4(*(const device vec<InT, 4>*)(block_queries + q_base_0 + 1ul * q_row_stride + col_hi));
    const float4 q2_lo = float4(*(const device vec<InT, 4>*)(block_queries + q_base_0 + 2ul * q_row_stride + col_lo));
    const float4 q2_hi = float4(*(const device vec<InT, 4>*)(block_queries + q_base_0 + 2ul * q_row_stride + col_hi));
    const float4 q3_lo = float4(*(const device vec<InT, 4>*)(block_queries + q_base_0 + 3ul * q_row_stride + col_lo));
    const float4 q3_hi = float4(*(const device vec<InT, 4>*)(block_queries + q_base_0 + 3ul * q_row_stride + col_hi));

    float4 o0_lo = 0.0f, o0_hi = 0.0f;
    float4 o1_lo = 0.0f, o1_hi = 0.0f;
    float4 o2_lo = 0.0f, o2_hi = 0.0f;
    float4 o3_lo = 0.0f, o3_hi = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
    float z0 = 0.0f, z1 = 0.0f, z2 = 0.0f, z3 = 0.0f;

    const int raw_first_ctx = int(filled) + int(q_row) - int(cap);
    const uint first_ctx = (raw_first_ctx <= 0)
        ? 0u
        : ((uint(raw_first_ctx) > filled) ? filled : uint(raw_first_ctx));
    const uint block_cap = (int(q_row) < trained_block_rows)
        ? metal::min(q_rows, uint(trained_block_rows))
        : q_rows;
    const uint visible_block_cols = block_is_causal
        ? metal::min(q_row + 1u, block_cap)
        : block_cap;

    const uint valid_kv_span = (filled - first_ctx) + visible_block_cols;
    const uint per_split = (valid_kv_span + uint(SPLITS) - 1u) / uint(SPLITS);
    const uint local_start = split_idx * per_split;
    const uint local_end = metal::min(local_start + per_split, valid_kv_span);

    const ulong ring_head_base = ulong(kv_head) * ulong(cap) * 256ul;
    const ulong block_head_base = ulong(kv_head) * ulong(block_kv_stride_rows) * 256ul;

    for (uint local_pos = local_start; local_pos < local_end; ++local_pos) {
        const uint kv_pos = first_ctx + local_pos;
        const device InT* k_ptr = nullptr;
        const device InT* v_ptr = nullptr;
        if (kv_pos < filled) {
            uint slot = (filled < cap) ? kv_pos : (write_cursor + kv_pos);
            if (slot >= cap) {
                slot -= cap;
            }
            const ulong ring_off = ring_head_base + ulong(slot) * 256ul;
            k_ptr = ring_keys + ring_off;
            v_ptr = ring_values + ring_off;
        } else {
            const uint blk_row = block_row_offset + (kv_pos - filled);
            const ulong blk_off = block_head_base + ulong(blk_row) * 256ul;
            k_ptr = block_keys + blk_off;
            v_ptr = block_values + blk_off;
        }

        const float4 k_lo = float4(*(const device vec<InT, 4>*)(k_ptr + col_lo));
        const float4 k_hi = float4(*(const device vec<InT, 4>*)(k_ptr + col_hi));

        const float d0 = metal::dot(q0_lo, k_lo) + metal::dot(q0_hi, k_hi);
        const float d1 = metal::dot(q1_lo, k_lo) + metal::dot(q1_hi, k_hi);
        const float d2 = metal::dot(q2_lo, k_lo) + metal::dot(q2_hi, k_hi);
        const float d3 = metal::dot(q3_lo, k_lo) + metal::dot(q3_hi, k_hi);

        const bool hi16 = (lane & 16u) != 0u;
        const bool hi8 = (lane & 8u) != 0u;
        float p0 = hi16 ? d2 : d0;
        float p1 = hi16 ? d3 : d1;
        p0 += metal::simd_shuffle_xor(hi16 ? d0 : d2, 16u);
        p1 += metal::simd_shuffle_xor(hi16 ? d1 : d3, 16u);
        float ph = hi8 ? p1 : p0;
        ph += metal::simd_shuffle_xor(hi8 ? p0 : p1, 8u);
        ph += metal::simd_shuffle_xor(ph, 4u);
        ph += metal::simd_shuffle_xor(ph, 2u);
        ph += metal::simd_shuffle_xor(ph, 1u);
        const float scaled_ph = ph * logit_scale;

        const float sc0 = metal::simd_shuffle(scaled_ph, 0u);
        const float sc1 = metal::simd_shuffle(scaled_ph, 8u);
        const float sc2 = metal::simd_shuffle(scaled_ph, 16u);
        const float sc3 = metal::simd_shuffle(scaled_ph, 24u);

        const float4 v_lo = float4(*(const device vec<InT, 4>*)(v_ptr + col_lo));
        const float4 v_hi = float4(*(const device vec<InT, 4>*)(v_ptr + col_hi));

        const float nm0 = metal::max(m0, sc0);
        const float a0 = (m0 == -INFINITY) ? 0.0f : metal::exp(m0 - nm0);
        const float w0 = metal::exp(sc0 - nm0);
        z0 = metal::fma(z0, a0, w0);
        m0 = nm0;
        o0_lo = metal::fma(v_lo, float4(w0), o0_lo * a0);
        o0_hi = metal::fma(v_hi, float4(w0), o0_hi * a0);

        const float nm1 = metal::max(m1, sc1);
        const float a1 = (m1 == -INFINITY) ? 0.0f : metal::exp(m1 - nm1);
        const float w1 = metal::exp(sc1 - nm1);
        z1 = metal::fma(z1, a1, w1);
        m1 = nm1;
        o1_lo = metal::fma(v_lo, float4(w1), o1_lo * a1);
        o1_hi = metal::fma(v_hi, float4(w1), o1_hi * a1);

        const float nm2 = metal::max(m2, sc2);
        const float a2 = (m2 == -INFINITY) ? 0.0f : metal::exp(m2 - nm2);
        const float w2 = metal::exp(sc2 - nm2);
        z2 = metal::fma(z2, a2, w2);
        m2 = nm2;
        o2_lo = metal::fma(v_lo, float4(w2), o2_lo * a2);
        o2_hi = metal::fma(v_hi, float4(w2), o2_hi * a2);

        const float nm3 = metal::max(m3, sc3);
        const float a3 = (m3 == -INFINITY) ? 0.0f : metal::exp(m3 - nm3);
        const float w3 = metal::exp(sc3 - nm3);
        z3 = metal::fma(z3, a3, w3);
        m3 = nm3;
        o3_lo = metal::fma(v_lo, float4(w3), o3_lo * a3);
        o3_hi = metal::fma(v_hi, float4(w3), o3_hi * a3);
    }

    const ulong split_head_base =
        (ulong(split_idx) * ulong(q_heads) + ulong(q_head_base)) * ulong(q_rows) + ulong(q_row);
    const ulong partial_row_stride = ulong(q_rows);
    *(device float4*)(out_partials + (split_head_base + 0ul * partial_row_stride) * 256ul + col_lo) = o0_lo;
    *(device float4*)(out_partials + (split_head_base + 0ul * partial_row_stride) * 256ul + col_hi) = o0_hi;
    *(device float4*)(out_partials + (split_head_base + 1ul * partial_row_stride) * 256ul + col_lo) = o1_lo;
    *(device float4*)(out_partials + (split_head_base + 1ul * partial_row_stride) * 256ul + col_hi) = o1_hi;
    *(device float4*)(out_partials + (split_head_base + 2ul * partial_row_stride) * 256ul + col_lo) = o2_lo;
    *(device float4*)(out_partials + (split_head_base + 2ul * partial_row_stride) * 256ul + col_hi) = o2_hi;
    *(device float4*)(out_partials + (split_head_base + 3ul * partial_row_stride) * 256ul + col_lo) = o3_lo;
    *(device float4*)(out_partials + (split_head_base + 3ul * partial_row_stride) * 256ul + col_hi) = o3_hi;

    if (lane == 0u) {
        max_partials[split_head_base + 0ul * partial_row_stride] = m0;
        max_partials[split_head_base + 1ul * partial_row_stride] = m1;
        max_partials[split_head_base + 2ul * partial_row_stride] = m2;
        max_partials[split_head_base + 3ul * partial_row_stride] = m3;
        sum_partials[split_head_base + 0ul * partial_row_stride] = z0;
        sum_partials[split_head_base + 1ul * partial_row_stride] = z1;
        sum_partials[split_head_base + 2ul * partial_row_stride] = z2;
        sum_partials[split_head_base + 3ul * partial_row_stride] = z3;
    }
