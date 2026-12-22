// Register-dequantized causal prefill SDPA over packed quantized
// `astro_decoder_state_cache` slabs (`INT8`, `K8V5`, `KV4`) for multi-token
// prefill (`Q >= 2`) without expanding full 16-bit slabs into
// `mlx_working_buffers` (issue #3176).
//
// Each threadgroup processes one `(kv_head, q_tile)` (`Q_TILE = 4` query
// positions across all `GQA_RATIO` query heads, `GQA_RATIO * 32` threads),
// cooperatively loading `TILE_K = 4` packed `uint32` K/V rows per step into
// <2 KiB threadgroup SRAM and register-dequantizing once across all queries.
// When `INVERSE_HADAMARD != 0` (`K8V5`, `KV4`), each simdgroup applies the
// inverse orthonormal `FWHT-D` in threadgroup memory before storing
// `[1, Q_HEADS, Q, D]`, avoiding an extra GPU dispatch.
//
// @header astro_primitive_quantized_kv_codec.h
// @input queries T
// @input key_slab uint8_t
// @input value_slab uint8_t
// @input context_offset_input int32_t always-small
// @input scale float always-small
// @output attention_output T
// @template T typename
// @template GQA_RATIO int
// @template D int
// @template KV_FORMAT int
// @template INVERSE_HADAMARD int
// @compile-with T=bfloat16_t GQA_RATIO=6 D=256 KV_FORMAT=1 INVERSE_HADAMARD=0
// @compile-with T=bfloat16_t GQA_RATIO=6 D=256 KV_FORMAT=2 INVERSE_HADAMARD=1
// @compile-with T=bfloat16_t GQA_RATIO=6 D=256 KV_FORMAT=3 INVERSE_HADAMARD=1
// @compile-with T=bfloat16_t GQA_RATIO=8 D=256 KV_FORMAT=2 INVERSE_HADAMARD=1
// @compile-with T=bfloat16_t GQA_RATIO=16 D=256 KV_FORMAT=1 INVERSE_HADAMARD=0
// @compile-with T=float16_t GQA_RATIO=6 D=128 KV_FORMAT=2 INVERSE_HADAMARD=1
// @compile-with T=float GQA_RATIO=4 D=64 KV_FORMAT=3 INVERSE_HADAMARD=1
// @contract qwen3_5_core::model_math::quantized_kv::quantized_kv_attention::quantized_kv_attention_tests
// @probe quantized_kv_attention

    constexpr uint ELEMS = uint(D) / 32u;
    constexpr uint KEY_BYTES = astro_kv_packed_key_bytes<KV_FORMAT, D>();
    constexpr uint VAL_BYTES = astro_kv_packed_value_bytes<KV_FORMAT, D>();
    constexpr uint KEY_WORDS = KEY_BYTES / 4u;
    constexpr uint VAL_WORDS = VAL_BYTES / 4u;
    constexpr uint TILE_K = 4u;
    constexpr uint Q_TILE = 4u;
    constexpr uint TG_THREADS = uint(GQA_RATIO) * 32u;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint lane = thread_position_in_threadgroup.x;
    const uint gqa_index = thread_position_in_threadgroup.y;
    const uint thread_linear = gqa_index * 32u + lane;
    const uint q_tile_base = threadgroup_position_in_grid.x * Q_TILE;
    const uint kv_head = threadgroup_position_in_grid.y;

    const uint query_count = uint(queries_shape[2]);
    const uint capacity = uint(key_slab_shape[2]);
    const int context_offset = context_offset_input[0];
    const float scale_log2e = scale[0] * LOG2E;
    const uint q_head = kv_head * uint(GQA_RATIO) + gqa_index;
    const uint elem_base = lane * ELEMS;

    float q_reg[Q_TILE][ELEMS];
    float acc[Q_TILE][ELEMS];
    float m_val[Q_TILE];
    float l_val[Q_TILE];
    int causal_end[Q_TILE];

    int tile_max_end = 0;
#pragma clang loop unroll(full)
    for (uint r = 0u; r < Q_TILE; ++r) {
        const uint q_idx = q_tile_base + r;
        m_val[r] = -INFINITY;
        l_val[r] = 0.0f;
        const bool active = q_idx < query_count;
        causal_end[r] = active ? (context_offset + int(q_idx) + 1) : 0;
        tile_max_end = metal::max(tile_max_end, causal_end[r]);
        const size_t q_base = ((size_t)q_head * query_count + metal::min(q_idx, query_count - 1u)) * uint(D) + elem_base;
#pragma clang loop unroll(full)
        for (uint e = 0u; e < ELEMS; ++e) {
            q_reg[r][e] = active ? (float(queries[q_base + e]) * scale_log2e) : 0.0f;
            acc[r][e] = 0.0f;
        }
    }

    const device uint* key_words =
        reinterpret_cast<const device uint*>(key_slab) + (size_t)kv_head * capacity * KEY_WORDS;
    const device uint* val_words =
        reinterpret_cast<const device uint*>(value_slab) + (size_t)kv_head * capacity * VAL_WORDS;

    threadgroup uint k_tile[TILE_K * KEY_WORDS];
    threadgroup uint v_tile[TILE_K * VAL_WORDS];

    for (int pos = 0; pos < tile_max_end; pos += int(TILE_K)) {
        const uint step_keys = uint(metal::min(int(TILE_K), tile_max_end - pos));
        const uint step_k_words = step_keys * KEY_WORDS;
        const uint step_v_words = step_keys * VAL_WORDS;
        const size_t k_src_base = (size_t)pos * KEY_WORDS;
        const size_t v_src_base = (size_t)pos * VAL_WORDS;
        for (uint w = thread_linear; w < step_k_words; w += TG_THREADS) {
            k_tile[w] = key_words[k_src_base + w];
        }
        for (uint w = thread_linear; w < step_v_words; w += TG_THREADS) {
            v_tile[w] = val_words[v_src_base + w];
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (uint k_off = 0u; k_off < step_keys; ++k_off) {
            const int key_pos = pos + int(k_off);
            float kv_reg[ELEMS];
            astro_kv_decode_key_lane_tg<KV_FORMAT, D, int(ELEMS)>(
                k_tile + k_off * KEY_WORDS, lane, kv_reg);
            float scores[Q_TILE];
#pragma clang loop unroll(full)
            for (uint r = 0u; r < Q_TILE; ++r) {
                float dot = 0.0f;
#pragma clang loop unroll(full)
                for (uint e = 0u; e < ELEMS; ++e) {
                    dot = metal::fma(q_reg[r][e], kv_reg[e], dot);
                }
                scores[r] = metal::simd_sum(dot);
            }
            astro_kv_decode_value_lane_tg<KV_FORMAT, D, int(ELEMS)>(
                v_tile + k_off * VAL_WORDS, lane, kv_reg);
#pragma clang loop unroll(full)
            for (uint r = 0u; r < Q_TILE; ++r) {
                if (key_pos >= causal_end[r]) {
                    continue;
                }
                const float s = scores[r];
                const float next_m = metal::max(m_val[r], s);
                const float rescale = (m_val[r] == -INFINITY) ? 0.0f : metal::fast::exp2(m_val[r] - next_m);
                const float weight = metal::fast::exp2(s - next_m);
                l_val[r] = metal::fma(l_val[r], rescale, weight);
                m_val[r] = next_m;
#pragma clang loop unroll(full)
                for (uint e = 0u; e < ELEMS; ++e) {
                    acc[r][e] = metal::fma(weight, kv_reg[e], acc[r][e] * rescale);
                }
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    // Reuse a tiny per-threadgroup float buffer (1 head at a time) when
    // inverse FWHT-D is required so SRAM stays tiny across all GQA ratios.
    threadgroup float inv_buf[D];
    for (uint r = 0u; r < Q_TILE; ++r) {
        const uint q_idx = q_tile_base + r;
        if (q_idx >= query_count) {
            continue;
        }
        const float inv_l = (l_val[r] > 0.0f) ? (1.0f / l_val[r]) : 0.0f;
        const size_t dst_base = ((size_t)q_head * query_count + q_idx) * uint(D);
        if constexpr (INVERSE_HADAMARD != 0) {
            for (uint g = 0u; g < uint(GQA_RATIO); ++g) {
                if (gqa_index == g) {
#pragma clang loop unroll(full)
                    for (uint e = 0u; e < ELEMS; ++e) {
                        inv_buf[elem_base + e] = acc[r][e] * inv_l;
                    }
                }
                threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                // `astro_kv_hadamard_transform_tg` uses barriers across the
                // whole threadgroup, so only simdgroup `g` runs its butterfly
                // threads while all simdgroups participate in the barriers.
                const short h_tid = (gqa_index == g) ? short(lane) : short(D);
                astro_kv_hadamard_transform_tg<D>(inv_buf, h_tid);
                if (gqa_index == g) {
#pragma clang loop unroll(full)
                    for (uint e = 0u; e < ELEMS; ++e) {
                        attention_output[dst_base + elem_base + e] = T(inv_buf[elem_base + e]);
                    }
                }
                threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            }
        } else {
#pragma clang loop unroll(full)
            for (uint e = 0u; e < ELEMS; ++e) {
                attention_output[dst_base + elem_base + e] = T(acc[r][e] * inv_l);
            }
        }
    }
