// Unpacks a quantized `astro_decoder_state_cache` tensor `[1, H, T, PACKED_BYTES]`
// back to `[1, H, T, D]` (`T`), optionally applying the inverse orthonormal
// `FWHT-D` (`INVERSE_HADAMARD = 1`) for diagnostics, exactness tests, and
// fallback execution (issue #3176).
//
// @header astro_primitive_quantized_kv_codec.h
// @input packed uint8_t
// @output output T
// @template T typename
// @template D int
// @template KV_FORMAT int
// @template IS_VALUE int
// @template INVERSE_HADAMARD int
// @compile-with T=bfloat16_t D=256 KV_FORMAT=1 IS_VALUE=0 INVERSE_HADAMARD=0
// @compile-with T=bfloat16_t D=256 KV_FORMAT=2 IS_VALUE=0 INVERSE_HADAMARD=1
// @compile-with T=bfloat16_t D=256 KV_FORMAT=2 IS_VALUE=1 INVERSE_HADAMARD=1
// @compile-with T=bfloat16_t D=256 KV_FORMAT=3 IS_VALUE=0 INVERSE_HADAMARD=1
// @compile-with T=float16_t D=128 KV_FORMAT=2 IS_VALUE=1 INVERSE_HADAMARD=1
// @compile-with T=float D=64 KV_FORMAT=3 IS_VALUE=0 INVERSE_HADAMARD=0
// @contract qwen3_5_core::model_math::quantized_kv::quantized_kv_attention::quantized_kv_attention_tests
// @probe quantized_kv_attention

    constexpr uint ELEMS = uint(D) / 32u;
    constexpr uint PACKED_BYTES = (IS_VALUE != 0)
        ? astro_kv_packed_value_bytes<KV_FORMAT, D>()
        : astro_kv_packed_key_bytes<KV_FORMAT, D>();
    constexpr uint PACKED_WORDS = PACKED_BYTES / 4u;
    const uint lane = thread_position_in_threadgroup.x;
    const uint vector_index = threadgroup_position_in_grid.y;
    const device uint* src_u32 =
        reinterpret_cast<const device uint*>(packed + (size_t)vector_index * PACKED_BYTES);

    threadgroup uint row_u32[PACKED_WORDS];
    for (uint w = lane; w < PACKED_WORDS; w += 32u) {
        row_u32[w] = src_u32[w];
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    float vals[ELEMS];
    if constexpr (IS_VALUE != 0) {
        astro_kv_decode_value_lane_tg<KV_FORMAT, D, int(ELEMS)>(row_u32, lane, vals);
    } else {
        astro_kv_decode_key_lane_tg<KV_FORMAT, D, int(ELEMS)>(row_u32, lane, vals);
    }

    const size_t out_base = (size_t)vector_index * uint(D);
    if constexpr (INVERSE_HADAMARD != 0) {
        threadgroup float vec_buf[D];
        const uint elem_base = lane * ELEMS;
#pragma clang loop unroll(full)
        for (uint e = 0u; e < ELEMS; ++e) {
            vec_buf[elem_base + e] = vals[e];
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        astro_kv_hadamard_transform_tg<D>(vec_buf, short(lane));
        for (uint idx = lane; idx < uint(D); idx += 32u) {
            output[out_base + idx] = T(vec_buf[idx]);
        }
    } else {
        const uint elem_base = lane * ELEMS;
#pragma clang loop unroll(full)
        for (uint e = 0u; e < ELEMS; ++e) {
            output[out_base + elem_base + e] = T(vals[e]);
        }
    }
