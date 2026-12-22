// Fused optional FWHT-D + quantization + 4-byte-aligned packing of one K or V
// tensor `[1, H, T, D]` into `[1, H, T, PACKED_BYTES]` (`uint8_t`) for
// `astro_decoder_state_cache` (`INT8`, `K8V5`, and `KV4`, issue #3176).
//
// `KV_FORMAT` template IDs:
//   1 = INT8 (symmetric int8, group=64, Float16 scale, unrotated)
//   2 = K8V5 (FWHT-D; IS_VALUE=0 -> int8 group=32; IS_VALUE=1 -> uint5 group=32, 24 B/group)
//   3 = KV4  (FWHT-D; symmetric 4-bit [-7, 7] biased +8, group=16, uint8 micro-scales + Float16 super-scale)
//
// Threadgroup shape: `(32, 1, 1)` (one SIMD group per `(head, token)` vector).
//
// @header astro_primitive_quantized_kv_codec.h
// @input input T
// @output packed uint8_t
// @template T typename
// @template D int
// @template KV_FORMAT int
// @template IS_VALUE int
// @compile-with T=bfloat16_t D=256 KV_FORMAT=1 IS_VALUE=0
// @compile-with T=bfloat16_t D=256 KV_FORMAT=2 IS_VALUE=0
// @compile-with T=bfloat16_t D=256 KV_FORMAT=2 IS_VALUE=1
// @compile-with T=bfloat16_t D=256 KV_FORMAT=3 IS_VALUE=0
// @compile-with T=bfloat16_t D=128 KV_FORMAT=1 IS_VALUE=0
// @compile-with T=bfloat16_t D=128 KV_FORMAT=2 IS_VALUE=1
// @compile-with T=float16_t D=256 KV_FORMAT=2 IS_VALUE=1
// @compile-with T=float D=64 KV_FORMAT=3 IS_VALUE=0
// @contract qwen3_5_core::model_math::quantized_kv::quantized_kv_attention::quantized_kv_attention_tests
// @probe quantized_kv_attention

    constexpr uint PACKED_BYTES = (IS_VALUE != 0)
        ? astro_kv_packed_value_bytes<KV_FORMAT, D>()
        : astro_kv_packed_key_bytes<KV_FORMAT, D>();
    constexpr uint PACKED_WORDS = PACKED_BYTES / 4u;
    const uint lane = thread_position_in_threadgroup.x;
    const uint vector_index = threadgroup_position_in_grid.y;
    const size_t in_base = (size_t)vector_index * uint(D);
    device uint* dst_u32 =
        reinterpret_cast<device uint*>(packed + (size_t)vector_index * PACKED_BYTES);
    device uint8_t* dst_bytes = packed + (size_t)vector_index * PACKED_BYTES;

    threadgroup float vec_buf[D];
    for (uint idx = lane; idx < uint(D); idx += 32u) {
        vec_buf[idx] = float(input[in_base + idx]);
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    if constexpr (KV_FORMAT >= 2) {
        astro_kv_hadamard_transform_tg<D>(vec_buf, short(lane));
    }

    // Zero the packed row first so any trailing alignment bytes are deterministic.
    for (uint w = lane; w < PACKED_WORDS; w += 32u) {
        dst_u32[w] = 0u;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    if constexpr (KV_FORMAT == 1 || (KV_FORMAT == 2 && IS_VALUE == 0)) {
        constexpr uint GROUP_SIZE = (KV_FORMAT == 1) ? 64u : 32u;
        constexpr uint NUM_GROUPS = uint(D) / GROUP_SIZE;
        device half* dst_scales = reinterpret_cast<device half*>(dst_bytes + uint(D));
        if (lane < NUM_GROUPS) {
            const uint g_start = lane * GROUP_SIZE;
            float absmax = 0.0f;
            for (uint i = 0u; i < GROUP_SIZE; ++i) {
                absmax = metal::max(absmax, metal::abs(vec_buf[g_start + i]));
            }
            const half scale_h = half(absmax * (1.0f / 127.0f));
            const float actual_scale = float(scale_h);
            const float inv_scale = (actual_scale > 0.0f) ? (1.0f / actual_scale) : 0.0f;
            dst_scales[lane] = scale_h;
            for (uint i = 0u; i < GROUP_SIZE; i += 4u) {
                uint packed_word = 0u;
#pragma clang loop unroll(full)
                for (uint b = 0u; b < 4u; ++b) {
                    const int q = metal::clamp(
                        int(metal::rint(vec_buf[g_start + i + b] * inv_scale)), -127, 127);
                    packed_word |= (uint(uint8_t(int8_t(q))) << (b * 8u));
                }
                dst_u32[(g_start + i) >> 2] = packed_word;
            }
        }
    } else if constexpr (KV_FORMAT == 2 && IS_VALUE != 0) {
        constexpr uint NUM_GROUPS = uint(D) / 32u;
        if (lane < NUM_GROUPS) {
            const uint g_start = lane * 32u;
            float min_val = vec_buf[g_start];
            float max_val = min_val;
            for (uint i = 1u; i < 32u; ++i) {
                const float v = vec_buf[g_start + i];
                min_val = metal::min(min_val, v);
                max_val = metal::max(max_val, v);
            }
            const half min_h = half(min_val);
            const float actual_min = float(min_h);
            const float span = metal::max(0.0f, max_val - actual_min);
            const half scale_h = half(span * (1.0f / 31.0f));
            const float actual_scale = float(scale_h);
            const float inv_scale = (actual_scale > 0.0f) ? (1.0f / actual_scale) : 0.0f;

            uint lo_words[4] = {0u, 0u, 0u, 0u};
            uint hi_word = 0u;
            for (uint i = 0u; i < 32u; ++i) {
                const uint q5 = uint(metal::clamp(
                    int(metal::rint((vec_buf[g_start + i] - actual_min) * inv_scale)), 0, 31));
                lo_words[i >> 3] |= ((q5 & 0xFu) << ((i & 7u) * 4u));
                hi_word |= (((q5 >> 4u) & 1u) << i);
            }
            device uint* group_u32 = dst_u32 + lane * 6u;
            group_u32[0] = lo_words[0];
            group_u32[1] = lo_words[1];
            group_u32[2] = lo_words[2];
            group_u32[3] = lo_words[3];
            group_u32[4] = hi_word;
            group_u32[5] = as_type<uint>(half2(scale_h, min_h));
        }
    } else {
        constexpr uint NUM_GROUPS = uint(D) / 16u;
        threadgroup float group_scales[NUM_GROUPS];
        if (lane < NUM_GROUPS) {
            const uint g_start = lane * 16u;
            float absmax = 0.0f;
            for (uint i = 0u; i < 16u; ++i) {
                absmax = metal::max(absmax, metal::abs(vec_buf[g_start + i]));
            }
            group_scales[lane] = absmax * (1.0f / 7.0f);
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        threadgroup float super_scale_shared;
        if (lane == 0u) {
            float max_group_scale = 0.0f;
            for (uint g = 0u; g < NUM_GROUPS; ++g) {
                max_group_scale = metal::max(max_group_scale, group_scales[g]);
            }
            const half super_h = half(max_group_scale);
            super_scale_shared = float(super_h);
            *reinterpret_cast<device half*>(dst_bytes + uint(D) / 2u + NUM_GROUPS) = super_h;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (lane < NUM_GROUPS) {
            const float actual_super = super_scale_shared;
            const float g_scale = group_scales[lane];
            uint micro_u8 = (actual_super > 0.0f)
                ? uint(metal::clamp(int(metal::rint((g_scale / actual_super) * 255.0f)), 0, 255))
                : 0u;
            if (g_scale > 0.0f && micro_u8 == 0u) {
                micro_u8 = 1u;
            }
            dst_bytes[uint(D) / 2u + lane] = uint8_t(micro_u8);
            const float eff_scale = actual_super * (float(micro_u8) * (1.0f / 255.0f));
            const float inv_scale = (eff_scale > 0.0f) ? (1.0f / eff_scale) : 0.0f;
            const uint g_start = lane * 16u;
            uint w0 = 0u;
            uint w1 = 0u;
#pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) {
                const uint c0 = uint(metal::clamp(
                    int(metal::rint(vec_buf[g_start + i] * inv_scale)), -7, 7) + 8);
                const uint c1 = uint(metal::clamp(
                    int(metal::rint(vec_buf[g_start + 8u + i] * inv_scale)), -7, 7) + 8);
                w0 |= (c0 << (i * 4u));
                w1 |= (c1 << (i * 4u));
            }
            dst_u32[lane * 2u] = w0;
            dst_u32[lane * 2u + 1u] = w1;
        }
    }
