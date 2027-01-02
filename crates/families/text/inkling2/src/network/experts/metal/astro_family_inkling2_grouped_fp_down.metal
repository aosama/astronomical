// SPDX-License-Identifier: Apache-2.0
// Deduplicated grouped multi-row NVFP4 / MXFP8 MoE down projection for
// Inkling-2 decode and speculative verify (`T = 1..32`).
//
// `K_LANES = 8, NSG = 4, TILE_M = 4` with 64-bit `uint2` NVFP4 group loads
// hits ~246 GB/s (~95% of M5 Pro DRAM ceiling) with 0 B `alloca`, 0 B SRAM.
//
// @header astro_family_inkling2_fp_dequant.h
// @input activated T
// @input w uint32_t
// @input scales uint8_t
// @input global_scale float may-be-small
// @input tile_meta uint32_t may-be-small
// @input tile_pairs uint32_t may-be-small
// @input active_tiles uint32_t may-be-small
// @output expert_outputs T
// @template T typename
// @template BITS int
// @template GS int
// @template HAS_GLOBAL_SCALE int
// @template K_LANES int
// @template NSG int
// @compile-with T=bfloat16_t BITS=4 GS=16 HAS_GLOBAL_SCALE=1 K_LANES=8 NSG=4
// @compile-with T=bfloat16_t BITS=8 GS=32 HAS_GLOBAL_SCALE=0 K_LANES=8 NSG=4
// @compile-with T=float16_t BITS=4 GS=16 HAS_GLOBAL_SCALE=1 K_LANES=8 NSG=4
// @compile-with T=float16_t BITS=8 GS=32 HAS_GLOBAL_SCALE=0 K_LANES=8 NSG=4
// @contract inkling2 network::experts::grouped_fp_moe_kernels::grouped_fp_moe_kernels_tests
// @probe none, verified by GPU exactness contract against composed expert_mixture

    const uint tile_id = threadgroup_position_in_grid.z;
    if (tile_id >= active_tiles[0]) {
        return;
    }

    constexpr uint ROWS_PER_SG = 32u / uint(K_LANES);
    constexpr uint ROWS_PER_TG = ROWS_PER_SG * uint(NSG);
    constexpr uint PACK_WORDS_PER_GROUP = (BITS == 4) ? (uint(GS) / 8u) : (uint(GS) / 4u);

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const uint k_lane = simd_lid & (uint(K_LANES) - 1u);
    const uint sg_row = simd_lid / uint(K_LANES);

    const uint n_out = uint(w_shape[1]);
    const uint out_row = threadgroup_position_in_grid.y * ROWS_PER_TG + simd_gid * ROWS_PER_SG + sg_row;
    if (out_row >= n_out) {
        return;
    }

    const uint expert_id = tile_meta[tile_id * 2u + 0u];
    const uint count = tile_meta[tile_id * 2u + 1u];

    const uint top_k = uint(activated_shape[1]);
    const uint ni = uint(activated_shape[2]);
    const uint k_groups = ni / uint(GS);
    const uint k_words = k_groups * PACK_WORDS_PER_GROUP;

    const size_t w_row_idx = (size_t)expert_id * (size_t)n_out + (size_t)out_row;
    const device uint32_t* w_row = w + w_row_idx * (size_t)k_words;
    const device uint8_t* s_row = scales + w_row_idx * (size_t)k_groups;

    const uint p0 = tile_pairs[tile_id * 4u + 0u];
    const uint p1 = (count > 1u) ? tile_pairs[tile_id * 4u + 1u] : p0;
    const uint p2 = (count > 2u) ? tile_pairs[tile_id * 4u + 2u] : p0;
    const uint p3 = (count > 3u) ? tile_pairs[tile_id * 4u + 3u] : p0;

    const size_t pi0 = (size_t)(p0 >> 8) * (size_t)top_k + (size_t)(p0 & 0xFFu);
    const size_t pi1 = (size_t)(p1 >> 8) * (size_t)top_k + (size_t)(p1 & 0xFFu);
    const size_t pi2 = (size_t)(p2 >> 8) * (size_t)top_k + (size_t)(p2 & 0xFFu);
    const size_t pi3 = (size_t)(p3 >> 8) * (size_t)top_k + (size_t)(p3 & 0xFFu);

    const device vec<T, 4>* a0 = reinterpret_cast<const device vec<T, 4>*>(activated + pi0 * (size_t)ni);
    const device vec<T, 4>* a1 = reinterpret_cast<const device vec<T, 4>*>(activated + pi1 * (size_t)ni);
    const device vec<T, 4>* a2 = reinterpret_cast<const device vec<T, 4>*>(activated + pi2 * (size_t)ni);
    const device vec<T, 4>* a3 = reinterpret_cast<const device vec<T, 4>*>(activated + pi3 * (size_t)ni);

    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;

    #define ASTRO_INK2_DN_GROUP_STEP(DO_ACCUM, DO_SCALE) \
        for (uint g = k_lane; g < k_groups; g += uint(K_LANES)) { \
            const float sc = astro_ink2_dequant_scale<GS>(s_row[g]); \
            const size_t x_vec_base = (size_t)g * (size_t)(uint(GS) / 4u); \
            float gr0 = 0.0f, gr1 = 0.0f, gr2 = 0.0f, gr3 = 0.0f; \
            if constexpr (BITS == 4) { \
                const uint2 ww = reinterpret_cast<const device uint2*>(w_row)[g]; \
                DO_ACCUM(x_vec_base + 0u, astro_ink2_fp4_u16_to_float4(uint16_t(ww.x & 0xFFFFu))) \
                DO_ACCUM(x_vec_base + 1u, astro_ink2_fp4_u16_to_float4(uint16_t(ww.x >> 16))) \
                DO_ACCUM(x_vec_base + 2u, astro_ink2_fp4_u16_to_float4(uint16_t(ww.y & 0xFFFFu))) \
                DO_ACCUM(x_vec_base + 3u, astro_ink2_fp4_u16_to_float4(uint16_t(ww.y >> 16))) \
            } else { \
                const device uint32_t* wp = w_row + (size_t)g * (size_t)PACK_WORDS_PER_GROUP; \
                _Pragma("clang loop unroll(full)") \
                for (uint w_i = 0u; w_i < PACK_WORDS_PER_GROUP; ++w_i) { \
                    DO_ACCUM(x_vec_base + (size_t)w_i, astro_ink2_fp8_e4m3_u32_to_float4(wp[w_i])) \
                } \
            } \
            DO_SCALE(sc) \
        }

    #define ASTRO_INK2_DN_ACC1(XI, WF) \
        { const float4 w_ = (WF); gr0 += dot(w_, float4(a0[XI])); }
    #define ASTRO_INK2_DN_SC1(SC) r0 = fma(SC, gr0, r0);

    #define ASTRO_INK2_DN_ACC2(XI, WF) \
        { const float4 w_ = (WF); gr0 += dot(w_, float4(a0[XI])); gr1 += dot(w_, float4(a1[XI])); }
    #define ASTRO_INK2_DN_SC2(SC) r0 = fma(SC, gr0, r0); r1 = fma(SC, gr1, r1);

    #define ASTRO_INK2_DN_ACC3(XI, WF) \
        { \
            const float4 w_ = (WF); \
            gr0 += dot(w_, float4(a0[XI])); gr1 += dot(w_, float4(a1[XI])); \
            gr2 += dot(w_, float4(a2[XI])); \
        }
    #define ASTRO_INK2_DN_SC3(SC) \
        r0 = fma(SC, gr0, r0); r1 = fma(SC, gr1, r1); r2 = fma(SC, gr2, r2);

    #define ASTRO_INK2_DN_ACC4(XI, WF) \
        { \
            const float4 w_ = (WF); \
            gr0 += dot(w_, float4(a0[XI])); gr1 += dot(w_, float4(a1[XI])); \
            gr2 += dot(w_, float4(a2[XI])); gr3 += dot(w_, float4(a3[XI])); \
        }
    #define ASTRO_INK2_DN_SC4(SC) \
        r0 = fma(SC, gr0, r0); r1 = fma(SC, gr1, r1); r2 = fma(SC, gr2, r2); r3 = fma(SC, gr3, r3);

    if (count == 1u) {
        ASTRO_INK2_DN_GROUP_STEP(ASTRO_INK2_DN_ACC1, ASTRO_INK2_DN_SC1)
    } else if (count == 2u) {
        ASTRO_INK2_DN_GROUP_STEP(ASTRO_INK2_DN_ACC2, ASTRO_INK2_DN_SC2)
    } else if (count == 3u) {
        ASTRO_INK2_DN_GROUP_STEP(ASTRO_INK2_DN_ACC3, ASTRO_INK2_DN_SC3)
    } else {
        ASTRO_INK2_DN_GROUP_STEP(ASTRO_INK2_DN_ACC4, ASTRO_INK2_DN_SC4)
    }

    #undef ASTRO_INK2_DN_SC4
    #undef ASTRO_INK2_DN_ACC4
    #undef ASTRO_INK2_DN_SC3
    #undef ASTRO_INK2_DN_ACC3
    #undef ASTRO_INK2_DN_SC2
    #undef ASTRO_INK2_DN_ACC2
    #undef ASTRO_INK2_DN_SC1
    #undef ASTRO_INK2_DN_ACC1
    #undef ASTRO_INK2_DN_GROUP_STEP

    r0 = astro_ink2_reduce_k_lanes<K_LANES>(r0);
    if (count > 1u) { r1 = astro_ink2_reduce_k_lanes<K_LANES>(r1); }
    if (count > 2u) { r2 = astro_ink2_reduce_k_lanes<K_LANES>(r2); }
    if (count > 3u) { r3 = astro_ink2_reduce_k_lanes<K_LANES>(r3); }

    if (k_lane == 0u) {
        const float inv_scale = (HAS_GLOBAL_SCALE != 0)
            ? (global_scale[expert_id] / ASTRO_INK2_NVFP4_GLOBAL_DIVISOR)
            : 1.0f;
        expert_outputs[pi0 * (size_t)n_out + (size_t)out_row] = T(r0 * inv_scale);
        if (count > 1u) { expert_outputs[pi1 * (size_t)n_out + (size_t)out_row] = T(r1 * inv_scale); }
        if (count > 2u) { expert_outputs[pi2 * (size_t)n_out + (size_t)out_row] = T(r2 * inv_scale); }
        if (count > 3u) { expert_outputs[pi3 * (size_t)n_out + (size_t)out_row] = T(r3 * inv_scale); }
    }
