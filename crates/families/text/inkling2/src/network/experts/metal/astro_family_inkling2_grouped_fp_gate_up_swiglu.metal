// SPDX-License-Identifier: Apache-2.0
// Deduplicated grouped multi-row NVFP4 / MXFP8 MoE gate_up + interleaved
// softcapped SwiGLU for Inkling-2 decode and speculative verify (`T = 1..32`).
//
// `K_LANES = 8, NSG = 4, TILE_M = 4` with 64-bit `uint2` NVFP4 group loads
// hits ~242–246 GB/s (~95% of Apple M5 Pro DRAM bandwidth ceiling) with 0 B
// `alloca`, 0 B threadgroup SRAM, and 1024 max threads/TG occupancy.
//
// @header astro_family_inkling2_fp_dequant.h
// @input x T
// @input w uint32_t
// @input scales uint8_t
// @input global_scale float may-be-small
// @input tile_meta uint32_t may-be-small
// @input tile_pairs uint32_t may-be-small
// @input active_tiles uint32_t may-be-small
// @input gate_softcap float scalar
// @input up_softcap float scalar
// @input top_k_in int32_t scalar
// @output activated T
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

    constexpr uint PAIRS_PER_SG = 32u / uint(K_LANES);
    constexpr uint PAIRS_PER_TG = PAIRS_PER_SG * uint(NSG);
    constexpr uint PACK_WORDS_PER_GROUP = (BITS == 4) ? (uint(GS) / 8u) : (uint(GS) / 4u);

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const uint k_lane = simd_lid & (uint(K_LANES) - 1u);
    const uint sg_row = simd_lid / uint(K_LANES);

    const uint two_ni = uint(w_shape[1]);
    const uint ni = two_ni >> 1;
    const uint ni_row = threadgroup_position_in_grid.y * PAIRS_PER_TG + simd_gid * PAIRS_PER_SG + sg_row;
    if (ni_row >= ni) {
        return;
    }

    const uint expert_id = tile_meta[tile_id * 2u + 0u];
    const uint count = tile_meta[tile_id * 2u + 1u];

    const uint k_dim = uint(x_shape[1]);
    const uint top_k = uint(top_k_in);
    const uint k_groups = k_dim / uint(GS);
    const uint k_words = k_groups * PACK_WORDS_PER_GROUP;

    const size_t gate_row = (size_t)expert_id * (size_t)two_ni + (size_t)(ni_row * 2u);
    const size_t up_row = gate_row + 1u;

    const device uint32_t* wg_row = w + gate_row * (size_t)k_words;
    const device uint32_t* wu_row = w + up_row * (size_t)k_words;
    const device uint8_t* sg_row_ptr = scales + gate_row * (size_t)k_groups;
    const device uint8_t* su_row_ptr = scales + up_row * (size_t)k_groups;

    const uint p0 = tile_pairs[tile_id * 4u + 0u];
    const uint p1 = (count > 1u) ? tile_pairs[tile_id * 4u + 1u] : p0;
    const uint p2 = (count > 2u) ? tile_pairs[tile_id * 4u + 2u] : p0;
    const uint p3 = (count > 3u) ? tile_pairs[tile_id * 4u + 3u] : p0;

    const device vec<T, 4>* x0 = reinterpret_cast<const device vec<T, 4>*>(x + (size_t)(p0 >> 8) * (size_t)k_dim);
    const device vec<T, 4>* x1 = reinterpret_cast<const device vec<T, 4>*>(x + (size_t)(p1 >> 8) * (size_t)k_dim);
    const device vec<T, 4>* x2 = reinterpret_cast<const device vec<T, 4>*>(x + (size_t)(p2 >> 8) * (size_t)k_dim);
    const device vec<T, 4>* x3 = reinterpret_cast<const device vec<T, 4>*>(x + (size_t)(p3 >> 8) * (size_t)k_dim);

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    #define ASTRO_INK2_GU_GROUP_STEP(DO_ACCUM, DO_SCALE) \
        for (uint g = k_lane; g < k_groups; g += uint(K_LANES)) { \
            const float sc_g = astro_ink2_dequant_scale<GS>(sg_row_ptr[g]); \
            const float sc_u = astro_ink2_dequant_scale<GS>(su_row_ptr[g]); \
            const size_t x_vec_base = (size_t)g * (size_t)(uint(GS) / 4u); \
            float gg0 = 0.0f, gg1 = 0.0f, gg2 = 0.0f, gg3 = 0.0f; \
            float gu0 = 0.0f, gu1 = 0.0f, gu2 = 0.0f, gu3 = 0.0f; \
            if constexpr (BITS == 4) { \
                const uint2 wgw = reinterpret_cast<const device uint2*>(wg_row)[g]; \
                const uint2 wuw = reinterpret_cast<const device uint2*>(wu_row)[g]; \
                { \
                    const float4 wgf = astro_ink2_fp4_u16_to_float4(uint16_t(wgw.x & 0xFFFFu)); \
                    const float4 wuf = astro_ink2_fp4_u16_to_float4(uint16_t(wuw.x & 0xFFFFu)); \
                    DO_ACCUM(x_vec_base + 0u, wgf, wuf) \
                } \
                { \
                    const float4 wgf = astro_ink2_fp4_u16_to_float4(uint16_t(wgw.x >> 16)); \
                    const float4 wuf = astro_ink2_fp4_u16_to_float4(uint16_t(wuw.x >> 16)); \
                    DO_ACCUM(x_vec_base + 1u, wgf, wuf) \
                } \
                { \
                    const float4 wgf = astro_ink2_fp4_u16_to_float4(uint16_t(wgw.y & 0xFFFFu)); \
                    const float4 wuf = astro_ink2_fp4_u16_to_float4(uint16_t(wuw.y & 0xFFFFu)); \
                    DO_ACCUM(x_vec_base + 2u, wgf, wuf) \
                } \
                { \
                    const float4 wgf = astro_ink2_fp4_u16_to_float4(uint16_t(wgw.y >> 16)); \
                    const float4 wuf = astro_ink2_fp4_u16_to_float4(uint16_t(wuw.y >> 16)); \
                    DO_ACCUM(x_vec_base + 3u, wgf, wuf) \
                } \
            } else { \
                const device uint32_t* wg_p = wg_row + (size_t)g * (size_t)PACK_WORDS_PER_GROUP; \
                const device uint32_t* wu_p = wu_row + (size_t)g * (size_t)PACK_WORDS_PER_GROUP; \
                _Pragma("clang loop unroll(full)") \
                for (uint w_i = 0u; w_i < PACK_WORDS_PER_GROUP; ++w_i) { \
                    const float4 wgf = astro_ink2_fp8_e4m3_u32_to_float4(wg_p[w_i]); \
                    const float4 wuf = astro_ink2_fp8_e4m3_u32_to_float4(wu_p[w_i]); \
                    DO_ACCUM(x_vec_base + (size_t)w_i, wgf, wuf) \
                } \
            } \
            DO_SCALE(sc_g, sc_u) \
        }

    #define ASTRO_INK2_GU_ACC1(XI, WGF, WUF) \
        { const float4 xv0 = float4(x0[XI]); gg0 += dot(WGF, xv0); gu0 += dot(WUF, xv0); }
    #define ASTRO_INK2_GU_SC1(SG, SU) \
        g0 = fma(SG, gg0, g0); u0 = fma(SU, gu0, u0);

    #define ASTRO_INK2_GU_ACC2(XI, WGF, WUF) \
        { \
            const float4 xv0 = float4(x0[XI]); gg0 += dot(WGF, xv0); gu0 += dot(WUF, xv0); \
            const float4 xv1 = float4(x1[XI]); gg1 += dot(WGF, xv1); gu1 += dot(WUF, xv1); \
        }
    #define ASTRO_INK2_GU_SC2(SG, SU) \
        g0 = fma(SG, gg0, g0); u0 = fma(SU, gu0, u0); \
        g1 = fma(SG, gg1, g1); u1 = fma(SU, gu1, u1);

    #define ASTRO_INK2_GU_ACC3(XI, WGF, WUF) \
        { \
            const float4 xv0 = float4(x0[XI]); gg0 += dot(WGF, xv0); gu0 += dot(WUF, xv0); \
            const float4 xv1 = float4(x1[XI]); gg1 += dot(WGF, xv1); gu1 += dot(WUF, xv1); \
            const float4 xv2 = float4(x2[XI]); gg2 += dot(WGF, xv2); gu2 += dot(WUF, xv2); \
        }
    #define ASTRO_INK2_GU_SC3(SG, SU) \
        g0 = fma(SG, gg0, g0); u0 = fma(SU, gu0, u0); \
        g1 = fma(SG, gg1, g1); u1 = fma(SU, gu1, u1); \
        g2 = fma(SG, gg2, g2); u2 = fma(SU, gu2, u2);

    #define ASTRO_INK2_GU_ACC4(XI, WGF, WUF) \
        { \
            const float4 xv0 = float4(x0[XI]); gg0 += dot(WGF, xv0); gu0 += dot(WUF, xv0); \
            const float4 xv1 = float4(x1[XI]); gg1 += dot(WGF, xv1); gu1 += dot(WUF, xv1); \
            const float4 xv2 = float4(x2[XI]); gg2 += dot(WGF, xv2); gu2 += dot(WUF, xv2); \
            const float4 xv3 = float4(x3[XI]); gg3 += dot(WGF, xv3); gu3 += dot(WUF, xv3); \
        }
    #define ASTRO_INK2_GU_SC4(SG, SU) \
        g0 = fma(SG, gg0, g0); u0 = fma(SU, gu0, u0); \
        g1 = fma(SG, gg1, g1); u1 = fma(SU, gu1, u1); \
        g2 = fma(SG, gg2, g2); u2 = fma(SU, gu2, u2); \
        g3 = fma(SG, gg3, g3); u3 = fma(SU, gu3, u3);

    if (count == 1u) {
        ASTRO_INK2_GU_GROUP_STEP(ASTRO_INK2_GU_ACC1, ASTRO_INK2_GU_SC1)
    } else if (count == 2u) {
        ASTRO_INK2_GU_GROUP_STEP(ASTRO_INK2_GU_ACC2, ASTRO_INK2_GU_SC2)
    } else if (count == 3u) {
        ASTRO_INK2_GU_GROUP_STEP(ASTRO_INK2_GU_ACC3, ASTRO_INK2_GU_SC3)
    } else {
        ASTRO_INK2_GU_GROUP_STEP(ASTRO_INK2_GU_ACC4, ASTRO_INK2_GU_SC4)
    }

    #undef ASTRO_INK2_GU_SC4
    #undef ASTRO_INK2_GU_ACC4
    #undef ASTRO_INK2_GU_SC3
    #undef ASTRO_INK2_GU_ACC3
    #undef ASTRO_INK2_GU_SC2
    #undef ASTRO_INK2_GU_ACC2
    #undef ASTRO_INK2_GU_SC1
    #undef ASTRO_INK2_GU_ACC1
    #undef ASTRO_INK2_GU_GROUP_STEP

    g0 = astro_ink2_reduce_k_lanes<K_LANES>(g0); u0 = astro_ink2_reduce_k_lanes<K_LANES>(u0);
    if (count > 1u) { g1 = astro_ink2_reduce_k_lanes<K_LANES>(g1); u1 = astro_ink2_reduce_k_lanes<K_LANES>(u1); }
    if (count > 2u) { g2 = astro_ink2_reduce_k_lanes<K_LANES>(g2); u2 = astro_ink2_reduce_k_lanes<K_LANES>(u2); }
    if (count > 3u) { g3 = astro_ink2_reduce_k_lanes<K_LANES>(g3); u3 = astro_ink2_reduce_k_lanes<K_LANES>(u3); }

    if (k_lane == 0u) {
        const float inv_scale = (HAS_GLOBAL_SCALE != 0)
            ? (global_scale[expert_id] / ASTRO_INK2_NVFP4_GLOBAL_DIVISOR)
            : 1.0f;

        #define ASTRO_INK2_STORE_SWIGLU(PAIR_CODE, G_VAL, U_VAL) \
            { \
                const uint tok = (PAIR_CODE) >> 8; \
                const uint slot = (PAIR_CODE) & 0xFFu; \
                const float g_f = float(T((G_VAL) * inv_scale)); \
                const float u_f = float(T((U_VAL) * inv_scale)); \
                const float cg = gate_softcap * metal::tanh(metal::clamp(g_f / gate_softcap, -12.0f, 12.0f)); \
                const float cu = up_softcap * metal::tanh(metal::clamp(u_f / up_softcap, -12.0f, 12.0f)); \
                const float sig = 1.0f / (1.0f + metal::exp(metal::clamp(-g_f, -80.0f, 80.0f))); \
                activated[((size_t)tok * (size_t)top_k + (size_t)slot) * (size_t)ni + (size_t)ni_row] = \
                    T(cg * sig * cu); \
            }

        ASTRO_INK2_STORE_SWIGLU(p0, g0, u0)
        if (count > 1u) { ASTRO_INK2_STORE_SWIGLU(p1, g1, u1) }
        if (count > 2u) { ASTRO_INK2_STORE_SWIGLU(p2, g2, u2) }
        if (count > 3u) { ASTRO_INK2_STORE_SWIGLU(p3, g3, u3) }

        #undef ASTRO_INK2_STORE_SWIGLU
    }
