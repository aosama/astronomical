// SPDX-License-Identifier: Apache-2.0
// Bit-exact NVFP4 (fp4_e2m1 + fp8_e4m3 scale + global_scale) and MXFP8
// (fp8_e4m3 + fp8_e8m0 scale) dequantization helpers for Inkling-2 grouped MoE
// decode and speculative verify kernels.
//
// Attribution: dequantization bit layouts match Apple MLX `fp4.h`, `fp8.h`,
// and `fp_quantized.h` (MIT).

#pragma once

static constant constexpr float ASTRO_INK2_NVFP4_GLOBAL_DIVISOR = 448.0f * 6.0f;

static inline float4 astro_ink2_fp4_u16_to_float4(uint16_t packed4) {
    const uint q = uint(packed4);
    const half2 v0 = as_type<half2>(
        ((q & 0x0007u) << 9) | ((q & 0x0008u) << 12) |
        ((q & 0x0070u) << 21) | ((q & 0x0080u) << 24)
    ) * half2(16384.0h);
    const uint qh = q >> 8;
    const half2 v1 = as_type<half2>(
        ((qh & 0x0007u) << 9) | ((qh & 0x0008u) << 12) |
        ((qh & 0x0070u) << 21) | ((qh & 0x0080u) << 24)
    ) * half2(16384.0h);
    return float4(float(v0.x), float(v0.y), float(v1.x), float(v1.y));
}

static inline float astro_ink2_fp8_e4m3_to_float(uint8_t bits) {
    const uint16_t v = uint16_t(bits & 127u);
    const uint16_t sign_bit = uint16_t((bits >> 7) & 1u) << 15;
    const uint16_t u = (v << 7) | (((v + 1u) >> 7) << 14) | sign_bit;
    return float(as_type<half>(u) * 256.0h);
}

static inline float4 astro_ink2_fp8_e4m3_u32_to_float4(uint32_t packed4) {
    return float4(
        astro_ink2_fp8_e4m3_to_float(uint8_t(packed4 & 0xFFu)),
        astro_ink2_fp8_e4m3_to_float(uint8_t((packed4 >> 8) & 0xFFu)),
        astro_ink2_fp8_e4m3_to_float(uint8_t((packed4 >> 16) & 0xFFu)),
        astro_ink2_fp8_e4m3_to_float(uint8_t((packed4 >> 24) & 0xFFu))
    );
}

static inline float astro_ink2_fp8_e8m0_to_float(uint8_t bits) {
    const uint32_t out = (bits == 0u)
        ? 0x400000u
        : (bits == 0xFFu ? 0x7FC00000u : (uint32_t(bits) << 23));
    return as_type<float>(out);
}

template <int GS>
static inline float astro_ink2_dequant_scale(uint8_t s) {
    if constexpr (GS == 16) {
        return astro_ink2_fp8_e4m3_to_float(s);
    } else {
        return astro_ink2_fp8_e8m0_to_float(s);
    }
}

template <int K_LANES>
static inline float astro_ink2_reduce_k_lanes(float val) {
    if constexpr (K_LANES >= 32) {
        val += simd_shuffle_down(val, 16);
    }
    if constexpr (K_LANES >= 16) {
        val += simd_shuffle_down(val, 8);
    }
    if constexpr (K_LANES >= 8) {
        val += simd_shuffle_down(val, 4);
    }
    if constexpr (K_LANES >= 4) {
        val += simd_shuffle_down(val, 2);
    }
    if constexpr (K_LANES >= 2) {
        val += simd_shuffle_down(val, 1);
    }
    return val;
}
