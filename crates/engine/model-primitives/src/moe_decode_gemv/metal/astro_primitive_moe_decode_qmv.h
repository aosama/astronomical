// SPDX-License-Identifier: Apache-2.0
//
// Shared Metal helpers for fused 1..16-row Qwen3.5 / Qwen4 / Flash-Next MoE
// decode and speculative verification kernels.
//
// Attribution:
// - Affine quantized matrix-vector inner loops (3, 4, 5, 6, and 8 bits,
//   group sizes 32, 64, and 128, fast and general K-block traversals) and
//   MLX Sigmoid / gemv_t / block-softmax lane orders are adapted from
//   Apple MLX (`mlx/backend/metal/kernels/quantized.h`, `unary_ops.h`,
//   `gemv.h`, `softmax.h`, MIT License) and the oMLX fused MoE decode and
//   router implementations (`omlx/patches/moe_verify_gather.py`,
//   `omlx/patches/qwen35_moe_router.py`,
//   `omlx/patches/qwen35_moe_routed_decode.py`, Apache-2.0 License).

using namespace metal;

template <int BITS>
constexpr int astro_pack_factor() {
    return (BITS == 3 || BITS == 5) ? 8 : (BITS == 6 ? 4 : 32 / BITS);
}

template <int BITS>
constexpr int astro_bytes_per_pack() {
    return ((BITS & (BITS - 1)) == 0) ? 4 : (BITS == 5 ? 5 : 3);
}

template <int BITS, int FAST>
constexpr int astro_packs_per_thread() {
    return (FAST && BITS > 2) ? 2 : 1;
}

template <typename T, int BITS, int VPT>
inline float astro_qmv_load_vector(const device T* x, thread float* x_thread) {
    float sum = 0.0f;
    if constexpr (BITS == 3) {
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < VPT; i += 8) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
                float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
            x_thread[i] = float(x[i]);
            x_thread[i + 1] = float(x[i + 1]) / 8.0f;
            x_thread[i + 2] = float(x[i + 2]) / 64.0f;
            x_thread[i + 3] = float(x[i + 3]) / 2.0f;
            x_thread[i + 4] = float(x[i + 4]) / 16.0f;
            x_thread[i + 5] = float(x[i + 5]) / 128.0f;
            x_thread[i + 6] = float(x[i + 6]) / 4.0f;
            x_thread[i + 7] = float(x[i + 7]) / 32.0f;
        }
    } else if constexpr (BITS == 4) {
        // `x` is 8-byte aligned (`K % 4 == 0`, `YW % 4 == 0`, `VPT % 4 == 0`), so
        // 64-bit `vec<T, 4>` loads cut activation load instructions 4x with identical FP32 bits.
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < VPT; i += 4) {
            const vec<T, 4> xv = *(const device vec<T, 4>*)(x + i);
            const float x0 = float(xv[0]);
            const float x1 = float(xv[1]);
            const float x2 = float(xv[2]);
            const float x3 = float(xv[3]);
            sum += x0 + x1 + x2 + x3;
            x_thread[i] = x0;
            x_thread[i + 1] = x1 / 16.0f;
            x_thread[i + 2] = x2 / 256.0f;
            x_thread[i + 3] = x3 / 4096.0f;
        }
    } else if constexpr (BITS == 5) {
        // Direct 5-bit UBFX unpacking in `astro_qdot_fixed<5, 16>` multiplies
        // unscaled activations by exact 5-bit integer codes (`0..31`), saving
        // 7 divisions per pack here and 24 FP32 ops per row in the dot product.
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < VPT; i += 8) {
            const vec<T, 4> xa = *(const device vec<T, 4>*)(x + i);
            const vec<T, 4> xb = *(const device vec<T, 4>*)(x + i + 4);
            const float x0 = float(xa[0]), x1 = float(xa[1]), x2 = float(xa[2]), x3 = float(xa[3]);
            const float x4 = float(xb[0]), x5 = float(xb[1]), x6 = float(xb[2]), x7 = float(xb[3]);
            sum += x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
            x_thread[i] = x0;
            x_thread[i + 1] = x1;
            x_thread[i + 2] = x2;
            x_thread[i + 3] = x3;
            x_thread[i + 4] = x4;
            x_thread[i + 5] = x5;
            x_thread[i + 6] = x6;
            x_thread[i + 7] = x7;
        }
    } else if constexpr (BITS == 6) {
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < VPT; i += 4) {
            const vec<T, 4> xv = *(const device vec<T, 4>*)(x + i);
            const float x0 = float(xv[0]);
            const float x1 = float(xv[1]);
            const float x2 = float(xv[2]);
            const float x3 = float(xv[3]);
            sum += x0 + x1 + x2 + x3;
            x_thread[i] = x0;
            x_thread[i + 1] = x1 / 64.0f;
            x_thread[i + 2] = x2 / 16.0f;
            x_thread[i + 3] = x3 / 4.0f;
        }
    } else if constexpr (BITS == 8) {
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < VPT; i += 4) {
            const vec<T, 4> xv = *(const device vec<T, 4>*)(x + i);
            const float x0 = float(xv[0]);
            const float x1 = float(xv[1]);
            const float x2 = float(xv[2]);
            const float x3 = float(xv[3]);
            sum += x0 + x1 + x2 + x3;
            x_thread[i] = x0;
            x_thread[i + 1] = x1;
            x_thread[i + 2] = x2;
            x_thread[i + 3] = x3;
        }
    }
    return sum;
}

template <typename T, int BITS, int VPT>
inline float astro_qmv_load_vector_safe(const device T* x, thread float* x_thread, int count) {
    float sum = 0.0f;
    if constexpr (BITS == 3) {
        for (int i = 0; i < count; i += 8) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
                float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
            x_thread[i] = float(x[i]);
            x_thread[i + 1] = float(x[i + 1]) / 8.0f;
            x_thread[i + 2] = float(x[i + 2]) / 64.0f;
            x_thread[i + 3] = float(x[i + 3]) / 2.0f;
            x_thread[i + 4] = float(x[i + 4]) / 16.0f;
            x_thread[i + 5] = float(x[i + 5]) / 128.0f;
            x_thread[i + 6] = float(x[i + 6]) / 4.0f;
            x_thread[i + 7] = float(x[i + 7]) / 32.0f;
        }
    } else if constexpr (BITS == 4) {
        for (int i = 0; i < count; i += 4) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
            x_thread[i] = float(x[i]);
            x_thread[i + 1] = float(x[i + 1]) / 16.0f;
            x_thread[i + 2] = float(x[i + 2]) / 256.0f;
            x_thread[i + 3] = float(x[i + 3]) / 4096.0f;
        }
    } else if constexpr (BITS == 5) {
        for (int i = 0; i < count; i += 8) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
                float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
            x_thread[i] = float(x[i]);
            x_thread[i + 1] = float(x[i + 1]) / 32.0f;
            x_thread[i + 2] = float(x[i + 2]) / 4.0f;
            x_thread[i + 3] = float(x[i + 3]) / 128.0f;
            x_thread[i + 4] = float(x[i + 4]) / 16.0f;
            x_thread[i + 5] = float(x[i + 5]) / 2.0f;
            x_thread[i + 6] = float(x[i + 6]) / 64.0f;
            x_thread[i + 7] = float(x[i + 7]) / 8.0f;
        }
    } else if constexpr (BITS == 6) {
        for (int i = 0; i < count; i += 4) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
            x_thread[i] = float(x[i]);
            x_thread[i + 1] = float(x[i + 1]) / 64.0f;
            x_thread[i + 2] = float(x[i + 2]) / 16.0f;
            x_thread[i + 3] = float(x[i + 3]) / 4.0f;
        }
    } else if constexpr (BITS == 8) {
        for (int i = 0; i < count; i++) {
            sum += float(x[i]);
            x_thread[i] = float(x[i]);
        }
    }
    for (int i = count; i < VPT; i++) {
        x_thread[i] = 0.0f;
    }
    return sum;
}

// Compile-time COUNT dot product for the main K-loop: full unrolling keeps
// `x_thread` in scalar GPRs (zero stack `alloca` spills in AIR IR), and wider
// aligned loads cut 4-bit (32-bit), 5-bit (16-bit), and 8-bit (`uchar4`)
// device-load instructions while preserving exact MLX FP32 accumulation order.
template <int BITS, int COUNT>
inline float astro_qdot_fixed(
    const device uint8_t* w,
    const thread float* x_thread,
    float scale,
    float bias,
    float sum
) {
    float accum = 0.0f;
    if constexpr (BITS == 3) {
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < (COUNT / 8); i++) {
            const thread float* xt = x_thread + 8 * i;
            const device uint8_t* wt = w + 3 * i;
            const uint b0 = wt[0];
            const uint b1 = wt[1];
            const uint b2 = wt[2];
            accum += (b0 & 0x07u) * xt[0];
            accum += (b0 & 0x38u) * xt[1];
            accum += (b0 & 0xc0u) * xt[2];
            accum += (b1 & 0x01u) * (xt[2] * 256.0f);
            accum += (b1 & 0x0eu) * xt[3];
            accum += (b1 & 0x70u) * xt[4];
            accum += (b1 & 0x80u) * xt[5];
            accum += (b2 & 0x03u) * (xt[5] * 256.0f);
            accum += (b2 & 0x1cu) * xt[6];
            accum += (b2 & 0xe0u) * xt[7];
        }
    } else if constexpr (BITS == 4) {
        // Keep direct masked nibble-to-FP32 multiplies here: cold-DRAM A-B-A
        // benchmarks on Apple Silicon showed `float(half(ushort(v)))` regresses
        // bandwidth-bound M=1..4 decode by ~8-16% (only gaining ~2% at M>=8),
        // and `as_type<float>(0x4B000000u | v) - 8388608.0f` regresses all M
        // by ~3-5% (#3445).
        const device uint32_t* w32 = (const device uint32_t*)w;
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < (COUNT / 8); i++) {
            const uint32_t packed = w32[i];
            const uint16_t lo = uint16_t(packed & 0xFFFFu);
            const uint16_t hi = uint16_t(packed >> 16);
            accum +=
                (x_thread[8 * i] * (lo & 0x000f) +
                 x_thread[8 * i + 1] * (lo & 0x00f0) +
                 x_thread[8 * i + 2] * (lo & 0x0f00) +
                 x_thread[8 * i + 3] * (lo & 0xf000));
            accum +=
                (x_thread[8 * i + 4] * (hi & 0x000f) +
                 x_thread[8 * i + 5] * (hi & 0x00f0) +
                 x_thread[8 * i + 6] * (hi & 0x0f00) +
                 x_thread[8 * i + 7] * (hi & 0xf000));
        }
    } else if constexpr (BITS == 5) {
        if constexpr (COUNT == 16) {
            // `PPT == 2` places every lane at `10 * simd_lid` bytes (2-byte aligned),
            // so 5 coalesced 16-bit loads + direct 5-bit UBFX unpacking cut both
            // loads (10 -> 5) and FP32 dot ops (56 -> 32 per row, -43% ALU).
            const device uint16_t* w16 = (const device uint16_t*)w;
            const uint p0 = w16[0];
            const uint p1 = w16[1];
            const uint p2 = w16[2];
            const uint p3 = w16[3];
            const uint p4 = w16[4];
            accum = metal::fma(float(p0 & 0x1fu), x_thread[0], accum);
            accum = metal::fma(float((p0 >> 5) & 0x1fu), x_thread[1], accum);
            accum = metal::fma(float((p0 >> 10) & 0x1fu), x_thread[2], accum);
            accum = metal::fma(float(((p0 >> 15) | (p1 << 1)) & 0x1fu), x_thread[3], accum);
            accum = metal::fma(float((p1 >> 4) & 0x1fu), x_thread[4], accum);
            accum = metal::fma(float((p1 >> 9) & 0x1fu), x_thread[5], accum);
            accum = metal::fma(float(((p1 >> 14) | (p2 << 2)) & 0x1fu), x_thread[6], accum);
            accum = metal::fma(float((p2 >> 3) & 0x1fu), x_thread[7], accum);
            accum = metal::fma(float((p2 >> 8) & 0x1fu), x_thread[8], accum);
            accum = metal::fma(float(((p2 >> 13) | (p3 << 3)) & 0x1fu), x_thread[9], accum);
            accum = metal::fma(float((p3 >> 2) & 0x1fu), x_thread[10], accum);
            accum = metal::fma(float((p3 >> 7) & 0x1fu), x_thread[11], accum);
            accum = metal::fma(float(((p3 >> 12) | (p4 << 4)) & 0x1fu), x_thread[12], accum);
            accum = metal::fma(float((p4 >> 1) & 0x1fu), x_thread[13], accum);
            accum = metal::fma(float((p4 >> 6) & 0x1fu), x_thread[14], accum);
            accum = metal::fma(float((p4 >> 11) & 0x1fu), x_thread[15], accum);
        } else {
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < (COUNT / 8); i++) {
                const thread float* xt = x_thread + 8 * i;
                const device uint8_t* wt = w + 5 * i;
                const uint b0 = wt[0];
                const uint b1 = wt[1];
                const uint b2 = wt[2];
                const uint b3 = wt[3];
                const uint b4 = wt[4];
                accum = metal::fma(float(b0 & 0x1fu), xt[0], accum);
                accum = metal::fma(float((b0 >> 5) | ((b1 & 0x03u) << 3)), xt[1], accum);
                accum = metal::fma(float((b1 >> 2) & 0x1fu), xt[2], accum);
                accum = metal::fma(float((b1 >> 7) | ((b2 & 0x0fu) << 1)), xt[3], accum);
                accum = metal::fma(float((b2 >> 4) | ((b3 & 0x01u) << 4)), xt[4], accum);
                accum = metal::fma(float((b3 >> 1) & 0x1fu), xt[5], accum);
                accum = metal::fma(float((b3 >> 6) | ((b4 & 0x07u) << 2)), xt[6], accum);
                accum = metal::fma(float(b4 >> 3), xt[7], accum);
            }
        }
    } else if constexpr (BITS == 6) {
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < (COUNT / 4); i++) {
            const thread float* xt = x_thread + 4 * i;
            const device uint8_t* wt = w + 3 * i;
            const uint b0 = wt[0];
            const uint b1 = wt[1];
            const uint b2 = wt[2];
            accum += (b0 & 0x3fu) * xt[0];
            accum += (b0 & 0xc0u) * xt[1];
            accum += (b1 & 0x0fu) * (xt[1] * 256.0f);
            accum += (b1 & 0xf0u) * xt[2];
            accum += (b2 & 0x03u) * (xt[2] * 256.0f);
            accum += (b2 & 0xfcu) * xt[3];
        }
    } else if constexpr (BITS == 8) {
        // `lane_w = simd_lid * PPT * 4` is 4-byte aligned, so `uchar4` replaces
        // 4 scalar byte loads per pack with one 32-bit coalesced load.
        const device uchar4* w4 = (const device uchar4*)w;
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < (COUNT / 4); i++) {
            const uchar4 wv = w4[i];
            accum += x_thread[4 * i] * wv.x;
            accum += x_thread[4 * i + 1] * wv.y;
            accum += x_thread[4 * i + 2] * wv.z;
            accum += x_thread[4 * i + 3] * wv.w;
        }
    }
    return scale * accum + sum * bias;
}

template <int BITS>
inline float astro_qdot_n(
    const device uint8_t* w,
    const thread float* x_thread,
    float scale,
    float bias,
    float sum,
    int count
) {
    float accum = 0.0f;
    if constexpr (BITS == 3) {
        for (int i = 0; i < (count / 8); i++) {
            const thread float* xt = x_thread + 8 * i;
            const device uint8_t* wt = w + 3 * i;
            accum += (wt[0] & 0x07) * xt[0];
            accum += (wt[0] & 0x38) * xt[1];
            accum += (wt[0] & 0xc0) * xt[2];
            accum += (wt[1] & 0x01) * (xt[2] * 256.0f);
            accum += (wt[1] & 0x0e) * xt[3];
            accum += (wt[1] & 0x70) * xt[4];
            accum += (wt[1] & 0x80) * xt[5];
            accum += (wt[2] & 0x03) * (xt[5] * 256.0f);
            accum += (wt[2] & 0x1c) * xt[6];
            accum += (wt[2] & 0xe0) * xt[7];
        }
    } else if constexpr (BITS == 4) {
        const device uint16_t* ws = (const device uint16_t*)w;
        for (int i = 0; i < (count / 4); i++) {
            accum +=
                (x_thread[4 * i] * (ws[i] & 0x000f) +
                 x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
                 x_thread[4 * i + 2] * (ws[i] & 0x0f00) +
                 x_thread[4 * i + 3] * (ws[i] & 0xf000));
        }
    } else if constexpr (BITS == 5) {
        for (int i = 0; i < (count / 8); i++) {
            const thread float* xt = x_thread + 8 * i;
            const device uint8_t* wt = w + 5 * i;
            accum += (wt[0] & 0x1f) * xt[0];
            accum += (wt[0] & 0xe0) * xt[1];
            accum += (wt[1] & 0x03) * (xt[1] * 256.0f);
            accum += (wt[1] & 0x7c) * xt[2];
            accum += (wt[1] & 0x80) * xt[3];
            accum += (wt[2] & 0x0f) * (xt[3] * 256.0f);
            accum += (wt[2] & 0xf0) * xt[4];
            accum += (wt[3] & 0x01) * (xt[4] * 256.0f);
            accum += (wt[3] & 0x3e) * xt[5];
            accum += (wt[3] & 0xc0) * xt[6];
            accum += (wt[4] & 0x07) * (xt[6] * 256.0f);
            accum += (wt[4] & 0xf8) * xt[7];
        }
    } else if constexpr (BITS == 6) {
        for (int i = 0; i < (count / 4); i++) {
            const thread float* xt = x_thread + 4 * i;
            const device uint8_t* wt = w + 3 * i;
            accum += (wt[0] & 0x3f) * xt[0];
            accum += (wt[0] & 0xc0) * xt[1];
            accum += (wt[1] & 0x0f) * (xt[1] * 256.0f);
            accum += (wt[1] & 0xf0) * xt[2];
            accum += (wt[2] & 0x03) * (xt[2] * 256.0f);
            accum += (wt[2] & 0xfc) * xt[3];
        }
    } else if constexpr (BITS == 8) {
        for (int i = 0; i < count; i++) {
            accum += x_thread[i] * w[i];
        }
    }
    return scale * accum + sum * bias;
}

template <typename T, int BITS, int GS, int FAST, int K, int NA, int NB>
METAL_FUNC void astro_qmv_rows(
    const device uint8_t* wa,
    const device T* sa,
    const device T* ba,
    size_t row_a,
    const device uint8_t* wb,
    const device T* sb,
    const device T* bb,
    size_t row_b,
    const device T* x,
    uint simd_lid,
    thread float* result
) {
    constexpr int PF = astro_pack_factor<BITS>();
    constexpr int BP = astro_bytes_per_pack<BITS>();
    constexpr int PPT = astro_packs_per_thread<BITS, FAST>();
    constexpr int VPT = PF * PPT;
    constexpr int BLOCK = VPT * 32;
    constexpr int SCALE_STEP = GS / VPT;
    constexpr int in_vec_size_w = K * BP / PF;
    constexpr int in_vec_size_g = K / GS;
    const int lane_w = int(simd_lid) * PPT * BP;
    const int lane_g = int(simd_lid) / SCALE_STEP;
    wa += row_a * size_t(in_vec_size_w) + lane_w;
    sa += row_a * size_t(in_vec_size_g) + lane_g;
    ba += row_a * size_t(in_vec_size_g) + lane_g;
    wb += row_b * size_t(in_vec_size_w) + lane_w;
    sb += row_b * size_t(in_vec_size_g) + lane_g;
    bb += row_b * size_t(in_vec_size_g) + lane_g;
    x += int(simd_lid) * VPT;

    float x_thread[VPT];
    _Pragma("clang loop unroll(full)")
    for (int row = 0; row < NA + NB; row++) {
        result[row] = 0.0f;
    }
    int k = 0;
    for (; k < (FAST ? K : K - BLOCK); k += BLOCK) {
        float sum = astro_qmv_load_vector<T, BITS, VPT>(x, x_thread);
        _Pragma("clang loop unroll(full)")
        for (int row = 0; row < NA + NB; row++) {
            const bool is_a = row < NA;
            const int r = is_a ? row : row - NA;
            const device uint8_t* wl = (is_a ? wa : wb) + r * in_vec_size_w;
            float s = float((is_a ? sa : sb)[r * in_vec_size_g]);
            float b = float((is_a ? ba : bb)[r * in_vec_size_g]);
            result[row] += astro_qdot_fixed<BITS, VPT>(wl, x_thread, s, b, sum);
        }
        wa += BLOCK * BP / PF;
        wb += BLOCK * BP / PF;
        sa += BLOCK / GS;
        ba += BLOCK / GS;
        sb += BLOCK / GS;
        bb += BLOCK / GS;
        x += BLOCK;
    }
    if constexpr (!FAST) {
        const int remaining = clamp(int(K - k - int(simd_lid) * VPT), 0, VPT);
        if (remaining > 0) {
            float sum = astro_qmv_load_vector_safe<T, BITS, VPT>(x, x_thread, remaining);
            _Pragma("clang loop unroll(full)")
            for (int row = 0; row < NA + NB; row++) {
                const bool is_a = row < NA;
                const int r = is_a ? row : row - NA;
                const device uint8_t* wl = (is_a ? wa : wb) + r * in_vec_size_w;
                float s = float((is_a ? sa : sb)[r * in_vec_size_g]);
                float b = float((is_a ? ba : bb)[r * in_vec_size_g]);
                result[row] += astro_qdot_n<BITS>(wl, x_thread, s, b, sum, remaining);
            }
        }
    }
    _Pragma("clang loop unroll(full)")
    for (int row = 0; row < NA + NB; row++) {
        result[row] = simd_sum(result[row]);
    }
}

template <int BITS, int COUNT>
inline float astro_qdot_held_bytes_fixed(
    const thread uint8_t* w,
    const thread float* xt,
    float scale,
    float bias,
    float sum
) {
    float accum = 0.0f;
    if constexpr (BITS == 3) {
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < (COUNT / 8); i++) {
            const thread float* x = xt + 8 * i;
            const thread uint8_t* wt = w + 3 * i;
            accum += (wt[0] & 0x07) * x[0] + (wt[0] & 0x38) * x[1] + (wt[0] & 0xc0) * x[2]
                + (wt[1] & 0x01) * (x[2] * 256.0f) + (wt[1] & 0x0e) * x[3] + (wt[1] & 0x70) * x[4]
                + (wt[1] & 0x80) * x[5] + (wt[2] & 0x03) * (x[5] * 256.0f)
                + (wt[2] & 0x1c) * x[6] + (wt[2] & 0xe0) * x[7];
        }
    } else if constexpr (BITS == 4) {
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < (COUNT / 4); i++) {
            const uint16_t p = uint16_t(w[2 * i]) | (uint16_t(w[2 * i + 1]) << 8);
            accum += xt[4 * i] * (p & 0x000f) + xt[4 * i + 1] * (p & 0x00f0)
                + xt[4 * i + 2] * (p & 0x0f00) + xt[4 * i + 3] * (p & 0xf000);
        }
    } else if constexpr (BITS == 5) {
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < (COUNT / 8); i++) {
            const thread float* x = xt + 8 * i;
            const thread uint8_t* wt = w + 5 * i;
            const uint b0 = wt[0], b1 = wt[1], b2 = wt[2], b3 = wt[3], b4 = wt[4];
            accum = metal::fma(float(b0 & 0x1fu), x[0], accum);
            accum = metal::fma(float((b0 >> 5) | ((b1 & 0x03u) << 3)), x[1], accum);
            accum = metal::fma(float((b1 >> 2) & 0x1fu), x[2], accum);
            accum = metal::fma(float((b1 >> 7) | ((b2 & 0x0fu) << 1)), x[3], accum);
            accum = metal::fma(float((b2 >> 4) | ((b3 & 0x01u) << 4)), x[4], accum);
            accum = metal::fma(float((b3 >> 1) & 0x1fu), x[5], accum);
            accum = metal::fma(float((b3 >> 6) | ((b4 & 0x07u) << 2)), x[6], accum);
            accum = metal::fma(float(b4 >> 3), x[7], accum);
        }
    } else if constexpr (BITS == 6) {
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < (COUNT / 4); i++) {
            const thread float* x = xt + 4 * i;
            const thread uint8_t* wt = w + 3 * i;
            accum += (wt[0] & 0x3f) * x[0] + (wt[0] & 0xc0) * x[1] + (wt[1] & 0x0f) * (x[1] * 256.0f)
                + (wt[1] & 0xf0) * x[2] + (wt[2] & 0x03) * (x[2] * 256.0f) + (wt[2] & 0xfc) * x[3];
        }
    } else if constexpr (BITS == 8) {
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < COUNT; i++) {
            accum += xt[i] * w[i];
        }
    }
    return scale * accum + sum * bias;
}

template <int BITS>
inline float astro_qdot_held_bytes(
    const thread uint8_t* w,
    const thread float* xt,
    float scale,
    float bias,
    float sum,
    int count
) {
    float accum = 0.0f;
    if constexpr (BITS == 3) {
        for (int i = 0; i < (count / 8); i++) {
            const thread float* x = xt + 8 * i;
            const thread uint8_t* wt = w + 3 * i;
            accum += (wt[0] & 0x07) * x[0] + (wt[0] & 0x38) * x[1] + (wt[0] & 0xc0) * x[2]
                + (wt[1] & 0x01) * (x[2] * 256.0f) + (wt[1] & 0x0e) * x[3] + (wt[1] & 0x70) * x[4]
                + (wt[1] & 0x80) * x[5] + (wt[2] & 0x03) * (x[5] * 256.0f)
                + (wt[2] & 0x1c) * x[6] + (wt[2] & 0xe0) * x[7];
        }
    } else if constexpr (BITS == 4) {
        for (int i = 0; i < (count / 4); i++) {
            const uint16_t p = uint16_t(w[2 * i]) | (uint16_t(w[2 * i + 1]) << 8);
            accum += xt[4 * i] * (p & 0x000f) + xt[4 * i + 1] * (p & 0x00f0)
                + xt[4 * i + 2] * (p & 0x0f00) + xt[4 * i + 3] * (p & 0xf000);
        }
    } else if constexpr (BITS == 5) {
        for (int i = 0; i < (count / 8); i++) {
            const thread float* x = xt + 8 * i;
            const thread uint8_t* wt = w + 5 * i;
            accum += (wt[0] & 0x1f) * x[0] + (wt[0] & 0xe0) * x[1] + (wt[1] & 0x03) * (x[1] * 256.0f)
                + (wt[1] & 0x7c) * x[2] + (wt[1] & 0x80) * x[3] + (wt[2] & 0x0f) * (x[3] * 256.0f)
                + (wt[2] & 0xf0) * x[4] + (wt[3] & 0x01) * (x[4] * 256.0f) + (wt[3] & 0x3e) * x[5]
                + (wt[3] & 0xc0) * x[6] + (wt[4] & 0x07) * (x[6] * 256.0f) + (wt[4] & 0xf8) * x[7];
        }
    } else if constexpr (BITS == 6) {
        for (int i = 0; i < (count / 4); i++) {
            const thread float* x = xt + 4 * i;
            const thread uint8_t* wt = w + 3 * i;
            accum += (wt[0] & 0x3f) * x[0] + (wt[0] & 0xc0) * x[1] + (wt[1] & 0x0f) * (x[1] * 256.0f)
                + (wt[1] & 0xf0) * x[2] + (wt[2] & 0x03) * (x[2] * 256.0f) + (wt[2] & 0xfc) * x[3];
        }
    } else if constexpr (BITS == 8) {
        for (int i = 0; i < count; i++) {
            accum += xt[i] * w[i];
        }
    }
    return scale * accum + sum * bias;
}

template <typename U>
inline U astro_mlx_sigmoid(U x) {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return (x < 0) ? y : 1 - y;
}

template <typename T, int RPS>
METAL_FUNC void astro_swiglu_store(thread const float* result, device T* yp, uint simd_lid) {
    if (simd_lid == 0) {
        _Pragma("clang loop unroll(full)")
        for (int row = 0; row < RPS; row++) {
            T g = static_cast<T>(result[row]);
            T u = static_cast<T>(result[row + RPS]);
            T t = g * astro_mlx_sigmoid<T>(g);
            yp[row] = t * u;
        }
    }
}
