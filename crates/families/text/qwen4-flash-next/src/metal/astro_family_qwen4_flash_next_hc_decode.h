// SPDX-License-Identifier: Apache-2.0
//
// Shared Metal helpers for fused 2-launch Qwen4 / Flash-Next hyper-connection
// decode and speculative verification kernels.
//
// Launch 1 (`norm_down` / `write_norm_down`) uses single-row `astro_hc_qdot`
// to keep threadgroup SRAM at 4 KB (maximum occupancy). Launch 2 (`up_mix`)
// unpacks each quantized weight chunk once into O(1) registers and multiplies
// against `RM` rows from threadgroup SRAM via `astro_hc_qdot_multi_tg`.
//
// Attribution: adapted from oMLX `mlx_vlm/models/qwen4_exp/hc_fused.py` and
// `hc_projection.py` (Apache-2.0) and Apple MLX `quantized.h` (MIT).

using namespace metal;

template <int BITS>
inline constexpr short astro_hc_pack_factor() {
    return BITS == 5 ? 8 : (BITS == 6 ? 4 : 32 / BITS);
}

template <int BITS>
inline constexpr short astro_hc_bytes_per_pack() {
    constexpr int power_of_2_bits = (BITS & (BITS - 1)) == 0;
    return power_of_2_bits ? 4 : (BITS == 5 ? 5 : 3);
}

template <typename T, int N, int BITS>
inline float astro_hc_load_vector_tg(const threadgroup T* x, thread float* xt) {
    float sum = 0.0f;
    if constexpr (BITS == 4) {
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < N; i += 4) {
            const vec<T, 4> xv = *(const threadgroup vec<T, 4>*)(x + i);
            const float x0 = float(xv[0]);
            const float x1 = float(xv[1]);
            const float x2 = float(xv[2]);
            const float x3 = float(xv[3]);
            sum += x0 + x1 + x2 + x3;
            xt[i] = x0;
            xt[i + 1] = x1 / 16.0f;
            xt[i + 2] = x2 / 256.0f;
            xt[i + 3] = x3 / 4096.0f;
        }
    } else if constexpr (BITS == 5) {
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < N; i += 8) {
            const vec<T, 4> xa = *(const threadgroup vec<T, 4>*)(x + i);
            const vec<T, 4> xb = *(const threadgroup vec<T, 4>*)(x + i + 4);
            const float x0 = float(xa[0]), x1 = float(xa[1]), x2 = float(xa[2]), x3 = float(xa[3]);
            const float x4 = float(xb[0]), x5 = float(xb[1]), x6 = float(xb[2]), x7 = float(xb[3]);
            sum += x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
            xt[i] = x0;
            xt[i + 1] = x1 / 32.0f;
            xt[i + 2] = x2 / 4.0f;
            xt[i + 3] = x3 / 128.0f;
            xt[i + 4] = x4 / 16.0f;
            xt[i + 5] = x5 / 2.0f;
            xt[i + 6] = x6 / 64.0f;
            xt[i + 7] = x7 / 8.0f;
        }
    } else if constexpr (BITS == 6) {
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < N; i += 4) {
            const vec<T, 4> xv = *(const threadgroup vec<T, 4>*)(x + i);
            const float x0 = float(xv[0]);
            const float x1 = float(xv[1]);
            const float x2 = float(xv[2]);
            const float x3 = float(xv[3]);
            sum += x0 + x1 + x2 + x3;
            xt[i] = x0;
            xt[i + 1] = x1 / 64.0f;
            xt[i + 2] = x2 / 16.0f;
            xt[i + 3] = x3 / 4.0f;
        }
    } else if constexpr (BITS == 8) {
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < N; i += 4) {
            const vec<T, 4> xv = *(const threadgroup vec<T, 4>*)(x + i);
            const float x0 = float(xv[0]);
            const float x1 = float(xv[1]);
            const float x2 = float(xv[2]);
            const float x3 = float(xv[3]);
            sum += x0 + x1 + x2 + x3;
            xt[i] = x0;
            xt[i + 1] = x1;
            xt[i + 2] = x2;
            xt[i + 3] = x3;
        }
    }
    return sum;
}

template <int N, int BITS>
inline float astro_hc_qdot(
    const device uint8_t* w,
    const thread float* xt,
    float scale,
    float bias,
    float sum
) {
    float accum = 0.0f;
    if constexpr (BITS == 4) {
        const device uint32_t* w32 = (const device uint32_t*)w;
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < N / 8; ++i) {
            const uint32_t packed = w32[i];
            const uint16_t lo = uint16_t(packed & 0xFFFFu);
            const uint16_t hi = uint16_t(packed >> 16);
            accum +=
                (xt[8 * i] * (lo & 0x000f)
                 + xt[8 * i + 1] * (lo & 0x00f0)
                 + xt[8 * i + 2] * (lo & 0x0f00)
                 + xt[8 * i + 3] * (lo & 0xf000));
            accum +=
                (xt[8 * i + 4] * (hi & 0x000f)
                 + xt[8 * i + 5] * (hi & 0x00f0)
                 + xt[8 * i + 6] * (hi & 0x0f00)
                 + xt[8 * i + 7] * (hi & 0xf000));
        }
    } else if constexpr (BITS == 5) {
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < N / 8; ++i) {
            const thread float* x_chunk = xt + 8 * i;
            const device uint8_t* w_chunk = w + 5 * i;
            const uint b0 = w_chunk[0], b1 = w_chunk[1], b2 = w_chunk[2], b3 = w_chunk[3], b4 = w_chunk[4];
            accum += (b0 & 0x1fu) * x_chunk[0];
            accum += (b0 & 0xe0u) * x_chunk[1];
            accum += (b1 & 0x03u) * (x_chunk[1] * 256.0f);
            accum += (b1 & 0x7cu) * x_chunk[2];
            accum += (b1 & 0x80u) * x_chunk[3];
            accum += (b2 & 0x0fu) * (x_chunk[3] * 256.0f);
            accum += (b2 & 0xf0u) * x_chunk[4];
            accum += (b3 & 0x01u) * (x_chunk[4] * 256.0f);
            accum += (b3 & 0x3eu) * x_chunk[5];
            accum += (b3 & 0xc0u) * x_chunk[6];
            accum += (b4 & 0x07u) * (x_chunk[6] * 256.0f);
            accum += (b4 & 0xf8u) * x_chunk[7];
        }
    } else if constexpr (BITS == 6) {
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < N / 4; ++i) {
            const thread float* x_chunk = xt + 4 * i;
            const device uint8_t* w_chunk = w + 3 * i;
            const uint b0 = w_chunk[0], b1 = w_chunk[1], b2 = w_chunk[2];
            accum += (b0 & 0x3fu) * x_chunk[0];
            accum += (b0 & 0xc0u) * x_chunk[1];
            accum += (b1 & 0x0fu) * (x_chunk[1] * 256.0f);
            accum += (b1 & 0xf0u) * x_chunk[2];
            accum += (b2 & 0x03u) * (x_chunk[2] * 256.0f);
            accum += (b2 & 0xfcu) * x_chunk[3];
        }
    } else if constexpr (BITS == 8) {
        // `w` is 4-byte aligned (`lane * PPT * 4`), so `uchar4` replaces 4
        // scalar byte loads per pack with one coalesced 32-bit load.
        const device uchar4* w4 = (const device uchar4*)w;
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < N / 4; ++i) {
            const uchar4 wv = w4[i];
            accum += xt[4 * i] * wv.x;
            accum += xt[4 * i + 1] * wv.y;
            accum += xt[4 * i + 2] * wv.z;
            accum += xt[4 * i + 3] * wv.w;
        }
    }
    return scale * accum + sum * bias;
}

template <int N, int BITS>
inline void astro_hc_unpack_weights(const device uint8_t* w, thread float* wu) {
    if constexpr (BITS == 4) {
        const device uint32_t* w32 = (const device uint32_t*)w;
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < N / 8; ++i) {
            const uint32_t packed = w32[i];
            wu[8 * i] = float(packed & 0x000fu);
            wu[8 * i + 1] = float((packed >> 4) & 0x000fu);
            wu[8 * i + 2] = float((packed >> 8) & 0x000fu);
            wu[8 * i + 3] = float((packed >> 12) & 0x000fu);
            wu[8 * i + 4] = float((packed >> 16) & 0x000fu);
            wu[8 * i + 5] = float((packed >> 20) & 0x000fu);
            wu[8 * i + 6] = float((packed >> 24) & 0x000fu);
            wu[8 * i + 7] = float((packed >> 28) & 0x000fu);
        }
    } else if constexpr (BITS == 5) {
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < N / 8; ++i) {
            const device uint8_t* w_chunk = w + 5 * i;
            const uint b0 = uint(w_chunk[0]);
            const uint b1 = uint(w_chunk[1]);
            const uint b2 = uint(w_chunk[2]);
            const uint b3 = uint(w_chunk[3]);
            const uint b4 = uint(w_chunk[4]);
            wu[8 * i] = float(b0 & 0x1fu);
            wu[8 * i + 1] = float((b0 >> 5) | ((b1 & 0x03u) << 3));
            wu[8 * i + 2] = float((b1 >> 2) & 0x1fu);
            wu[8 * i + 3] = float((b1 >> 7) | ((b2 & 0x0fu) << 1));
            wu[8 * i + 4] = float((b2 >> 4) | ((b3 & 0x01u) << 4));
            wu[8 * i + 5] = float((b3 >> 1) & 0x1fu);
            wu[8 * i + 6] = float((b3 >> 6) | ((b4 & 0x07u) << 2));
            wu[8 * i + 7] = float(b4 >> 3);
        }
    } else if constexpr (BITS == 6) {
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < N / 4; ++i) {
            const device uint8_t* w_chunk = w + 3 * i;
            const uint b0 = uint(w_chunk[0]);
            const uint b1 = uint(w_chunk[1]);
            const uint b2 = uint(w_chunk[2]);
            wu[4 * i] = float(b0 & 0x3fu);
            wu[4 * i + 1] = float((b0 >> 6) | ((b1 & 0x0fu) << 2));
            wu[4 * i + 2] = float((b1 >> 4) | ((b2 & 0x03u) << 4));
            wu[4 * i + 3] = float(b2 >> 2);
        }
    } else if constexpr (BITS == 8) {
        const device uchar4* w4 = (const device uchar4*)w;
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < N / 4; ++i) {
            const uchar4 wv = w4[i];
            wu[4 * i] = float(wv.x);
            wu[4 * i + 1] = float(wv.y);
            wu[4 * i + 2] = float(wv.z);
            wu[4 * i + 3] = float(wv.w);
        }
    }
}

template <typename T, int RM, int N, int BITS, int ROW_STRIDE>
inline void astro_hc_qdot_multi_tg(
    const device uint8_t* w,
    const threadgroup T* xp,
    float scale,
    float bias,
    thread float out[RM]
) {
    if constexpr (BITS == 8 && N == 8) {
        // Unpack the 8-byte aligned weight chunk into two `float4` registers
        // (zero `wu[8]` stack alloca) and use vectorized 64-bit threadgroup
        // loads across all `RM` verify rows.
        const device uchar4* w4 = (const device uchar4*)w;
        const float4 w0 = float4(w4[0]);
        const float4 w1 = float4(w4[1]);
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < RM; ++m) {
            const threadgroup T* xm = xp + m * ROW_STRIDE;
            const float4 x0 = float4(*(const threadgroup vec<T, 4>*)xm);
            const float4 x1 = float4(*(const threadgroup vec<T, 4>*)(xm + 4));
            const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
            const float accum = metal::dot(x0, w0) + metal::dot(x1, w1);
            out[m] = scale * accum + bias * xsum;
        }
        return;
    }
    float wu[N];
    astro_hc_unpack_weights<N, BITS>(w, wu);
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < RM; ++m) {
        const threadgroup T* xm = xp + m * ROW_STRIDE;
        float accum = 0.0f;
        float xsum = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < N; i += 4) {
            const vec<T, 4> xv = *(const threadgroup vec<T, 4>*)(xm + i);
            const float x0 = float(xv[0]);
            const float x1 = float(xv[1]);
            const float x2 = float(xv[2]);
            const float x3 = float(xv[3]);
            xsum += x0 + x1 + x2 + x3;
            accum += x0 * wu[i] + x1 * wu[i + 1] + x2 * wu[i + 2] + x3 * wu[i + 3];
        }
        out[m] = scale * accum + bias * xsum;
    }
}

template <typename T, int BITS_D, int BITS_I, int GS_D, int GS_I, int K, int H, int R, int HC, int INJ, int INJ_ROW_OFFSET, int RPS>
METAL_FUNC void astro_hc_down_and_inject_slice(
    const threadgroup T* xs,
    const device uint32_t* down_w,
    const device T* down_s,
    const device T* down_b,
    const device uint32_t* inject_w,
    const device T* inject_s,
    const device T* inject_b,
    device float* pp,
    uint g,
    uint s,
    uint sg,
    uint lane
) {
    constexpr int KS = 4;
    constexpr int SLICE = K / KS;
    static_assert(SLICE % GS_D == 0 && SLICE % GS_I == 0, "HC stream slice must align to quantization group");
    constexpr int GROUPS_D = K / GS_D;
    constexpr int GROUPS_I = K / GS_I;
    constexpr int ROWS_TG = 8 * RPS;
    constexpr int NDG = R / ROWS_TG;
    const int ks = int(s);

    if (int(g) < NDG) {
        constexpr int PF = astro_hc_pack_factor<BITS_D>();
        constexpr int BP = astro_hc_bytes_per_pack<BITS_D>();
        constexpr int ROW_BYTES = K * BP / PF;
        constexpr int PPT = 2;
        constexpr int VPT = PF * PPT;
        constexpr int BLOCK = VPT * 32;
        constexpr int SCALE_STEP = GS_D / VPT;
        const int out_row = int(g) * ROWS_TG + int(sg) * RPS;
        const device uint8_t* wq = (const device uint8_t*)down_w
            + size_t(out_row) * size_t(ROW_BYTES) + size_t(ks) * size_t(SLICE * BP / PF)
            + size_t(lane) * size_t(PPT * BP);
        const device T* sp = down_s + size_t(out_row) * size_t(GROUPS_D)
            + size_t(ks) * size_t(SLICE / GS_D) + size_t(lane / uint(SCALE_STEP));
        const device T* bp = down_b + size_t(out_row) * size_t(GROUPS_D)
            + size_t(ks) * size_t(SLICE / GS_D) + size_t(lane / uint(SCALE_STEP));
        const threadgroup T* xp = xs + int(lane) * VPT;
        float result[RPS];
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < RPS; ++r) {
            result[r] = 0.0f;
        }
        float xv[VPT];
        constexpr int TAIL = SLICE % BLOCK;
        for (int k = 0; k < SLICE - TAIL; k += BLOCK) {
            float sum = astro_hc_load_vector_tg<T, VPT, BITS_D>(xp, xv);
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < RPS; ++r) {
                result[r] += astro_hc_qdot<VPT, BITS_D>(
                    wq + size_t(r) * size_t(ROW_BYTES), xv,
                    float(sp[size_t(r) * size_t(GROUPS_D)]),
                    float(bp[size_t(r) * size_t(GROUPS_D)]),
                    sum
                );
            }
            wq += BLOCK * BP / PF;
            sp += BLOCK / GS_D;
            bp += BLOCK / GS_D;
            xp += BLOCK;
        }
        if constexpr (TAIL > 0) {
            if (int(lane) * VPT < TAIL) {
                float sum = astro_hc_load_vector_tg<T, VPT, BITS_D>(xp, xv);
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < RPS; ++r) {
                    result[r] += astro_hc_qdot<VPT, BITS_D>(
                        wq + size_t(r) * size_t(ROW_BYTES), xv,
                        float(sp[size_t(r) * size_t(GROUPS_D)]),
                        float(bp[size_t(r) * size_t(GROUPS_D)]),
                        sum
                    );
                }
            }
        }
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < RPS; ++r) {
            float v = simd_sum(result[r]);
            if (lane == 0) {
                pp[out_row + r] = v;
            }
        }
    } else if (INJ != 0 && int(sg) < HC) {
        constexpr int PF = astro_hc_pack_factor<BITS_I>();
        constexpr int BP = astro_hc_bytes_per_pack<BITS_I>();
        constexpr int ROW_BYTES = K * BP / PF;
        constexpr int VPT = PF;
        constexpr int BLOCK = VPT * 32;
        constexpr int SCALE_STEP = GS_I / VPT;
        const int r = int(sg);
        const size_t inject_row = size_t(INJ_ROW_OFFSET + r);
        const device uint8_t* wq = (const device uint8_t*)inject_w
            + inject_row * size_t(ROW_BYTES) + size_t(ks) * size_t(SLICE * BP / PF)
            + size_t(lane) * size_t(BP);
        const device T* sp = inject_s + inject_row * size_t(GROUPS_I)
            + size_t(ks) * size_t(SLICE / GS_I) + size_t(lane / uint(SCALE_STEP));
        const device T* bp = inject_b + inject_row * size_t(GROUPS_I)
            + size_t(ks) * size_t(SLICE / GS_I) + size_t(lane / uint(SCALE_STEP));
        const threadgroup T* xp = xs + int(lane) * VPT;
        float result = 0.0f;
        float xv[VPT];
        constexpr int TAIL = SLICE % BLOCK;
        for (int k = 0; k < SLICE - TAIL; k += BLOCK) {
            float sum = astro_hc_load_vector_tg<T, VPT, BITS_I>(xp, xv);
            result += astro_hc_qdot<VPT, BITS_I>(wq, xv, float(sp[0]), float(bp[0]), sum);
            wq += BLOCK * BP / PF;
            sp += BLOCK / GS_I;
            bp += BLOCK / GS_I;
            xp += BLOCK;
        }
        if constexpr (TAIL > 0) {
            if (int(lane) * VPT < TAIL) {
                float sum = astro_hc_load_vector_tg<T, VPT, BITS_I>(xp, xv);
                result += astro_hc_qdot<VPT, BITS_I>(wq, xv, float(sp[0]), float(bp[0]), sum);
            }
        }
        float v = simd_sum(result);
        if (lane == 0) {
            pp[R + r] = v;
        }
    }
}
