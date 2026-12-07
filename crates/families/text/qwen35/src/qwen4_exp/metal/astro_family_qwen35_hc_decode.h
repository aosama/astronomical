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
        for (int i = 0; i < N; i += 4) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
            xt[i] = float(x[i]);
            xt[i + 1] = float(x[i + 1]) / 16.0f;
            xt[i + 2] = float(x[i + 2]) / 256.0f;
            xt[i + 3] = float(x[i + 3]) / 4096.0f;
        }
    } else if constexpr (BITS == 5) {
        for (int i = 0; i < N; i += 8) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3])
                + float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
            xt[i] = float(x[i]);
            xt[i + 1] = float(x[i + 1]) / 32.0f;
            xt[i + 2] = float(x[i + 2]) / 4.0f;
            xt[i + 3] = float(x[i + 3]) / 128.0f;
            xt[i + 4] = float(x[i + 4]) / 16.0f;
            xt[i + 5] = float(x[i + 5]) / 2.0f;
            xt[i + 6] = float(x[i + 6]) / 64.0f;
            xt[i + 7] = float(x[i + 7]) / 8.0f;
        }
    } else if constexpr (BITS == 6) {
        for (int i = 0; i < N; i += 4) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
            xt[i] = float(x[i]);
            xt[i + 1] = float(x[i + 1]) / 64.0f;
            xt[i + 2] = float(x[i + 2]) / 16.0f;
            xt[i + 3] = float(x[i + 3]) / 4.0f;
        }
    } else if constexpr (BITS == 8) {
        for (int i = 0; i < N; ++i) {
            sum += float(x[i]);
            xt[i] = float(x[i]);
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
        const device uint16_t* ws = (const device uint16_t*)w;
        for (int i = 0; i < N / 4; ++i) {
            accum +=
                (xt[4 * i] * (ws[i] & 0x000f)
                 + xt[4 * i + 1] * (ws[i] & 0x00f0)
                 + xt[4 * i + 2] * (ws[i] & 0x0f00)
                 + xt[4 * i + 3] * (ws[i] & 0xf000));
        }
    } else if constexpr (BITS == 5) {
        for (int i = 0; i < N / 8; ++i) {
            const thread float* x_chunk = xt + 8 * i;
            const device uint8_t* w_chunk = w + 5 * i;
            accum += (w_chunk[0] & 0x1f) * x_chunk[0];
            accum += (w_chunk[0] & 0xe0) * x_chunk[1];
            accum += (w_chunk[1] & 0x03) * (x_chunk[1] * 256.0f);
            accum += (w_chunk[1] & 0x7c) * x_chunk[2];
            accum += (w_chunk[1] & 0x80) * x_chunk[3];
            accum += (w_chunk[2] & 0x0f) * (x_chunk[3] * 256.0f);
            accum += (w_chunk[2] & 0xf0) * x_chunk[4];
            accum += (w_chunk[3] & 0x01) * (x_chunk[4] * 256.0f);
            accum += (w_chunk[3] & 0x3e) * x_chunk[5];
            accum += (w_chunk[3] & 0xc0) * x_chunk[6];
            accum += (w_chunk[4] & 0x07) * (x_chunk[6] * 256.0f);
            accum += (w_chunk[4] & 0xf8) * x_chunk[7];
        }
    } else if constexpr (BITS == 6) {
        for (int i = 0; i < N / 4; ++i) {
            const thread float* x_chunk = xt + 4 * i;
            const device uint8_t* w_chunk = w + 3 * i;
            accum += (w_chunk[0] & 0x3f) * x_chunk[0];
            accum += (w_chunk[0] & 0xc0) * x_chunk[1];
            accum += (w_chunk[1] & 0x0f) * (x_chunk[1] * 256.0f);
            accum += (w_chunk[1] & 0xf0) * x_chunk[2];
            accum += (w_chunk[2] & 0x03) * (x_chunk[2] * 256.0f);
            accum += (w_chunk[2] & 0xfc) * x_chunk[3];
        }
    } else if constexpr (BITS == 8) {
        for (int i = 0; i < N; ++i) {
            accum += xt[i] * w[i];
        }
    }
    return scale * accum + sum * bias;
}

template <int N, int BITS>
inline void astro_hc_unpack_weights(const device uint8_t* w, thread float* wu) {
    if constexpr (BITS == 4) {
        const device uint16_t* ws = (const device uint16_t*)w;
        for (int i = 0; i < N / 4; ++i) {
            const uint16_t packed = ws[i];
            wu[4 * i] = float(packed & 0x000fu);
            wu[4 * i + 1] = float((packed >> 4) & 0x000fu);
            wu[4 * i + 2] = float((packed >> 8) & 0x000fu);
            wu[4 * i + 3] = float((packed >> 12) & 0x000fu);
        }
    } else if constexpr (BITS == 5) {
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
        for (int i = 0; i < N; ++i) {
            wu[i] = float(w[i]);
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
    float wu[N];
    astro_hc_unpack_weights<N, BITS>(w, wu);
    for (int m = 0; m < RM; ++m) {
        const threadgroup T* xm = xp + m * ROW_STRIDE;
        float accum = 0.0f;
        float xsum = 0.0f;
        for (int i = 0; i < N; ++i) {
            const float xi = float(xm[i]);
            xsum += xi;
            accum += xi * wu[i];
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
        for (int r = 0; r < RPS; ++r) {
            result[r] = 0.0f;
        }
        float xv[VPT];
        constexpr int TAIL = SLICE % BLOCK;
        for (int k = 0; k < SLICE - TAIL; k += BLOCK) {
            float sum = astro_hc_load_vector_tg<T, VPT, BITS_D>(xp, xv);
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
