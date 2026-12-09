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
        for (int i = 0; i < VPT; i += 4) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
            x_thread[i] = float(x[i]);
            x_thread[i + 1] = float(x[i + 1]) / 16.0f;
            x_thread[i + 2] = float(x[i + 2]) / 256.0f;
            x_thread[i + 3] = float(x[i + 3]) / 4096.0f;
        }
    } else if constexpr (BITS == 5) {
        for (int i = 0; i < VPT; i += 8) {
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
        for (int i = 0; i < VPT; i += 4) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
            x_thread[i] = float(x[i]);
            x_thread[i + 1] = float(x[i + 1]) / 64.0f;
            x_thread[i + 2] = float(x[i + 2]) / 16.0f;
            x_thread[i + 3] = float(x[i + 3]) / 4.0f;
        }
    } else if constexpr (BITS == 8) {
        for (int i = 0; i < VPT; i++) {
            sum += float(x[i]);
            x_thread[i] = float(x[i]);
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
    for (int row = 0; row < NA + NB; row++) {
        result[row] = 0.0f;
    }
    int k = 0;
    for (; k < (FAST ? K : K - BLOCK); k += BLOCK) {
        float sum = astro_qmv_load_vector<T, BITS, VPT>(x, x_thread);
        for (int row = 0; row < NA + NB; row++) {
            const bool is_a = row < NA;
            const int r = is_a ? row : row - NA;
            const device uint8_t* wl = (is_a ? wa : wb) + r * in_vec_size_w;
            float s = float((is_a ? sa : sb)[r * in_vec_size_g]);
            float b = float((is_a ? ba : bb)[r * in_vec_size_g]);
            result[row] += astro_qdot_n<BITS>(wl, x_thread, s, b, sum, VPT);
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
    for (int row = 0; row < NA + NB; row++) {
        result[row] = simd_sum(result[row]);
    }
}

template <int BITS>
inline float astro_qdot_cached_bytes(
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

template <typename T, int BITS, int W_BYTES, int VPT, int NA, int NB, int RM>
inline void astro_qmv_step_multi_m(
    const device uint8_t* wa, const device T* sa, const device T* ba,
    const device uint8_t* wb, const device T* sb, const device T* bb,
    int in_vec_size_w, int in_vec_size_g,
    const thread float x_thread[RM][VPT], const thread float x_sum[RM],
    int count, thread float result[RM][NA + NB]
) {
    for (int row = 0; row < NA + NB; ++row) {
        const bool is_a = row < NA;
        const int r = is_a ? row : row - NA;
        const device uint8_t* wl = (is_a ? wa : wb) + r * in_vec_size_w;
        uint8_t w_reg[W_BYTES];
        #pragma unroll
        for (int bi = 0; bi < W_BYTES; ++bi) {
            w_reg[bi] = wl[bi];
        }
        const float s = float((is_a ? sa : sb)[r * in_vec_size_g]);
        const float b = float((is_a ? ba : bb)[r * in_vec_size_g]);
        for (int m = 0; m < RM; ++m) {
            result[m][row] += astro_qdot_cached_bytes<BITS>(w_reg, x_thread[m], s, b, x_sum[m], count);
        }
    }
}

// Multi-row shared-expert QMV reusing every DRAM weight/scale/bias load across
// all `RM` verify rows (`RM = 2..4`), bit-identical to per-row `astro_qmv_rows`
// while cutting shared-expert DRAM reads by `RM`x (issue #3092).
template <typename T, int BITS, int GS, int FAST, int K, int NA, int NB, int RM>
METAL_FUNC void astro_qmv_rows_multi_m(
    const device uint8_t* wa, const device T* sa, const device T* ba, size_t row_a,
    const device uint8_t* wb, const device T* sb, const device T* bb, size_t row_b,
    const device T* x_base, uint simd_lid, thread float result[RM][NA + NB]
) {
    constexpr int PF = astro_pack_factor<BITS>();
    constexpr int BP = astro_bytes_per_pack<BITS>();
    constexpr int PPT = astro_packs_per_thread<BITS, FAST>();
    constexpr int VPT = PF * PPT;
    constexpr int W_BYTES = PPT * BP;
    constexpr int BLOCK = VPT * 32;
    constexpr int SCALE_STEP = GS / VPT;
    constexpr int in_vec_size_w = K * BP / PF;
    constexpr int in_vec_size_g = K / GS;
    const int lane_w = int(simd_lid) * W_BYTES;
    const int lane_g = int(simd_lid) / SCALE_STEP;
    wa += row_a * size_t(in_vec_size_w) + lane_w;
    sa += row_a * size_t(in_vec_size_g) + lane_g;
    ba += row_a * size_t(in_vec_size_g) + lane_g;
    wb += row_b * size_t(in_vec_size_w) + lane_w;
    sb += row_b * size_t(in_vec_size_g) + lane_g;
    bb += row_b * size_t(in_vec_size_g) + lane_g;
    const int x_lane_offset = int(simd_lid) * VPT;
    float x_thread[RM][VPT];
    float x_sum[RM];
    for (int m = 0; m < RM; ++m) {
        for (int row = 0; row < NA + NB; ++row) {
            result[m][row] = 0.0f;
        }
    }
    int k = 0;
    for (; k < (FAST ? K : K - BLOCK); k += BLOCK) {
        for (int m = 0; m < RM; ++m) {
            x_sum[m] = astro_qmv_load_vector<T, BITS, VPT>(
                x_base + size_t(m) * size_t(K) + size_t(k + x_lane_offset), x_thread[m]);
        }
        astro_qmv_step_multi_m<T, BITS, W_BYTES, VPT, NA, NB, RM>(
            wa, sa, ba, wb, sb, bb, in_vec_size_w, in_vec_size_g, x_thread, x_sum, VPT, result);
        wa += BLOCK * BP / PF; wb += BLOCK * BP / PF;
        sa += BLOCK / GS; ba += BLOCK / GS; sb += BLOCK / GS; bb += BLOCK / GS;
    }
    if constexpr (!FAST) {
        const int remaining = clamp(int(K - k - x_lane_offset), 0, VPT);
        if (remaining > 0) {
            for (int m = 0; m < RM; ++m) {
                x_sum[m] = astro_qmv_load_vector_safe<T, BITS, VPT>(
                    x_base + size_t(m) * size_t(K) + size_t(k + x_lane_offset), x_thread[m], remaining);
            }
            astro_qmv_step_multi_m<T, BITS, W_BYTES, VPT, NA, NB, RM>(
                wa, sa, ba, wb, sb, bb, in_vec_size_w, in_vec_size_g, x_thread, x_sum, remaining, result);
        }
    }
    for (int m = 0; m < RM; ++m) {
        for (int row = 0; row < NA + NB; ++row) {
            result[m][row] = simd_sum(result[m][row]);
        }
    }
}

template <typename U>
inline U astro_mlx_sigmoid(U x) {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return (x < 0) ? y : 1 - y;
}

template <typename T, int RPS>
METAL_FUNC void astro_swiglu_store(thread const float* result, device T* yp, uint simd_lid) {
    if (simd_lid == 0) {
        for (int row = 0; row < RPS; row++) {
            T g = static_cast<T>(result[row]);
            T u = static_cast<T>(result[row + RPS]);
            T t = g * astro_mlx_sigmoid<T>(g);
            yp[row] = t * u;
        }
    }
}

template <typename T, int K, int R>
METAL_FUNC void astro_router_gemv_rows(
    const device T* mat,
    const device T* x,
    uint lane,
    thread float* result
) {
    for (int r = 0; r < R; r++) {
        result[r] = 0.0f;
    }
    for (int i = 0; i < K / 128; i++) {
        const int bn = int(lane) * 4 + i * 128;
        float v_coeff[4];
        for (int tn = 0; tn < 4; tn++) {
            v_coeff[tn] = static_cast<float>(x[bn + tn]);
        }
        for (int r = 0; r < R; r++) {
            const device T* wl = mat + size_t(r) * size_t(K) + bn;
            T inter[4];
            for (int tn = 0; tn < 4; tn++) {
                inter[tn] = wl[tn];
            }
            for (int tn = 0; tn < 4; tn++) {
                result[r] += inter[tn] * v_coeff[tn];
            }
        }
    }
    for (int r = 0; r < R; r++) {
        for (ushort sn = 16; sn >= 1; sn >>= 1) {
            result[r] += simd_shuffle_down(result[r], sn);
        }
    }
}

template <typename T, int TOPK, int NORMALIZE>
METAL_FUNC void astro_router_topk_store(
    thread const float* sel_p,
    thread const uint* sel_i,
    uint lane,
    device uint32_t* indices,
    device T* scores
) {
    if (lane == 0) {
        if constexpr (NORMALIZE == 1) {
            float total = 0.0f;
            for (uint j = 0; j < uint(TOPK); ++j) {
                total += sel_p[j];
            }
            const float denom = float(static_cast<T>(total));
            for (uint j = 0; j < uint(TOPK); ++j) {
                indices[j] = sel_i[j];
                scores[j] = static_cast<T>(sel_p[j] / denom);
            }
        } else {
            for (uint j = 0; j < uint(TOPK); ++j) {
                indices[j] = sel_i[j];
                scores[j] = static_cast<T>(sel_p[j]);
            }
        }
    }
}

template <typename T, int NE>
METAL_FUNC void astro_router_softmax_row(
    const device T* logits,
    uint lane,
    thread float* vals
) {
    constexpr int S = NE / 128;
    float ld[S][4];
    for (int s = 0; s < S; s++) {
        for (int i = 0; i < 4; i++) {
            ld[s][i] = float(logits[(s * 32 + int(lane)) * 4 + i]);
        }
    }
    float lane_max = -metal::numeric_limits<float>::infinity();
    for (int s = 0; s < S; s++) {
        float m = -metal::numeric_limits<float>::max();
        for (int i = 0; i < 4; i++) {
            m = (m < ld[s][i]) ? ld[s][i] : m;
        }
        m = simd_max(m);
        lane_max = (int(lane) == s) ? m : lane_max;
    }
    const float maxval = simd_max(lane_max);
    float lane_sum = 0.0f;
    for (int s = 0; s < S; s++) {
        float n = 0.0f;
        for (int i = 0; i < 4; i++) {
            const float e = metal::fast::exp(ld[s][i] - maxval);
            ld[s][i] = e;
            n += e;
        }
        n = simd_sum(n);
        lane_sum = (int(lane) == s) ? n : lane_sum;
    }
    const float normalizer = 1.0f / simd_sum(lane_sum);
    for (int s = 0; s < S; s++) {
        for (int i = 0; i < 4; i++) {
            vals[s * 4 + i] = float(static_cast<T>(ld[s][i] * normalizer));
        }
    }
}

template <typename T, int NE>
struct astro_router_topk {
    enum : uint { PER = uint(NE) / 32 };

    static METAL_FUNC void select(
        thread const float* vals,
        thread bool* taken,
        uint lane,
        thread float& p,
        thread uint& idx
    ) {
        float best = -INFINITY;
        uint best_i = uint(NE);
        uint best_k = 0;
        for (uint k = 0; k < PER; ++k) {
            if (!taken[k] && vals[k] >= best) {
                best = vals[k];
                best_i = ((k / 4) * 32 + lane) * 4 + (k % 4);
                best_k = k;
            }
        }
        float gbest = simd_max(best);
        uint cand = (best == gbest) ? best_i : 0u;
        uint gbest_i = simd_max(cand);
        if (best == gbest && best_i == gbest_i) {
            taken[best_k] = true;
        }
        p = gbest;
        idx = gbest_i;
    }

    static METAL_FUNC uint nth(const device T* logits, uint lane, int n) {
        float vals[PER];
        astro_router_softmax_row<T, NE>(logits, lane, vals);
        bool taken[PER];
        for (uint k = 0; k < PER; ++k) {
            taken[k] = false;
        }
        float p = 0.0f;
        uint idx = uint(NE);
        for (int j = 0; j <= n; ++j) {
            select(vals, taken, lane, p, idx);
        }
        return idx;
    }

    template <int TOPK, int NORMALIZE>
    static METAL_FUNC void write(
        const device T* logits,
        uint lane,
        device uint32_t* indices,
        device T* scores
    ) {
        float vals[PER];
        astro_router_softmax_row<T, NE>(logits, lane, vals);
        bool taken[PER];
        for (uint k = 0; k < PER; ++k) {
            taken[k] = false;
        }
        float sel_p[TOPK];
        uint sel_i[TOPK];
        for (int j = 0; j < TOPK; ++j) {
            select(vals, taken, lane, sel_p[j], sel_i[j]);
        }
        astro_router_topk_store<T, TOPK, NORMALIZE>(sel_p, sel_i, lane, indices, scores);
    }
};

template <int NE>
struct astro_router_topk<bfloat16_t, NE> {
    enum : uint { PER = uint(NE) / 32 };

    static METAL_FUNC void keys(const device bfloat16_t* logits, uint lane, thread uint* key) {
        float vals[PER];
        astro_router_softmax_row<bfloat16_t, NE>(logits, lane, vals);
        for (uint k = 0; k < PER; ++k) {
            const uint expert = ((k / 4) * 32 + lane) * 4 + (k % 4);
            key[k] = metal::isnan(vals[k])
                ? 0u
                : ((((as_type<uint>(vals[k]) >> 16) + 1u) << 16) | expert);
        }
    }

    static METAL_FUNC void top3(thread const uint* key, uint below, thread uint* head) {
        uint a = 0u, b = 0u, c = 0u;
        for (uint k = 0; k < PER; ++k) {
            const uint v = key[k] < below ? key[k] : 0u;
            const bool ga = v > a, gb = v > b, gc = v > c;
            c = gb ? b : (gc ? v : c);
            b = ga ? a : (gb ? v : b);
            a = ga ? v : a;
        }
        head[0] = a;
        head[1] = b;
        head[2] = c;
    }

    static METAL_FUNC uint step(thread const uint* key, thread uint* head, thread int& left) {
        const uint sel = simd_max(head[0]);
        if (sel != 0u && head[0] == sel) {
            head[0] = head[1];
            head[1] = head[2];
            head[2] = 0u;
            if (--left == 0) {
                top3(key, sel, head);
                left = 3;
            }
        }
        return sel;
    }

    static METAL_FUNC uint nth(const device bfloat16_t* logits, uint lane, int n) {
        uint key[PER];
        keys(logits, lane, key);
        uint head[3];
        top3(key, 0xffffffffu, head);
        int left = 3;
        uint sel = 0u;
        for (int j = 0; j <= n; ++j) {
            sel = step(key, head, left);
        }
        return sel == 0u ? uint(NE) : (sel & 0xffffu);
    }

    template <int TOPK, int NORMALIZE>
    static METAL_FUNC void write(
        const device bfloat16_t* logits,
        uint lane,
        device uint32_t* indices,
        device bfloat16_t* scores
    ) {
        uint key[PER];
        keys(logits, lane, key);
        uint head[3];
        top3(key, 0xffffffffu, head);
        int left = 3;
        float sel_p[TOPK];
        uint sel_i[TOPK];
        for (int j = 0; j < TOPK; ++j) {
            const uint sel = step(key, head, left);
            sel_p[j] = sel == 0u ? -INFINITY : as_type<float>(((sel >> 16) - 1u) << 16);
            sel_i[j] = sel == 0u ? uint(NE) : (sel & 0xffffu);
        }
        astro_router_topk_store<bfloat16_t, TOPK, NORMALIZE>(sel_p, sel_i, lane, indices, scores);
    }
};
