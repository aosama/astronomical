// SPDX-License-Identifier: Apache-2.0
// Shared-expert multi-row tiling helpers used by `moe_decode_gate_up`,
// `moe_decode_gate_up_topk`, and `moe_decode_shared_down`.

// Exact divisor of `row_count` in `{2, 3, 4}` used to tile shared-expert QMV
// across multiple rows without exceeding the 4-row register budget (must match
// `fused_moe_decode_plan::shared_expert_row_tile` in Rust).
constexpr int astro_shared_expert_row_tile(int row_count) {
    return (row_count <= 1) ? 1
        : ((row_count <= 4) ? row_count
        : ((row_count % 4 == 0) ? 4
        : ((row_count % 3 == 0) ? 3
        : ((row_count % 2 == 0) ? 2 : 1))));
}

template <typename T, int BITS, int W_BYTES, int VPT, int NA, int NB, int RM>
inline void astro_qmv_step_multi_m_fixed(
    const device uint8_t* wa, const device T* sa, const device T* ba,
    const device uint8_t* wb, const device T* sb, const device T* bb,
    int in_vec_size_w, int in_vec_size_g,
    const thread float x_thread[RM][VPT], const thread float x_sum[RM],
    thread float result[RM][NA + NB]
) {
    _Pragma("clang loop unroll(full)")
    for (int row = 0; row < NA + NB; ++row) {
        const bool is_a = row < NA;
        const int r = is_a ? row : row - NA;
        const device uint8_t* wl = (is_a ? wa : wb) + r * in_vec_size_w;
        const float s = float((is_a ? sa : sb)[r * in_vec_size_g]);
        const float b = float((is_a ? ba : bb)[r * in_vec_size_g]);
        if constexpr (BITS == 4) {
            // Vectorized 32-bit weight loads (2 loads for 8 bytes instead of 8
            // byte loads + shift/OR) preserving exact astro_qdot_n<4> rounding.
            constexpr int W_WORDS = W_BYTES / 4;
            const device uint32_t* w32 = (const device uint32_t*)wl;
            uint32_t words[W_WORDS];
            _Pragma("clang loop unroll(full)")
            for (int wi = 0; wi < W_WORDS; ++wi) {
                words[wi] = w32[wi];
            }
            constexpr int PAIRS = VPT / 4;
            _Pragma("clang loop unroll(full)")
            for (int m = 0; m < RM; ++m) {
                const thread float* xt = x_thread[m];
                float accum = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < PAIRS; ++i) {
                    const uint16_t p = uint16_t((words[i >> 1] >> ((i & 1) * 16)) & 0xFFFFu);
                    accum += xt[4 * i] * (p & 0x000f)
                        + xt[4 * i + 1] * (p & 0x00f0)
                        + xt[4 * i + 2] * (p & 0x0f00)
                        + xt[4 * i + 3] * (p & 0xf000);
                }
                result[m][row] += s * accum + x_sum[m] * b;
            }
        } else if constexpr (BITS == 8) {
            // Vectorized 32-bit `uchar4` weight loads for 8-bit shared experts
            // (eliminates `w_reg` stack alloca and cuts 8 byte loads to 2 loads).
            constexpr int W_QUADS = VPT / 4;
            const device uchar4* w4 = (const device uchar4*)wl;
            uchar4 quads[W_QUADS];
            _Pragma("clang loop unroll(full)")
            for (int qi = 0; qi < W_QUADS; ++qi) {
                quads[qi] = w4[qi];
            }
            _Pragma("clang loop unroll(full)")
            for (int m = 0; m < RM; ++m) {
                const thread float* xt = x_thread[m];
                float accum = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (int qi = 0; qi < W_QUADS; ++qi) {
                    accum += xt[4 * qi] * quads[qi].x;
                    accum += xt[4 * qi + 1] * quads[qi].y;
                    accum += xt[4 * qi + 2] * quads[qi].z;
                    accum += xt[4 * qi + 3] * quads[qi].w;
                }
                result[m][row] += s * accum + x_sum[m] * b;
            }
        } else {
            uint8_t w_reg[W_BYTES];
            _Pragma("clang loop unroll(full)")
            for (int bi = 0; bi < W_BYTES; ++bi) {
                w_reg[bi] = wl[bi];
            }
            _Pragma("clang loop unroll(full)")
            for (int m = 0; m < RM; ++m) {
                result[m][row] += astro_qdot_held_bytes_fixed<BITS, VPT>(w_reg, x_thread[m], s, b, x_sum[m]);
            }
        }
    }
}

template <typename T, int BITS, int W_BYTES, int VPT, int NA, int NB, int RM>
inline void astro_qmv_step_multi_m(
    const device uint8_t* wa, const device T* sa, const device T* ba,
    const device uint8_t* wb, const device T* sb, const device T* bb,
    int in_vec_size_w, int in_vec_size_g,
    const thread float x_thread[RM][VPT], const thread float x_sum[RM],
    int count, thread float result[RM][NA + NB]
) {
    #pragma unroll
    for (int row = 0; row < NA + NB; ++row) {
        const bool is_a = row < NA;
        const int r = is_a ? row : row - NA;
        const device uint8_t* wl = (is_a ? wa : wb) + r * in_vec_size_w;
        const float s = float((is_a ? sa : sb)[r * in_vec_size_g]);
        const float b = float((is_a ? ba : bb)[r * in_vec_size_g]);
        if constexpr (BITS == 4) {
            // Vectorized 32-bit weight loads (2 loads for 8 bytes instead of 8
            // byte loads + shift/OR) preserving exact astro_qdot_n<4> rounding.
            constexpr int W_WORDS = W_BYTES / 4;
            const device uint32_t* w32 = (const device uint32_t*)wl;
            uint32_t words[W_WORDS];
            #pragma unroll
            for (int wi = 0; wi < W_WORDS; ++wi) {
                words[wi] = w32[wi];
            }
            const int pairs = count / 4;
            #pragma unroll
            for (int m = 0; m < RM; ++m) {
                const thread float* xt = x_thread[m];
                float accum = 0.0f;
                for (int i = 0; i < pairs; ++i) {
                    const uint16_t p = uint16_t((words[i >> 1] >> ((i & 1) * 16)) & 0xFFFFu);
                    accum += xt[4 * i] * (p & 0x000f)
                        + xt[4 * i + 1] * (p & 0x00f0)
                        + xt[4 * i + 2] * (p & 0x0f00)
                        + xt[4 * i + 3] * (p & 0xf000);
                }
                result[m][row] += s * accum + x_sum[m] * b;
            }
        } else {
            uint8_t w_reg[W_BYTES];
            #pragma unroll
            for (int bi = 0; bi < W_BYTES; ++bi) {
                w_reg[bi] = wl[bi];
            }
            #pragma unroll
            for (int m = 0; m < RM; ++m) {
                result[m][row] += astro_qdot_held_bytes<BITS>(w_reg, x_thread[m], s, b, x_sum[m], count);
            }
        }
    }
}

// Multi-row shared-expert QMV with compile-time input row stride `X_STRIDE`,
// reusing every DRAM weight/scale/bias load across all `RM` verify rows
// (`RM = 2..4`), bit-identical to per-row `astro_qmv_rows` while cutting
// shared-expert DRAM reads by `RM`x with all accumulators kept in registers
// (issues #3092, #3174).
template <typename T, int BITS, int GS, int FAST, int K, int X_STRIDE, int NA, int NB, int RM>
METAL_FUNC void astro_qmv_rows_multi_m_strided(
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
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < RM; ++m) {
        _Pragma("clang loop unroll(full)")
        for (int row = 0; row < NA + NB; ++row) {
            result[m][row] = 0.0f;
        }
    }
    int k = 0;
    for (; k < (FAST ? K : K - BLOCK); k += BLOCK) {
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < RM; ++m) {
            x_sum[m] = astro_qmv_load_vector<T, BITS, VPT>(
                x_base + size_t(m) * size_t(X_STRIDE) + size_t(k + x_lane_offset), x_thread[m]);
        }
        astro_qmv_step_multi_m_fixed<T, BITS, W_BYTES, VPT, NA, NB, RM>(
            wa, sa, ba, wb, sb, bb, in_vec_size_w, in_vec_size_g, x_thread, x_sum, result);
        wa += BLOCK * BP / PF; wb += BLOCK * BP / PF;
        sa += BLOCK / GS; ba += BLOCK / GS; sb += BLOCK / GS; bb += BLOCK / GS;
    }
    if constexpr (!FAST) {
        const int remaining = clamp(int(K - k - x_lane_offset), 0, VPT);
        if (remaining > 0) {
            _Pragma("clang loop unroll(full)")
            for (int m = 0; m < RM; ++m) {
                x_sum[m] = astro_qmv_load_vector_safe<T, BITS, VPT>(
                    x_base + size_t(m) * size_t(X_STRIDE) + size_t(k + x_lane_offset),
                    x_thread[m], remaining);
            }
            astro_qmv_step_multi_m<T, BITS, W_BYTES, VPT, NA, NB, RM>(
                wa, sa, ba, wb, sb, bb, in_vec_size_w, in_vec_size_g, x_thread, x_sum, remaining, result);
        }
    }
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < RM; ++m) {
        _Pragma("clang loop unroll(full)")
        for (int row = 0; row < NA + NB; ++row) {
            result[m][row] = simd_sum(result[m][row]);
        }
    }
}

// Contiguous-row (`X_STRIDE == K`) specialization of `astro_qmv_rows_multi_m_strided`.
template <typename T, int BITS, int GS, int FAST, int K, int NA, int NB, int RM>
METAL_FUNC void astro_qmv_rows_multi_m(
    const device uint8_t* wa, const device T* sa, const device T* ba, size_t row_a,
    const device uint8_t* wb, const device T* sb, const device T* bb, size_t row_b,
    const device T* x_base, uint simd_lid, thread float result[RM][NA + NB]
) {
    astro_qmv_rows_multi_m_strided<T, BITS, GS, FAST, K, K, NA, NB, RM>(
        wa, sa, ba, row_a, wb, sb, bb, row_b, x_base, simd_lid, result);
}

template <typename T, int BITS_S, int GS_S, int FAST_S, int K, int NI, int NS, int TOPK, int M, int NSG, int RPS>
METAL_FUNC void astro_shared_expert_gate_up_swiglu(
    const device T* x,
    const device uint32_t* sg_w,
    const device T* sg_s,
    const device T* sg_b,
    const device uint32_t* su_w,
    const device T* su_s,
    const device T* su_b,
    device T* y,
    int shared_threadgroup_offset,
    uint simd_gid,
    uint simd_lid
) {
    constexpr int ROWS = NSG * RPS;
    // Pad row stride by 4 elements (shared gate at index `TOPK * NI + NS`,
    // 3 padding elements) so every row is 8-byte aligned for `vec<T, 4>` loads.
    constexpr int YW = TOPK * NI + NS + 4;
    constexpr int SHARE_TILE = astro_shared_expert_row_tile(M);
    constexpr int SHARE_ROW_TILES = M / SHARE_TILE;
    if constexpr (SHARE_TILE > 1) {
        const int row_tile_index = shared_threadgroup_offset % SHARE_ROW_TILES;
        const int block_index = shared_threadgroup_offset / SHARE_ROW_TILES;
        const int tile_row_base = row_tile_index * SHARE_TILE;
        const int output_row = block_index * ROWS + int(simd_gid) * RPS;
        float tile_projection_accumulators[SHARE_TILE][2 * RPS];
        astro_qmv_rows_multi_m<T, BITS_S, GS_S, FAST_S, K, RPS, RPS, SHARE_TILE>(
            (const device uint8_t*)sg_w, sg_s, sg_b, size_t(output_row),
            (const device uint8_t*)su_w, su_s, su_b, size_t(output_row),
            x + size_t(tile_row_base) * size_t(K), simd_lid, tile_projection_accumulators
        );
        _Pragma("clang loop unroll(full)")
        for (int tile_row_offset = 0; tile_row_offset < SHARE_TILE; ++tile_row_offset) {
            astro_swiglu_store<T, RPS>(
                tile_projection_accumulators[tile_row_offset],
                y + size_t(tile_row_base + tile_row_offset) * size_t(YW)
                    + size_t(TOPK * NI + output_row),
                simd_lid
            );
        }
    } else {
        const int window_row = shared_threadgroup_offset % M;
        const int block_index = shared_threadgroup_offset / M;
        const int output_row = block_index * ROWS + int(simd_gid) * RPS;
        const device T* x_row = x + size_t(window_row) * size_t(K);
        device T* y_row = y + size_t(window_row) * size_t(YW);
        float projection_accumulators[2 * RPS];
        astro_qmv_rows<T, BITS_S, GS_S, FAST_S, K, RPS, RPS>(
            (const device uint8_t*)sg_w, sg_s, sg_b, size_t(output_row),
            (const device uint8_t*)su_w, su_s, su_b, size_t(output_row),
            x_row, simd_lid, projection_accumulators
        );
        astro_swiglu_store<T, RPS>(
            projection_accumulators, y_row + size_t(TOPK * NI + output_row), simd_lid
        );
    }
}
