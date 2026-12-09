// SPDX-License-Identifier: Apache-2.0
// Fused 1..16-row MoE shared expert gate + shared expert gate/up/SwiGLU +
// routed expert gate/up/SwiGLU using precomputed page-slot indices `rhs`.
// Used for 3..16-row verify windows and for partial `astro_expert_cache` tables
// where `rhs` carries remapped table slots rather than global expert ids.
//
// Attribution: adapted from oMLX `qwen35_moe_routed_decode.py` (Apache-2.0) and
// Apple MLX `quantized.h` (MIT).
//
// @header astro_family_qwen35_moe_decode_qmv.h
// @input x T
// @input rg_w uint32_t
// @input rg_s T
// @input rg_b T
// @input ru_w uint32_t
// @input ru_s T
// @input ru_b T
// @input rhs uint32_t
// @input sg_w uint32_t
// @input sg_s T
// @input sg_b T
// @input su_w uint32_t
// @input su_s T
// @input su_b T
// @input g_w uint32_t
// @input g_s T
// @input g_b T
// @output y T
// @template T typename
// @template K int
// @template NI int
// @template NS int
// @template TOPK int
// @template M int
// @template BITS_R int
// @template GS_R int
// @template FAST_R int
// @template BITS_S int
// @template GS_S int
// @template FAST_S int
// @template BITS_G int
// @template GS_G int
// @template FAST_G int
// @template NSG int
// @template RPS int
// @compile-with T=bfloat16_t K=2048 NI=512 NS=512 TOPK=8 M=3 BITS_R=4 GS_R=64 FAST_R=1 BITS_S=8 GS_S=128 FAST_S=1 BITS_G=8 GS_G=64 FAST_G=1 NSG=2 RPS=2
// @compile-with T=bfloat16_t K=2048 NI=512 NS=512 TOPK=8 M=4 BITS_R=4 GS_R=64 FAST_R=1 BITS_S=8 GS_S=128 FAST_S=1 BITS_G=8 GS_G=64 FAST_G=1 NSG=2 RPS=2
// @compile-with T=bfloat16_t K=2560 NI=640 NS=640 TOPK=10 M=1 BITS_R=4 GS_R=64 FAST_R=1 BITS_S=4 GS_S=64 FAST_S=1 BITS_G=4 GS_G=64 FAST_G=1 NSG=2 RPS=2
// @contract direct_mlx::fused_moe_decode
// @probe none, the model compares it with the composed steps when it loads (enable_fused_moe_decode)

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int ROWS = NSG * RPS;
    constexpr int YW = TOPK * NI + NS + 1;
    constexpr int SHARED_BLOCKS_ONE_ROW = NS / ROWS;
    constexpr bool SHARE_MULTI_M = (M > 1) && (M <= 4);
    constexpr int SHARED_TGS = SHARE_MULTI_M ? SHARED_BLOCKS_ONE_ROW : (M * SHARED_BLOCKS_ONE_ROW);
    const int tg_id = int(threadgroup_position_in_grid.y);

    if (tg_id < M) {
        const int window_row = tg_id;
        const device T* x_row = x + size_t(window_row) * size_t(K);
        device T* y_row = y + size_t(window_row) * size_t(YW);
        if (simd_gid == 0) {
            float result[2 * RPS];
            astro_qmv_rows<T, BITS_G, GS_G, FAST_G, K, 1, 0>(
                (const device uint8_t*)g_w, g_s, g_b, 0,
                (const device uint8_t*)g_w, g_s, g_b, 0,
                x_row, simd_lid, result
            );
            if (simd_lid == 0) {
                y_row[TOPK * NI + NS] = static_cast<T>(result[0]);
            }
        }
        return;
    }
    if (tg_id < M + SHARED_TGS) {
        if constexpr (SHARE_MULTI_M) {
            const int sb = tg_id - M;
            const int out_row = sb * ROWS + int(simd_gid) * RPS;
            float result_m[M][2 * RPS];
            astro_qmv_rows_multi_m<T, BITS_S, GS_S, FAST_S, K, RPS, RPS, M>(
                (const device uint8_t*)sg_w, sg_s, sg_b, size_t(out_row),
                (const device uint8_t*)su_w, su_s, su_b, size_t(out_row),
                x, simd_lid, result_m
            );
            for (int m = 0; m < M; ++m) {
                astro_swiglu_store<T, RPS>(
                    result_m[m],
                    y + size_t(m) * size_t(YW) + size_t(TOPK * NI + out_row),
                    simd_lid
                );
            }
        } else {
            const int sb = tg_id - M;
            const int window_row = sb % M;
            const int block_index = sb / M;
            const int out_row = block_index * ROWS + int(simd_gid) * RPS;
            const device T* x_row = x + size_t(window_row) * size_t(K);
            device T* y_row = y + size_t(window_row) * size_t(YW);
            float result[2 * RPS];
            astro_qmv_rows<T, BITS_S, GS_S, FAST_S, K, RPS, RPS>(
                (const device uint8_t*)sg_w, sg_s, sg_b, size_t(out_row),
                (const device uint8_t*)su_w, su_s, su_b, size_t(out_row),
                x_row, simd_lid, result
            );
            astro_swiglu_store<T, RPS>(result, y_row + size_t(TOPK * NI + out_row), simd_lid);
        }
        return;
    }
    const int rb = tg_id - (M + SHARED_TGS);
    const int window_row = rb % M;
    const int routed_b = rb / M;
    const int slot = routed_b / (NI / ROWS);
    const int out_row = (routed_b % (NI / ROWS)) * ROWS + int(simd_gid) * RPS;
    const device T* x_row = x + size_t(window_row) * size_t(K);
    const device uint32_t* rhs_row = rhs + size_t(window_row) * size_t(TOPK);
    device T* y_row = y + size_t(window_row) * size_t(YW);
    const size_t expert = size_t(rhs_row[slot]);
    const size_t expert_row = expert * size_t(NI) + size_t(out_row);
    float result[2 * RPS];
    astro_qmv_rows<T, BITS_R, GS_R, FAST_R, K, RPS, RPS>(
        (const device uint8_t*)rg_w, rg_s, rg_b, expert_row,
        (const device uint8_t*)ru_w, ru_s, ru_b, expert_row,
        x_row, simd_lid, result
    );
    astro_swiglu_store<T, RPS>(result, y_row + size_t(slot * NI + out_row), simd_lid);
