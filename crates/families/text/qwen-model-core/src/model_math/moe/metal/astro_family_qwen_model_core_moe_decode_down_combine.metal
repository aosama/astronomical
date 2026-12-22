// SPDX-License-Identifier: Apache-2.0
// Fused 1..16-row MoE routed down projection + optional inline or pre-tiled
// shared expert down projection + score-weighted reduction + gated shared
// expert combine in one Metal launch (issue #3174).
//
// When `USE_PRECOMPUTED_SHARED == 1`, `NPART == TOPK` (e.g., 8 power-of-2
// simdgroups) and the shared-expert down output is read directly from the
// L2-resident `[M, N]` buffer computed by `moe_decode_shared_down` (which
// tiles `shared_expert_down_projection` across `SHARE_TILE` rows). When `0`,
// `NPART == TOPK + 1` computes the shared expert inline (`M = 1, 5, 7, ...`).
//
// Matches MLX's one-row `col_reduce_small` reduction order and `Sigmoid`
// rounding bit for bit. `rd_w/rd_s/rd_b` are bound as 1-expert offset-0 views
// over the stacked resident expert buffers to avoid MLX's 50 MB command-buffer
// commit cap per layer.
//
// Attribution: adapted from oMLX `qwen35_moe_routed_decode.py` (Apache-2.0) and
// Apple MLX `quantized.h` (MIT).
//
// @header astro_family_qwen_model_core_moe_decode_qmv.h
// @input x T
// @input rd_w uint32_t
// @input rd_s T
// @input rd_b T
// @input sd_w uint32_t
// @input sd_s T
// @input sd_b T
// @input rhs uint32_t
// @input scores T
// @input shared_down T may-be-small
// @output y T
// @template T typename
// @template K int
// @template KS int
// @template N int
// @template TOPK int
// @template M int
// @template BITS_R int
// @template GS_R int
// @template FAST_R int
// @template BITS_S int
// @template GS_S int
// @template FAST_S int
// @template NPART int
// @template RPS int
// @template USE_PRECOMPUTED_SHARED int
// @compile-with T=bfloat16_t K=512 KS=512 N=2048 TOPK=8 M=1 BITS_R=4 GS_R=64 FAST_R=1 BITS_S=8 GS_S=128 FAST_S=1 NPART=9 RPS=4 USE_PRECOMPUTED_SHARED=0
// @compile-with T=bfloat16_t K=512 KS=512 N=2048 TOPK=8 M=4 BITS_R=4 GS_R=64 FAST_R=1 BITS_S=8 GS_S=128 FAST_S=1 NPART=8 RPS=8 USE_PRECOMPUTED_SHARED=1
// @compile-with T=bfloat16_t K=512 KS=512 N=2048 TOPK=8 M=8 BITS_R=5 GS_R=64 FAST_R=1 BITS_S=8 GS_S=64 FAST_S=1 NPART=8 RPS=8 USE_PRECOMPUTED_SHARED=1
// @compile-with T=half K=512 KS=512 N=2048 TOPK=8 M=4 BITS_R=4 GS_R=64 FAST_R=1 BITS_S=8 GS_S=128 FAST_S=1 NPART=8 RPS=8 USE_PRECOMPUTED_SHARED=1
// @compile-with T=bfloat16_t K=640 KS=640 N=2560 TOPK=10 M=1 BITS_R=4 GS_R=64 FAST_R=0 BITS_S=4 GS_S=64 FAST_S=0 NPART=11 RPS=2 USE_PRECOMPUTED_SHARED=0
// @compile-with T=bfloat16_t K=640 KS=640 N=2560 TOPK=10 M=4 BITS_R=4 GS_R=64 FAST_R=0 BITS_S=4 GS_S=64 FAST_S=0 NPART=10 RPS=4 USE_PRECOMPUTED_SHARED=1
// @contract direct_mlx::fused_moe_decode
// @probe none, the model compares it with the composed steps when it loads (enable_fused_moe_decode)

    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int window_row = int(tid.y) % M;
    const int out_row = (int(tid.y) / M) * RPS;
    const int slot = int(simd_gid);
    threadgroup T part[NPART * RPS];
    float result[RPS];

    const device T* x_row = x + size_t(window_row) * size_t(TOPK * K + KS + 4);
    const device uint32_t* rhs_row = rhs + size_t(window_row) * size_t(TOPK);
    const device T* scores_row = scores + size_t(window_row) * size_t(TOPK);
    device T* y_row = y + size_t(window_row) * size_t(N);

    if constexpr (USE_PRECOMPUTED_SHARED == 0) {
        if (slot == TOPK) {
            astro_qmv_rows<T, BITS_S, GS_S, FAST_S, KS, RPS, 0>(
                (const device uint8_t*)sd_w, sd_s, sd_b, size_t(out_row),
                (const device uint8_t*)sd_w, sd_s, sd_b, size_t(out_row),
                x_row + size_t(TOPK * K), simd_lid, result
            );
        } else {
            const size_t expert = size_t(rhs_row[slot]);
            const size_t expert_row = expert * size_t(N) + size_t(out_row);
            astro_qmv_rows<T, BITS_R, GS_R, FAST_R, K, RPS, 0>(
                (const device uint8_t*)rd_w, rd_s, rd_b, expert_row,
                (const device uint8_t*)rd_w, rd_s, rd_b, expert_row,
                x_row + size_t(slot * K), simd_lid, result
            );
        }
    } else {
        const size_t expert = size_t(rhs_row[slot]);
        const size_t expert_row = expert * size_t(N) + size_t(out_row);
        astro_qmv_rows<T, BITS_R, GS_R, FAST_R, K, RPS, 0>(
            (const device uint8_t*)rd_w, rd_s, rd_b, expert_row,
            (const device uint8_t*)rd_w, rd_s, rd_b, expert_row,
            x_row + size_t(slot * K), simd_lid, result
        );
    }
    if (simd_lid == 0u) {
        _Pragma("clang loop unroll(full)")
        for (int row = 0; row < RPS; row++) {
            part[slot * RPS + row] = static_cast<T>(result[row]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u && int(simd_lid) < RPS) {
        const int h = out_row + int(simd_lid);
        T lane[8];
        _Pragma("clang loop unroll(full)")
        for (int l = 0; l < 8; ++l) {
            lane[l] = T(0.0f);
        }
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < TOPK; ++j) {
            const T p = T(float(part[j * RPS + int(simd_lid)]) * float(scores_row[j]));
            lane[j % 8] = T(float(p) + float(lane[j % 8]));
        }
        T acc = lane[0];
        _Pragma("clang loop unroll(full)")
        for (int l = 1; l < 8; ++l) {
            acc = T(float(lane[l]) + float(acc));
        }
        const T gate_val = x_row[TOPK * K + KS];
        T sg;
        if constexpr (metal::is_same<T, half>::value) {
            sg = astro_mlx_sigmoid<T>(gate_val);
        } else {
            const float g = float(gate_val);
            const T e = T(1.0f + float(T(metal::precise::exp(metal::abs(g)))));
            const T sy = T(metal::precise::divide(1.0f, float(e)));
            sg = g < 0.0f ? sy : T(1.0f - float(sy));
        }
        T shared_val;
        if constexpr (USE_PRECOMPUTED_SHARED != 0) {
            shared_val = shared_down[size_t(window_row) * size_t(N) + size_t(h)];
        } else {
            shared_val = part[TOPK * RPS + int(simd_lid)];
        }
        const T sh = T(float(sg) * float(shared_val));
        y_row[h] = T(float(acc) + float(sh));
    }
