// SPDX-License-Identifier: Apache-2.0
// M5 NAX fused multi-row hyper-connection Launch 2 (`up_mix_nax`, #3702):
// reduces split-K `parts[M, KS, R + HC]`, applies `silu(v / HC)` and
// `2 * sigmoid(v / HC)`, multiplies `acts[M, R] @ up_w[4 * 32, R]^T` via
// register-to-register M5 NAX `matmul2d(16, 32, 16)` (4 simdgroups = 4 lanes
// x 32 hidden channels = 64 threadgroups at H = 2048), and fuses
// `mean_l(sigmoid(gate) * xn)` into `mixed[1, M, H]` in one launch.
//
// Zero weight staging in SRAM, zero barriers inside the K loop (only 2
// barriers total), 7 KiB SRAM at M = 8, and 0 B `-O2` array `alloca`.
//
// @header astro_primitive_matrix_unit_tensor_ops.h astro_family_qwen4_flash_next_hc_decode_nax.h
// @input xn T
// @input parts float
// @input up_w uint32_t
// @input up_s T
// @input up_b T
// @output mixed T
// @output inj T
// @template T typename
// @template BITS_U int
// @template GS_U int
// @template K int
// @template R int
// @template HC int
// @template H int
// @template INJ int
// @template KS int
// @template M int
// @compile-with T=bfloat16_t BITS_U=8 GS_U=64 K=8192 R=256 HC=4 H=2048 INJ=1 KS=4 M=8
// @compile-with T=bfloat16_t BITS_U=8 GS_U=64 K=8192 R=256 HC=4 H=2048 INJ=1 KS=8 M=8
// @compile-with T=bfloat16_t BITS_U=8 GS_U=64 K=8192 R=256 HC=4 H=2048 INJ=1 KS=16 M=8
// @compile-with T=bfloat16_t BITS_U=8 GS_U=64 K=8192 R=256 HC=4 H=2048 INJ=1 KS=2 M=8
// @compile-with T=bfloat16_t BITS_U=8 GS_U=64 K=8192 R=256 HC=4 H=2048 INJ=1 KS=4 M=4
// @compile-with T=bfloat16_t BITS_U=8 GS_U=64 K=8192 R=256 HC=4 H=2048 INJ=1 KS=4 M=16
// @compile-with T=bfloat16_t BITS_U=8 GS_U=64 K=8192 R=256 HC=4 H=2048 INJ=0 KS=4 M=4
// @compile-with T=bfloat16_t BITS_U=4 GS_U=64 K=10240 R=256 HC=4 H=2560 INJ=1 KS=4 M=4
// @compile-with T=bfloat16_t BITS_U=5 GS_U=64 K=2048 R=128 HC=4 H=512 INJ=1 KS=4 M=4
// @compile-with T=bfloat16_t BITS_U=6 GS_U=64 K=2048 R=128 HC=4 H=512 INJ=1 KS=4 M=4
// @compile-with T=bfloat16_t BITS_U=8 GS_U=32 K=2048 R=128 HC=4 H=512 INJ=1 KS=4 M=4
// @compile-with T=half BITS_U=8 GS_U=64 K=2048 R=128 HC=4 H=512 INJ=1 KS=4 M=4
// @contract direct_mlx::fused_lane_mixing
// @probe none, the model compares it with the composed steps when it loads (proven_hc_decode_kernels)

    constexpr int BK = 128;
    constexpr int HB = 32;
    constexpr int PR = R + HC;
    constexpr int GROUPS_R = R / GS_U;
    constexpr int ROW_WORDS_U = (R / 32) * BITS_U;
    constexpr bool HAS_HI_ROWS = (M > 8);
    constexpr float INV_HC = 1.0f / float(HC);

    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup; // 0..3 == residual lane s
    const ushort simd_lane_id = thread_index_in_simdgroup;
    const int h0 = int(threadgroup_position_in_grid.y) * HB;

    threadgroup T acts[M * R];
    threadgroup float out_sram[(HC - 1) * M * HB];

    // 1. Reduce split-K partials across KS slices into `acts[0..M-1, 0..R-1]`
    //    and write `inj[0..M-1, 0..HC-1]` from threadgroup 0.
    for (int idx = int(tid); idx < M * R; idx += 128) {
        const int row = idx / R;
        const int col = idx % R;
        const device float* pp = parts + size_t(row) * size_t(KS) * size_t(PR) + size_t(col);
        float sum = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (int ks = 0; ks < KS; ++ks) {
            sum += pp[size_t(ks) * size_t(PR)];
        }
        const float scaled = sum * INV_HC;
        acts[row * R + col] = static_cast<T>(scaled / (1.0f + metal::exp(-scaled)));
    }
    if (INJ != 0 && threadgroup_position_in_grid.y == 0u) {
        for (int idx = int(tid); idx < M * HC; idx += 128) {
            const int row = idx / HC;
            const int lane_idx = idx % HC;
            const device float* pp =
                parts + size_t(row) * size_t(KS) * size_t(PR) + size_t(R + lane_idx);
            float sum = 0.0f;
            for (int ks = 0; ks < KS; ++ks) {
                sum += pp[size_t(ks) * size_t(PR)];
            }
            const float scaled = sum * INV_HC;
            inj[size_t(row) * size_t(HC) + size_t(lane_idx)] =
                static_cast<T>(2.0f / (1.0f + metal::exp(-scaled)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Register-to-register M5 NAX `acts[M, R] @ up_w[sg, h0..h0+31]^T`.
    const short2 coord = astro_hc_nax_coord(simd_lane_id);
    const int fn = int(coord.x);
    const int fm = int(coord.y);
    const int k_lane = 8 * fn;
    const bool has_lo = (fm < M);
    const bool has_hi = HAS_HI_ROWS && (fm + 8 < M);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto ct_a = mma_op.template get_left_input_cooperative_tensor<T, T, float>();
    auto ct_b = mma_op.template get_right_input_cooperative_tensor<T, T, float>();
    auto ct_c = mma_op.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(ct_a)>,
        remove_addrspace_t<decltype(ct_b)>,
        float
    >();
    const int acc_cap = ct_c.get_capacity();
    for (int e = 0; e < acc_cap; ++e) {
        ct_c[e] = 0.0f;
    }

    const size_t lane_row_base = size_t(sg) * size_t(H) + size_t(h0);
    const size_t base_row = lane_row_base + size_t(fm);
    const device uint32_t* w_base = up_w + base_row * size_t(ROW_WORDS_U);
    const device T* s_base = up_s + base_row * size_t(GROUPS_R);
    const device T* b_base = up_b + base_row * size_t(GROUPS_R);

    for (int k = 0; k < R; k += BK) {
        const size_t word_off = size_t((k + k_lane) / 32) * size_t(BITS_U);
        const size_t grp = size_t((k + k_lane) / GS_U);
        const float s00 = float(s_base[grp]);
        const float b00 = float(b_base[grp]);
        const float s01 = float(s_base[size_t(8) * size_t(GROUPS_R) + grp]);
        const float b01 = float(b_base[size_t(8) * size_t(GROUPS_R) + grp]);
        const float s10 = float(s_base[size_t(16) * size_t(GROUPS_R) + grp]);
        const float b10 = float(b_base[size_t(16) * size_t(GROUPS_R) + grp]);
        const float s11 = float(s_base[size_t(24) * size_t(GROUPS_R) + grp]);
        const float b11 = float(b_base[size_t(24) * size_t(GROUPS_R) + grp]);
        if constexpr (BITS_U == 8) {
            _Pragma("clang loop unroll(full)")
            for (int half_step = 0; half_step < 2; ++half_step) {
                const int x_off = k + k_lane + half_step * 16;
                const size_t w_off = word_off + size_t(half_step * 4);
                AstroHcNaxActHalf<T> x_lo;
                AstroHcNaxActHalf<T> x_hi;
                if (has_lo) {
                    astro_hc_nax_load_act_half_tg(acts + fm * R + x_off, x_lo);
                } else {
                    astro_hc_nax_zero_act_half(x_lo);
                }
                if constexpr (HAS_HI_ROWS) {
                    if (has_hi) {
                        astro_hc_nax_load_act_half_tg(acts + (fm + 8) * R + x_off, x_hi);
                    } else {
                        astro_hc_nax_zero_act_half(x_hi);
                    }
                }
                AstroHcNax8BitHalf w00, w01, w10, w11;
                astro_hc_nax_load_8bit_half(w_base + w_off, w00);
                astro_hc_nax_load_8bit_half(w_base + size_t(8) * size_t(ROW_WORDS_U) + w_off, w01);
                astro_hc_nax_load_8bit_half(w_base + size_t(16) * size_t(ROW_WORDS_U) + w_off, w10);
                astro_hc_nax_load_8bit_half(w_base + size_t(24) * size_t(ROW_WORDS_U) + w_off, w11);
                astro_hc_nax_mma_8bit_64<T, HAS_HI_ROWS, true>(
                    x_lo, x_hi,
                    w00, w01, w10, w11,
                    s00, b00, s01, b01, s10, b10, s11, b11,
                    true,
                    mma_op, ct_a, ct_b, ct_c
                );
            }
        } else {
            AstroHcNaxActRow<T> x_lo;
            AstroHcNaxActRow<T> x_hi;
            if (has_lo) {
                astro_hc_nax_load_act_tg(acts + fm * R + k + k_lane, x_lo);
            } else {
                astro_hc_nax_zero_act(x_lo);
            }
            if constexpr (HAS_HI_ROWS) {
                if (has_hi) {
                    astro_hc_nax_load_act_tg(acts + (fm + 8) * R + k + k_lane, x_hi);
                } else {
                    astro_hc_nax_zero_act(x_hi);
                }
            }
            AstroHcNaxWordPacket<BITS_U> w00, w01, w10, w11;
            astro_hc_nax_load_words<BITS_U>(w_base + word_off, w00);
            astro_hc_nax_load_words<BITS_U>(w_base + size_t(8) * size_t(ROW_WORDS_U) + word_off, w01);
            astro_hc_nax_load_words<BITS_U>(w_base + size_t(16) * size_t(ROW_WORDS_U) + word_off, w10);
            astro_hc_nax_load_words<BITS_U>(w_base + size_t(24) * size_t(ROW_WORDS_U) + word_off, w11);
            astro_hc_nax_mma_128<T, BITS_U, HAS_HI_ROWS, true>(
                x_lo, x_hi,
                w00, w01, w10, w11,
                s00, b00, s01, b01, s10, b10, s11, b11,
                true,
                mma_op, ct_a, ct_b, ct_c
            );
        }
    }

    // 3. Evaluate `sigmoid(gate) * xn` in registers across all 4 lanes in
    //    parallel, then reduce lanes 1..3 into lane 0 via `out_sram`.
    float4 v0_lo = float4(0.0f);
    float4 v1_lo = float4(0.0f);
    float4 v0_hi = float4(0.0f);
    float4 v1_hi = float4(0.0f);
    if (has_lo) {
        const device T* xn_row = xn + size_t(fm) * size_t(K) + lane_row_base;
        const vec<T, 4> x0 = *(const device vec<T, 4>*)(xn_row + fn);
        const vec<T, 4> x1 = *(const device vec<T, 4>*)(xn_row + 16 + fn);
        const float4 g0 = float4(ct_c[0], ct_c[1], ct_c[2], ct_c[3]);
        const float4 g1 = float4(ct_c[8], ct_c[9], ct_c[10], ct_c[11]);
        v0_lo = (1.0f / (1.0f + metal::exp(-g0))) * float4(x0);
        v1_lo = (1.0f / (1.0f + metal::exp(-g1))) * float4(x1);
    }
    if constexpr (HAS_HI_ROWS) {
        if (has_hi) {
            const device T* xn_row = xn + size_t(fm + 8) * size_t(K) + lane_row_base;
            const vec<T, 4> x0 = *(const device vec<T, 4>*)(xn_row + fn);
            const vec<T, 4> x1 = *(const device vec<T, 4>*)(xn_row + 16 + fn);
            const float4 g0 = float4(ct_c[4], ct_c[5], ct_c[6], ct_c[7]);
            const float4 g1 = float4(ct_c[12], ct_c[13], ct_c[14], ct_c[15]);
            v0_hi = (1.0f / (1.0f + metal::exp(-g0))) * float4(x0);
            v1_hi = (1.0f / (1.0f + metal::exp(-g1))) * float4(x1);
        }
    }

    constexpr int LANE_STRIDE = M * HB;
    if (sg > 0u) {
        threadgroup float* dst_lane = out_sram + int(sg - 1u) * LANE_STRIDE;
        if (has_lo) {
            *(threadgroup float4*)(dst_lane + fm * HB + fn) = v0_lo;
            *(threadgroup float4*)(dst_lane + fm * HB + 16 + fn) = v1_lo;
        }
        if constexpr (HAS_HI_ROWS) {
            if (has_hi) {
                *(threadgroup float4*)(dst_lane + (fm + 8) * HB + fn) = v0_hi;
                *(threadgroup float4*)(dst_lane + (fm + 8) * HB + 16 + fn) = v1_hi;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        if (has_lo) {
            const int off0 = fm * HB + fn;
            const int off1 = fm * HB + 16 + fn;
            const float4 l1_0 = *(const threadgroup float4*)(out_sram + 0 * LANE_STRIDE + off0);
            const float4 l2_0 = *(const threadgroup float4*)(out_sram + 1 * LANE_STRIDE + off0);
            const float4 l3_0 = *(const threadgroup float4*)(out_sram + 2 * LANE_STRIDE + off0);
            const float4 l1_1 = *(const threadgroup float4*)(out_sram + 0 * LANE_STRIDE + off1);
            const float4 l2_1 = *(const threadgroup float4*)(out_sram + 1 * LANE_STRIDE + off1);
            const float4 l3_1 = *(const threadgroup float4*)(out_sram + 2 * LANE_STRIDE + off1);
            const float4 m0 = ((v0_lo + l1_0) + (l2_0 + l3_0)) * INV_HC;
            const float4 m1 = ((v1_lo + l1_1) + (l2_1 + l3_1)) * INV_HC;
            device T* dst_row = mixed + size_t(fm) * size_t(H) + size_t(h0);
            *(device vec<T, 4>*)(dst_row + fn) = vec<T, 4>(m0);
            *(device vec<T, 4>*)(dst_row + 16 + fn) = vec<T, 4>(m1);
        }
        if constexpr (HAS_HI_ROWS) {
            if (has_hi) {
                const int off0 = (fm + 8) * HB + fn;
                const int off1 = (fm + 8) * HB + 16 + fn;
                const float4 l1_0 = *(const threadgroup float4*)(out_sram + 0 * LANE_STRIDE + off0);
                const float4 l2_0 = *(const threadgroup float4*)(out_sram + 1 * LANE_STRIDE + off0);
                const float4 l3_0 = *(const threadgroup float4*)(out_sram + 2 * LANE_STRIDE + off0);
                const float4 l1_1 = *(const threadgroup float4*)(out_sram + 0 * LANE_STRIDE + off1);
                const float4 l2_1 = *(const threadgroup float4*)(out_sram + 1 * LANE_STRIDE + off1);
                const float4 l3_1 = *(const threadgroup float4*)(out_sram + 2 * LANE_STRIDE + off1);
                const float4 m0 = ((v0_hi + l1_0) + (l2_0 + l3_0)) * INV_HC;
                const float4 m1 = ((v1_hi + l1_1) + (l2_1 + l3_1)) * INV_HC;
                device T* dst_row = mixed + size_t(fm + 8) * size_t(H) + size_t(h0);
                *(device vec<T, 4>*)(dst_row + fn) = vec<T, 4>(m0);
                *(device vec<T, 4>*)(dst_row + 16 + fn) = vec<T, 4>(m1);
            }
        }
    }
