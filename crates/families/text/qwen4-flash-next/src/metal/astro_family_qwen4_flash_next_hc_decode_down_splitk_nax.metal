// SPDX-License-Identifier: Apache-2.0
// M5 NAX split-K multi-row hyper-connection down + inject projection for
// Qwen4 / Flash-Next speculative verification (`M = 2..=16`, #3702).
//
// Uses register-to-register `matmul2d(16, 32, 16)` with K-permuted 32-weight
// per-lane loads (`BK = 128`), reading `[down_w; inject_w]` ONCE across all
// `M <= 16` verify rows with zero threadgroup weight staging, zero barriers
// inside the K loop, and `WK` simdgroups x `KS` threadgroups along `K` to
// saturate all GPU cores while keeping `parts` small for `up_mix_nax`.
//
// @header astro_primitive_matrix_unit_tensor_ops.h astro_family_qwen4_flash_next_hc_decode_nax.h
// @input xn T
// @input down_w uint32_t
// @input down_s T
// @input down_b T
// @input inject_w uint32_t
// @input inject_s T
// @input inject_b T
// @output parts float
// @template T typename
// @template BITS_D int
// @template BITS_I int
// @template GS_D int
// @template GS_I int
// @template K int
// @template R int
// @template HC int
// @template INJ int
// @template INJ_ROW_OFFSET int
// @template KS int
// @template WK int
// @template M int
// @compile-with T=bfloat16_t BITS_D=8 BITS_I=8 GS_D=64 GS_I=64 K=8192 R=256 HC=4 INJ=1 INJ_ROW_OFFSET=256 KS=4 WK=4 M=8
// @compile-with T=bfloat16_t BITS_D=8 BITS_I=8 GS_D=64 GS_I=64 K=8192 R=256 HC=4 INJ=1 INJ_ROW_OFFSET=256 KS=4 WK=8 M=8
// @compile-with T=bfloat16_t BITS_D=8 BITS_I=8 GS_D=64 GS_I=64 K=8192 R=256 HC=4 INJ=1 INJ_ROW_OFFSET=256 KS=8 WK=2 M=8
// @compile-with T=bfloat16_t BITS_D=8 BITS_I=8 GS_D=64 GS_I=64 K=8192 R=256 HC=4 INJ=1 INJ_ROW_OFFSET=256 KS=8 WK=4 M=8
// @compile-with T=bfloat16_t BITS_D=8 BITS_I=8 GS_D=64 GS_I=64 K=8192 R=256 HC=4 INJ=1 INJ_ROW_OFFSET=256 KS=16 WK=1 M=8
// @compile-with T=bfloat16_t BITS_D=8 BITS_I=8 GS_D=64 GS_I=64 K=8192 R=256 HC=4 INJ=1 INJ_ROW_OFFSET=256 KS=2 WK=8 M=8
// @compile-with T=bfloat16_t BITS_D=8 BITS_I=8 GS_D=64 GS_I=64 K=8192 R=256 HC=4 INJ=1 INJ_ROW_OFFSET=256 KS=4 WK=4 M=4
// @compile-with T=bfloat16_t BITS_D=8 BITS_I=8 GS_D=64 GS_I=64 K=8192 R=256 HC=4 INJ=1 INJ_ROW_OFFSET=256 KS=4 WK=4 M=16
// @compile-with T=bfloat16_t BITS_D=8 BITS_I=8 GS_D=64 GS_I=64 K=8192 R=256 HC=4 INJ=0 INJ_ROW_OFFSET=0 KS=4 WK=4 M=4
// @compile-with T=bfloat16_t BITS_D=4 BITS_I=4 GS_D=64 GS_I=64 K=10240 R=256 HC=4 INJ=1 INJ_ROW_OFFSET=0 KS=4 WK=4 M=4
// @compile-with T=bfloat16_t BITS_D=5 BITS_I=5 GS_D=64 GS_I=64 K=2048 R=128 HC=4 INJ=1 INJ_ROW_OFFSET=0 KS=4 WK=2 M=4
// @compile-with T=bfloat16_t BITS_D=6 BITS_I=6 GS_D=64 GS_I=64 K=2048 R=128 HC=4 INJ=1 INJ_ROW_OFFSET=0 KS=4 WK=2 M=4
// @compile-with T=bfloat16_t BITS_D=8 BITS_I=8 GS_D=32 GS_I=32 K=2048 R=128 HC=4 INJ=1 INJ_ROW_OFFSET=0 KS=4 WK=2 M=4
// @compile-with T=half BITS_D=8 BITS_I=8 GS_D=64 GS_I=64 K=2048 R=128 HC=4 INJ=1 INJ_ROW_OFFSET=0 KS=4 WK=2 M=4
// @contract direct_mlx::fused_lane_mixing
// @probe none, the model compares it with the composed steps when it loads (proven_hc_decode_kernels)

    constexpr int BK = 128;
    constexpr int BN = 32;
    constexpr int SLICE = K / KS;
    constexpr int NDG = R / BN;
    constexpr int PR = R + HC;
    constexpr int GROUPS_D = K / GS_D;
    constexpr int GROUPS_I = K / GS_I;
    constexpr int ROW_WORDS_D = (K / 32) * BITS_D;
    constexpr int ROW_WORDS_I = (K / 32) * BITS_I;
    constexpr bool HAS_HI_ROWS = (M > 8);

    const uint sg = simdgroup_index_in_threadgroup;
    const ushort simd_lane_id = thread_index_in_simdgroup;
    const int ks = int(threadgroup_position_in_grid.y);
    const int g = int(threadgroup_position_in_grid.z);
    const bool is_inject_group = (g >= NDG);
    if (is_inject_group && INJ == 0) {
        return;
    }

    const short2 coord = astro_hc_nax_coord(simd_lane_id);
    const int fn = int(coord.x);
    const int fm = int(coord.y);
    const int k_lane = 8 * fn;
    const int k_base = ks * SLICE;
    const int k_end = k_base + SLICE;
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

    if (!is_inject_group) {
        const size_t base_row = size_t(g * BN + fm);
        const device uint32_t* w_base = down_w + base_row * size_t(ROW_WORDS_D);
        const device T* s_base = down_s + base_row * size_t(GROUPS_D);
        const device T* b_base = down_b + base_row * size_t(GROUPS_D);

        for (int k = k_base + int(sg) * BK; k < k_end; k += WK * BK) {
            const size_t word_off = size_t((k + k_lane) / 32) * size_t(BITS_D);
            const size_t grp = size_t((k + k_lane) / GS_D);
            const float s00 = float(s_base[grp]);
            const float b00 = float(b_base[grp]);
            const float s01 = float(s_base[size_t(8) * size_t(GROUPS_D) + grp]);
            const float b01 = float(b_base[size_t(8) * size_t(GROUPS_D) + grp]);
            const float s10 = float(s_base[size_t(16) * size_t(GROUPS_D) + grp]);
            const float b10 = float(b_base[size_t(16) * size_t(GROUPS_D) + grp]);
            const float s11 = float(s_base[size_t(24) * size_t(GROUPS_D) + grp]);
            const float b11 = float(b_base[size_t(24) * size_t(GROUPS_D) + grp]);
            if constexpr (BITS_D == 8) {
                // Split 8-bit `BK = 128` into two 16-byte `uint4` halves to cut
                // live weight + activation registers in half and boost GPU occupancy.
                _Pragma("clang loop unroll(full)")
                for (int half_step = 0; half_step < 2; ++half_step) {
                    const int x_off = k + k_lane + half_step * 16;
                    const size_t w_off = word_off + size_t(half_step * 4);
                    AstroHcNaxActHalf<T> x_lo;
                    AstroHcNaxActHalf<T> x_hi;
                    if (has_lo) {
                        astro_hc_nax_load_act_half_device(
                            xn + size_t(fm) * size_t(K) + size_t(x_off), x_lo
                        );
                    } else {
                        astro_hc_nax_zero_act_half(x_lo);
                    }
                    if constexpr (HAS_HI_ROWS) {
                        if (has_hi) {
                            astro_hc_nax_load_act_half_device(
                                xn + size_t(fm + 8) * size_t(K) + size_t(x_off), x_hi
                            );
                        } else {
                            astro_hc_nax_zero_act_half(x_hi);
                        }
                    }
                    AstroHcNax8BitHalf w00, w01, w10, w11;
                    astro_hc_nax_load_8bit_half(w_base + w_off, w00);
                    astro_hc_nax_load_8bit_half(w_base + size_t(8) * size_t(ROW_WORDS_D) + w_off, w01);
                    astro_hc_nax_load_8bit_half(w_base + size_t(16) * size_t(ROW_WORDS_D) + w_off, w10);
                    astro_hc_nax_load_8bit_half(w_base + size_t(24) * size_t(ROW_WORDS_D) + w_off, w11);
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
                    astro_hc_nax_load_act_device(
                        xn + size_t(fm) * size_t(K) + size_t(k + k_lane), x_lo
                    );
                } else {
                    astro_hc_nax_zero_act(x_lo);
                }
                if constexpr (HAS_HI_ROWS) {
                    if (has_hi) {
                        astro_hc_nax_load_act_device(
                            xn + size_t(fm + 8) * size_t(K) + size_t(k + k_lane), x_hi
                        );
                    } else {
                        astro_hc_nax_zero_act(x_hi);
                    }
                }
                AstroHcNaxWordPacket<BITS_D> w00, w01, w10, w11;
                astro_hc_nax_load_words<BITS_D>(w_base + word_off, w00);
                astro_hc_nax_load_words<BITS_D>(w_base + size_t(8) * size_t(ROW_WORDS_D) + word_off, w01);
                astro_hc_nax_load_words<BITS_D>(w_base + size_t(16) * size_t(ROW_WORDS_D) + word_off, w10);
                astro_hc_nax_load_words<BITS_D>(w_base + size_t(24) * size_t(ROW_WORDS_D) + word_off, w11);
                astro_hc_nax_mma_128<T, BITS_D, HAS_HI_ROWS, true>(
                    x_lo, x_hi,
                    w00, w01, w10, w11,
                    s00, b00, s01, b01, s10, b10, s11, b11,
                    true,
                    mma_op, ct_a, ct_b, ct_c
                );
            }
        }
    } else {
        const bool valid_inj = (fm < HC);
        const size_t r00 = size_t(INJ_ROW_OFFSET + (valid_inj ? fm : 0));
        const device uint32_t* w_base00 = inject_w + r00 * size_t(ROW_WORDS_I);
        const device T* s_base00 = inject_s + r00 * size_t(GROUPS_I);
        const device T* b_base00 = inject_b + r00 * size_t(GROUPS_I);

        for (int k = k_base + int(sg) * BK; k < k_end; k += WK * BK) {
            AstroHcNaxActRow<T> x_lo;
            AstroHcNaxActRow<T> x_hi;
            if (has_lo) {
                astro_hc_nax_load_act_device(
                    xn + size_t(fm) * size_t(K) + size_t(k + k_lane), x_lo
                );
            } else {
                astro_hc_nax_zero_act(x_lo);
            }
            if constexpr (HAS_HI_ROWS) {
                if (has_hi) {
                    astro_hc_nax_load_act_device(
                        xn + size_t(fm + 8) * size_t(K) + size_t(k + k_lane), x_hi
                    );
                } else {
                    astro_hc_nax_zero_act(x_hi);
                }
            }
            const size_t word_off = size_t((k + k_lane) / 32) * size_t(BITS_I);
            const size_t grp = size_t((k + k_lane) / GS_I);
            AstroHcNaxWordPacket<BITS_I> w00, w_unused;
            float s00 = 0.0f;
            float b00 = 0.0f;
            if (valid_inj) {
                astro_hc_nax_load_words<BITS_I>(w_base00 + word_off, w00);
                s00 = float(s_base00[grp]);
                b00 = float(b_base00[grp]);
            }
            astro_hc_nax_mma_128<T, BITS_I, HAS_HI_ROWS, false>(
                x_lo, x_hi,
                w00, w_unused, w_unused, w_unused,
                s00, b00,
                0.0f, 0.0f,
                0.0f, 0.0f,
                0.0f, 0.0f,
                valid_inj,
                mma_op, ct_a, ct_b, ct_c
            );
        }
    }

    float4 c0_lo = float4(ct_c[0], ct_c[1], ct_c[2], ct_c[3]);
    float4 c1_lo = float4(ct_c[8], ct_c[9], ct_c[10], ct_c[11]);
    float4 c0_hi = float4(0.0f);
    float4 c1_hi = float4(0.0f);
    if constexpr (HAS_HI_ROWS) {
        c0_hi = float4(ct_c[4], ct_c[5], ct_c[6], ct_c[7]);
        c1_hi = float4(ct_c[12], ct_c[13], ct_c[14], ct_c[15]);
    }

    constexpr int PS_STRIDE = M * BN;
    threadgroup float ps[(WK > 1) ? ((WK - 1) * PS_STRIDE) : 1];
    if constexpr (WK > 1) {
        if (sg > 0u) {
            threadgroup float* dst_ps = ps + int(sg - 1u) * PS_STRIDE;
            if (has_lo) {
                *(threadgroup float4*)(dst_ps + fm * BN + fn) = c0_lo;
                if (!is_inject_group) {
                    *(threadgroup float4*)(dst_ps + fm * BN + 16 + fn) = c1_lo;
                }
            }
            if constexpr (HAS_HI_ROWS) {
                if (has_hi) {
                    *(threadgroup float4*)(dst_ps + (fm + 8) * BN + fn) = c0_hi;
                    if (!is_inject_group) {
                        *(threadgroup float4*)(dst_ps + (fm + 8) * BN + 16 + fn) = c1_hi;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            for (int w = 0; w < WK - 1; ++w) {
                const threadgroup float* src_ps = ps + w * PS_STRIDE;
                if (has_lo) {
                    c0_lo += *(const threadgroup float4*)(src_ps + fm * BN + fn);
                    if (!is_inject_group) {
                        c1_lo += *(const threadgroup float4*)(src_ps + fm * BN + 16 + fn);
                    }
                }
                if constexpr (HAS_HI_ROWS) {
                    if (has_hi) {
                        c0_hi += *(const threadgroup float4*)(src_ps + (fm + 8) * BN + fn);
                        if (!is_inject_group) {
                            c1_hi += *(const threadgroup float4*)(src_ps + (fm + 8) * BN + 16 + fn);
                        }
                    }
                }
            }
        }
    }

    if (sg == 0u) {
        if (!is_inject_group) {
            const int dst_col_base = g * BN;
            if (has_lo) {
                device float* row_ptr =
                    parts + (size_t(fm) * size_t(KS) + size_t(ks)) * size_t(PR) + size_t(dst_col_base);
                *(device float4*)(row_ptr + fn) = c0_lo;
                *(device float4*)(row_ptr + 16 + fn) = c1_lo;
            }
            if constexpr (HAS_HI_ROWS) {
                if (has_hi) {
                    device float* row_ptr =
                        parts + (size_t(fm + 8) * size_t(KS) + size_t(ks)) * size_t(PR) + size_t(dst_col_base);
                    *(device float4*)(row_ptr + fn) = c0_hi;
                    *(device float4*)(row_ptr + 16 + fn) = c1_hi;
                }
            }
        } else if (fn == 0) {
            if (has_lo) {
                device float* row_ptr =
                    parts + (size_t(fm) * size_t(KS) + size_t(ks)) * size_t(PR) + size_t(R);
                *(device float4*)(row_ptr) = c0_lo;
            }
            if constexpr (HAS_HI_ROWS) {
                if (has_hi) {
                    device float* row_ptr =
                        parts + (size_t(fm + 8) * size_t(KS) + size_t(ks)) * size_t(PR) + size_t(R);
                    *(device float4*)(row_ptr) = c0_hi;
                }
            }
        }
    }
