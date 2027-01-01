// Stage 1 (Chunkwise WY Factors, `C = 64`, 2 Metal 3 `simdgroup_matrix` simdgroups)
// of the 3-stage Metal 3 Flash Linear Attention Gated DeltaNet prefill tier
// for pre-NAX Apple Silicon GPUs (`#3588`, `Dk = 128`, `Dv = 128`).
//
// Keeps threadgroup SRAM at `15,360 B` (`<= 16 KiB` -> 2 concurrent threadgroups
// per 32 KiB GPU core) by aliasing the two `16x16` float32 store tiles inside
// dead `scratch.s_bf16[1]` (Phase 2) and `t_00` (Phase 3) for coalesced
// `vec<InT, 4>` device writes, and blocks WY projections across 32 feature
// columns (`8` `simdgroup_float8x8` accumulators) to halve `S` matrix loads
// (`0` stack allocas).
//
// @header astro_primitive_gated_delta_wy_solve.h
// @input keys InT
// @input values InT
// @input decays float
// @input update_rates float
// @input token_count int32_t scalar
// @output wy_keys InT
// @output wy_values InT
// @output chunk_gamma float
// @output chunk_to_end float
// @output chunk_whole_decay float
// @template InT typename
// @template Dk int
// @template Dv int
// @template Hk int
// @template Hv int
// @compile-with InT=bfloat16_t Dk=128 Dv=128 Hk=16 Hv=16
// @compile-with InT=bfloat16_t Dk=128 Dv=128 Hk=16 Hv=32
// @compile-with InT=bfloat16_t Dk=128 Dv=128 Hk=16 Hv=48
// @compile-with InT=bfloat16_t Dk=128 Dv=128 Hk=16 Hv=64
// @compile-with InT=float16_t Dk=128 Dv=128 Hk=16 Hv=16
// @compile-with InT=float16_t Dk=128 Dv=128 Hk=16 Hv=32
// @compile-with InT=float16_t Dk=128 Dv=128 Hk=16 Hv=48
// @compile-with InT=float16_t Dk=128 Dv=128 Hk=16 Hv=64
// @contract qwen3_5_core::model_math::gated_delta::gated_delta_chunkwise_nax::tests
// @probe none, verified on GPU by prove_gated_delta_chunkwise_nax_kernels at model load

    constexpr int CHUNK_SIZE = 64;
    constexpr int HALF_CHUNK = 32;
    constexpr int SG_THREADS = 32;

    const int thread_index = int(thread_position_in_threadgroup.x);
    const int lane = int(thread_index_in_simdgroup);
    const int fm = astro_gdn_simdgroup_lane_row(lane);
    const int fn = astro_gdn_simdgroup_lane_col(lane);
    const ushort simdgroup = simdgroup_index_in_threadgroup;

    const int chunk_count = token_count / CHUNK_SIZE;
    const int combined_chunk_head = int(threadgroup_position_in_grid.y);
    const int chunk_index = combined_chunk_head % chunk_count;
    const int value_head_index = combined_chunk_head / chunk_count;
    const int batch_index = int(threadgroup_position_in_grid.z);
    const int key_head_index = value_head_index / (Hv / Hk);
    const int chunk_token_base = chunk_index * CHUNK_SIZE;

    // 15,360 B total SRAM (<= 16,384 B -> 2 concurrent threadgroups per GPU core).
    union T00OrPhase3Tile {
        InT t_00[HALF_CHUNK * HALF_CHUNK];         // 2,048 B
        float phase3_tile[2][256];                 // 2,048 B (16-byte aligned for float4)
        float4 phase3_tile_f4[2][64];
    };
    threadgroup T00OrPhase3Tile t00_sram;
    threadgroup InT t_11[HALF_CHUNK * HALF_CHUNK]; // 2,048 B
    threadgroup InT t_10[HALF_CHUNK * HALF_CHUNK]; // 2,048 B
    union SharedSgScratch8KB {
        float a_f32[2][HALF_CHUNK * HALF_CHUNK];   // 8,192 B
        InT s_bf16[4][HALF_CHUNK * HALF_CHUNK];    // 8,192 B (slot 1 reused as phase2_tile)
        float phase2_slots[4][512];                // 8,192 B (slot 1 = [2][256] floats)
    };
    threadgroup SharedSgScratch8KB scratch;
    threadgroup float chunk_decays[CHUNK_SIZE];    // 256 B
    threadgroup float chunk_betas[CHUNK_SIZE];     // 256 B
    threadgroup float chunk_gammas[CHUNK_SIZE];    // 256 B
    threadgroup float half_scales[CHUNK_SIZE];     // 256 B

    const size_t key_row_stride = (size_t)Hk * (size_t)Dk;
    const size_t value_row_stride = (size_t)Hv * (size_t)Dv;
    const size_t key_head_base =
        ((size_t)batch_index * (size_t)token_count * (size_t)Hk + (size_t)key_head_index)
        * (size_t)Dk;
    const size_t value_head_base =
        ((size_t)batch_index * (size_t)token_count * (size_t)Hv + (size_t)value_head_index)
        * (size_t)Dv;
    const size_t rate_batch_base = (size_t)batch_index * (size_t)token_count * (size_t)Hv;
    const size_t chunk_linear_index =
        ((size_t)batch_index * (size_t)Hv + (size_t)value_head_index) * (size_t)chunk_count
        + (size_t)chunk_index;

    {
        const size_t rate_offset = rate_batch_base
            + (size_t)(chunk_token_base + thread_index) * (size_t)Hv + (size_t)value_head_index;
        chunk_decays[thread_index] = decays[rate_offset];
        chunk_betas[thread_index] = update_rates[rate_offset];
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    const device InT* k_top_ptr = keys + key_head_base + (size_t)chunk_token_base * key_row_stride;
    const device InT* k_bot_ptr =
        keys + key_head_base + (size_t)(chunk_token_base + HALF_CHUNK) * key_row_stride;
    const device InT* v_top_ptr =
        values + value_head_base + (size_t)chunk_token_base * value_row_stride;

    // Phase 1 (Parallel): `sg 0` computes `T_00`, `sg 1` computes `T_11`.
    {
        const bool is_bottom = simdgroup == 1u;
        const int half_token_base = is_bottom ? HALF_CHUNK : 0;
        threadgroup float* my_a = scratch.a_f32[simdgroup];
        threadgroup InT* my_t = is_bottom ? t_11 : t00_sram.t_00;
        const device InT* k_half = is_bottom ? k_bot_ptr : k_top_ptr;

        for (int qr = 0; qr < 2; ++qr) {
            metal::simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
            metal::simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);
            for (int step = 0; step < Dk / 8; ++step) {
                const int k_col = step * 8;
                metal::simdgroup_float8x8 a0, a1, b_t;
                astro_gdn_simdgroup_load_f32(a0, k_half + (size_t)(qr * 16 + 0) * key_row_stride + k_col, key_row_stride, fm, fn);
                astro_gdn_simdgroup_load_f32(a1, k_half + (size_t)(qr * 16 + 8) * key_row_stride + k_col, key_row_stride, fm, fn);
                astro_gdn_simdgroup_load_f32_transposed(b_t, k_half + (size_t)0 * key_row_stride + k_col, key_row_stride, fm, fn);
                metal::simdgroup_multiply_accumulate(c00, a0, b_t, c00);
                metal::simdgroup_multiply_accumulate(c10, a1, b_t, c10);
                astro_gdn_simdgroup_load_f32_transposed(b_t, k_half + (size_t)8 * key_row_stride + k_col, key_row_stride, fm, fn);
                metal::simdgroup_multiply_accumulate(c01, a0, b_t, c01);
                metal::simdgroup_multiply_accumulate(c11, a1, b_t, c11);
                if (qr == 1) {
                    astro_gdn_simdgroup_load_f32_transposed(b_t, k_half + (size_t)16 * key_row_stride + k_col, key_row_stride, fm, fn);
                    metal::simdgroup_multiply_accumulate(c02, a0, b_t, c02);
                    metal::simdgroup_multiply_accumulate(c12, a1, b_t, c12);
                    astro_gdn_simdgroup_load_f32_transposed(b_t, k_half + (size_t)24 * key_row_stride + k_col, key_row_stride, fm, fn);
                    metal::simdgroup_multiply_accumulate(c03, a0, b_t, c03);
                    metal::simdgroup_multiply_accumulate(c13, a1, b_t, c13);
                }
            }
            metal::simdgroup_store(c00, my_a + (qr * 16 + 0) * HALF_CHUNK + 0, HALF_CHUNK);
            metal::simdgroup_store(c01, my_a + (qr * 16 + 0) * HALF_CHUNK + 8, HALF_CHUNK);
            metal::simdgroup_store(c10, my_a + (qr * 16 + 8) * HALF_CHUNK + 0, HALF_CHUNK);
            metal::simdgroup_store(c11, my_a + (qr * 16 + 8) * HALF_CHUNK + 8, HALF_CHUNK);
            if (qr == 1) {
                metal::simdgroup_store(c02, my_a + 16 * HALF_CHUNK + 16, HALF_CHUNK);
                metal::simdgroup_store(c03, my_a + 16 * HALF_CHUNK + 24, HALF_CHUNK);
                metal::simdgroup_store(c12, my_a + 24 * HALF_CHUNK + 16, HALF_CHUNK);
                metal::simdgroup_store(c13, my_a + 24 * HALF_CHUNK + 24, HALF_CHUNK);
            }
        }
        simdgroup_barrier(metal::mem_flags::mem_threadgroup);

        const int row = lane;
        const float row_beta = chunk_betas[half_token_base + row];
        float running_product = 1.0f;
        for (int col = row; col < HALF_CHUNK; ++col) {
            my_a[row * HALF_CHUNK + col] = 0.0f;
        }
        for (int col = row - 1; col >= 0; --col) {
            running_product *= chunk_decays[half_token_base + col + 1];
            my_a[row * HALF_CHUNK + col] *= -row_beta * running_product;
        }
        const float half_gamma = running_product * chunk_decays[half_token_base];
        if (!is_bottom) {
            chunk_gammas[row] = half_gamma;
            if (row == HALF_CHUNK - 1) {
                float to_mid_prod = 1.0f;
                half_scales[HALF_CHUNK - 1] = 1.0f;
                for (int col = HALF_CHUNK - 2; col >= 0; --col) {
                    to_mid_prod *= chunk_decays[col + 1];
                    half_scales[col] = to_mid_prod;
                }
            }
        } else {
            half_scales[HALF_CHUNK + row] = half_gamma;
        }
        simdgroup_barrier(metal::mem_flags::mem_threadgroup);

        astro_gdn_invert_unit_lower_32x32(my_a, lane);

        for (int flat = lane; flat < HALF_CHUNK * HALF_CHUNK; flat += SG_THREADS) {
            my_t[flat] = InT(my_a[flat]);
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    // Phase 2 (Parallel): `sg 0` computes `T_10` & chunk decays; `sg 1` emits `W_top` & `U_top`.
    // Alias two `256`-float tiles inside `scratch.phase2_slots[1]` (`2,048 B`, unused in Phase 2).
    const size_t wy_key_chunk_base = chunk_linear_index * (size_t)(CHUNK_SIZE * Dk);
    const size_t wy_val_chunk_base = chunk_linear_index * (size_t)(CHUNK_SIZE * Dv);
    threadgroup float* phase2_tile = scratch.phase2_slots[1] + simdgroup * 256;

    if (simdgroup == 0u) {
        const int token_in_half = lane;
        const float gamma_31 = chunk_gammas[HALF_CHUNK - 1];
        const float gamma_bot_31 = half_scales[CHUNK_SIZE - 1];
        const float bot_gamma = gamma_31 * half_scales[HALF_CHUNK + token_in_half];
        chunk_gammas[HALF_CHUNK + token_in_half] = bot_gamma;
        const size_t vec_base = chunk_linear_index * (size_t)CHUNK_SIZE;
        chunk_gamma[vec_base + (size_t)token_in_half] = chunk_gammas[token_in_half];
        chunk_gamma[vec_base + (size_t)(HALF_CHUNK + token_in_half)] = bot_gamma;
        chunk_to_end[vec_base + (size_t)token_in_half] = half_scales[token_in_half] * gamma_bot_31;
        float bot_to_end = 1.0f;
        for (int future_row = token_in_half + 1; future_row < HALF_CHUNK; ++future_row) {
            bot_to_end *= chunk_decays[HALF_CHUNK + future_row];
        }
        chunk_to_end[vec_base + (size_t)(HALF_CHUNK + token_in_half)] = bot_to_end;
        if (token_in_half == HALF_CHUNK - 1) {
            chunk_whole_decay[chunk_linear_index] = bot_gamma;
        }

        for (int qr = 0; qr < 2; ++qr) {
            metal::simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
            metal::simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);
            for (int step = 0; step < Dk / 8; ++step) {
                const int k_col = step * 8;
                metal::simdgroup_float8x8 a0, a1, b_t;
                astro_gdn_simdgroup_load_f32(a0, k_bot_ptr + (size_t)(qr * 16 + 0) * key_row_stride + k_col, key_row_stride, fm, fn);
                astro_gdn_simdgroup_load_f32(a1, k_bot_ptr + (size_t)(qr * 16 + 8) * key_row_stride + k_col, key_row_stride, fm, fn);
                astro_gdn_simdgroup_load_f32_transposed(b_t, k_top_ptr + (size_t)0 * key_row_stride + k_col, key_row_stride, fm, fn);
                metal::simdgroup_multiply_accumulate(c00, a0, b_t, c00);
                metal::simdgroup_multiply_accumulate(c10, a1, b_t, c10);
                astro_gdn_simdgroup_load_f32_transposed(b_t, k_top_ptr + (size_t)8 * key_row_stride + k_col, key_row_stride, fm, fn);
                metal::simdgroup_multiply_accumulate(c01, a0, b_t, c01);
                metal::simdgroup_multiply_accumulate(c11, a1, b_t, c11);
                astro_gdn_simdgroup_load_f32_transposed(b_t, k_top_ptr + (size_t)16 * key_row_stride + k_col, key_row_stride, fm, fn);
                metal::simdgroup_multiply_accumulate(c02, a0, b_t, c02);
                metal::simdgroup_multiply_accumulate(c12, a1, b_t, c12);
                astro_gdn_simdgroup_load_f32_transposed(b_t, k_top_ptr + (size_t)24 * key_row_stride + k_col, key_row_stride, fm, fn);
                metal::simdgroup_multiply_accumulate(c03, a0, b_t, c03);
                metal::simdgroup_multiply_accumulate(c13, a1, b_t, c13);
            }
            for (int qc = 0; qc < 2; ++qc) {
                metal::simdgroup_store((qc == 0) ? c00 : c02, phase2_tile + 0 * 16 + 0, 16);
                metal::simdgroup_store((qc == 0) ? c01 : c03, phase2_tile + 0 * 16 + 8, 16);
                metal::simdgroup_store((qc == 0) ? c10 : c12, phase2_tile + 8 * 16 + 0, 16);
                metal::simdgroup_store((qc == 0) ? c11 : c13, phase2_tile + 8 * 16 + 8, 16);
                simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                for (int idx = lane; idx < 256; idx += SG_THREADS) {
                    const int r = qr * 16 + (idx >> 4);
                    const int c = qc * 16 + (idx & 15);
                    t_10[r * HALF_CHUNK + c] = InT(-(chunk_betas[HALF_CHUNK + r]
                        * half_scales[HALF_CHUNK + r] * half_scales[c] * phase2_tile[idx]));
                }
                simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            }
        }

        for (int pass = 0; pass < 2; ++pass) {
            const threadgroup InT* lhs_m = (pass == 0) ? t_11 : scratch.s_bf16[0];
            const threadgroup InT* rhs_m = (pass == 0) ? t_10 : t00_sram.t_00;
            threadgroup InT* out_m = (pass == 0) ? scratch.s_bf16[0] : t_10;
            for (int qr = 0; qr < 2; ++qr) {
                metal::simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
                metal::simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);
                for (int step = 0; step < 4; ++step) {
                    const int k_col = step * 8;
                    metal::simdgroup_float8x8 a0, a1, b_tile;
                    astro_gdn_simdgroup_load_f32(a0, lhs_m + (qr * 16 + 0) * HALF_CHUNK + k_col, HALF_CHUNK, fm, fn);
                    astro_gdn_simdgroup_load_f32(a1, lhs_m + (qr * 16 + 8) * HALF_CHUNK + k_col, HALF_CHUNK, fm, fn);
                    astro_gdn_simdgroup_load_f32(b_tile, rhs_m + k_col * HALF_CHUNK + 0, HALF_CHUNK, fm, fn);
                    metal::simdgroup_multiply_accumulate(c00, a0, b_tile, c00);
                    metal::simdgroup_multiply_accumulate(c10, a1, b_tile, c10);
                    astro_gdn_simdgroup_load_f32(b_tile, rhs_m + k_col * HALF_CHUNK + 8, HALF_CHUNK, fm, fn);
                    metal::simdgroup_multiply_accumulate(c01, a0, b_tile, c01);
                    metal::simdgroup_multiply_accumulate(c11, a1, b_tile, c11);
                    astro_gdn_simdgroup_load_f32(b_tile, rhs_m + k_col * HALF_CHUNK + 16, HALF_CHUNK, fm, fn);
                    metal::simdgroup_multiply_accumulate(c02, a0, b_tile, c02);
                    metal::simdgroup_multiply_accumulate(c12, a1, b_tile, c12);
                    astro_gdn_simdgroup_load_f32(b_tile, rhs_m + k_col * HALF_CHUNK + 24, HALF_CHUNK, fm, fn);
                    metal::simdgroup_multiply_accumulate(c03, a0, b_tile, c03);
                    metal::simdgroup_multiply_accumulate(c13, a1, b_tile, c13);
                }
                for (int qc = 0; qc < 2; ++qc) {
                    metal::simdgroup_store((qc == 0) ? c00 : c02, phase2_tile + 0 * 16 + 0, 16);
                    metal::simdgroup_store((qc == 0) ? c01 : c03, phase2_tile + 0 * 16 + 8, 16);
                    metal::simdgroup_store((qc == 0) ? c10 : c12, phase2_tile + 8 * 16 + 0, 16);
                    metal::simdgroup_store((qc == 0) ? c11 : c13, phase2_tile + 8 * 16 + 8, 16);
                    simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                    for (int idx = lane; idx < 256; idx += SG_THREADS) {
                        const int r = qr * 16 + (idx >> 4);
                        const int c = qc * 16 + (idx & 15);
                        out_m[r * HALF_CHUNK + c] = InT(phase2_tile[idx]);
                    }
                    simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }
        }
    } else {
        for (int flat = lane; flat < HALF_CHUNK * HALF_CHUNK; flat += SG_THREADS) {
            const int c = flat % HALF_CHUNK;
            const float t_val = float(t00_sram.t_00[flat]);
            const float b_val = chunk_betas[c];
            scratch.s_bf16[2][flat] = InT(t_val * b_val * chunk_gammas[c]);
            scratch.s_bf16[3][flat] = InT(t_val * b_val);
        }
        simdgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (int target = 0; target < 2; ++target) {
            const threadgroup InT* s_mat = (target == 0) ? scratch.s_bf16[2] : scratch.s_bf16[3];
            const device InT* src_ptr = (target == 0) ? k_top_ptr : v_top_ptr;
            const size_t src_stride = (target == 0) ? key_row_stride : value_row_stride;
            const int feat_dim = (target == 0) ? Dk : Dv;
            device InT* dst_ptr = (target == 0)
                ? (wy_keys + wy_key_chunk_base)
                : (wy_values + wy_val_chunk_base);

            for (int qr = 0; qr < 2; ++qr) {
                for (int fc32 = 0; fc32 < feat_dim / 32; ++fc32) {
                    metal::simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
                    metal::simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);
                    for (int step = 0; step < 4; ++step) {
                        const int k_col = step * 8;
                        metal::simdgroup_float8x8 a0, a1, b_tile;
                        astro_gdn_simdgroup_load_f32(a0, s_mat + (qr * 16 + 0) * HALF_CHUNK + k_col, HALF_CHUNK, fm, fn);
                        astro_gdn_simdgroup_load_f32(a1, s_mat + (qr * 16 + 8) * HALF_CHUNK + k_col, HALF_CHUNK, fm, fn);
                        astro_gdn_simdgroup_load_f32(b_tile, src_ptr + (size_t)k_col * src_stride + (fc32 * 32 + 0), src_stride, fm, fn);
                        metal::simdgroup_multiply_accumulate(c00, a0, b_tile, c00);
                        metal::simdgroup_multiply_accumulate(c10, a1, b_tile, c10);
                        astro_gdn_simdgroup_load_f32(b_tile, src_ptr + (size_t)k_col * src_stride + (fc32 * 32 + 8), src_stride, fm, fn);
                        metal::simdgroup_multiply_accumulate(c01, a0, b_tile, c01);
                        metal::simdgroup_multiply_accumulate(c11, a1, b_tile, c11);
                        astro_gdn_simdgroup_load_f32(b_tile, src_ptr + (size_t)k_col * src_stride + (fc32 * 32 + 16), src_stride, fm, fn);
                        metal::simdgroup_multiply_accumulate(c02, a0, b_tile, c02);
                        metal::simdgroup_multiply_accumulate(c12, a1, b_tile, c12);
                        astro_gdn_simdgroup_load_f32(b_tile, src_ptr + (size_t)k_col * src_stride + (fc32 * 32 + 24), src_stride, fm, fn);
                        metal::simdgroup_multiply_accumulate(c03, a0, b_tile, c03);
                        metal::simdgroup_multiply_accumulate(c13, a1, b_tile, c13);
                    }
                    for (int sub16 = 0; sub16 < 2; ++sub16) {
                        metal::simdgroup_store((sub16 == 0) ? c00 : c02, phase2_tile + 0 * 16 + 0, 16);
                        metal::simdgroup_store((sub16 == 0) ? c01 : c03, phase2_tile + 0 * 16 + 8, 16);
                        metal::simdgroup_store((sub16 == 0) ? c10 : c12, phase2_tile + 8 * 16 + 0, 16);
                        metal::simdgroup_store((sub16 == 0) ? c11 : c13, phase2_tile + 8 * 16 + 8, 16);
                        simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                        for (int v_idx = lane; v_idx < 64; v_idx += SG_THREADS) {
                            const int r = qr * 16 + (v_idx >> 2);
                            const int c = fc32 * 32 + sub16 * 16 + (v_idx & 3) * 4;
                            *(device vec<InT, 4>*)(dst_ptr + r * feat_dim + c) =
                                vec<InT, 4>(*(const threadgroup float4*)(phase2_tile + v_idx * 4));
                        }
                        simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                    }
                }
            }
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    // Phase 3 (Parallel): `sg 0` emits `W_bot`, `sg 1` emits `U_bot`.
    // Alias two `256`-float tiles inside `t00_sram.phase3_tile` (`2,048 B`, dead in Phase 3).
    {
        threadgroup float* phase3_tile = t00_sram.phase3_tile[simdgroup];
        const bool is_values = simdgroup == 1u;
        threadgroup InT* my_s10 = scratch.s_bf16[simdgroup * 2];
        threadgroup InT* my_s11 = scratch.s_bf16[simdgroup * 2 + 1];
        for (int flat = lane; flat < HALF_CHUNK * HALF_CHUNK; flat += SG_THREADS) {
            const int c = flat % HALF_CHUNK;
            const float top_scale =
                is_values ? chunk_betas[c] : (chunk_betas[c] * chunk_gammas[c]);
            const float bot_scale = is_values
                ? chunk_betas[HALF_CHUNK + c]
                : (chunk_betas[HALF_CHUNK + c] * chunk_gammas[HALF_CHUNK + c]);
            my_s10[flat] = InT(float(t_10[flat]) * top_scale);
            my_s11[flat] = InT(float(t_11[flat]) * bot_scale);
        }
        simdgroup_barrier(metal::mem_flags::mem_threadgroup);

        const device InT* src_base = is_values
            ? (values + value_head_base)
            : (keys + key_head_base);
        const size_t src_stride = is_values ? value_row_stride : key_row_stride;
        const int feat_dim = is_values ? Dv : Dk;
        device InT* dst_bot = is_values
            ? (wy_values + wy_val_chunk_base + (size_t)(HALF_CHUNK * Dv))
            : (wy_keys + wy_key_chunk_base + (size_t)(HALF_CHUNK * Dk));
        const device InT* src_top = src_base + (size_t)chunk_token_base * src_stride;
        const device InT* src_bot = src_base + (size_t)(chunk_token_base + HALF_CHUNK) * src_stride;

        for (int qr = 0; qr < 2; ++qr) {
            for (int fc32 = 0; fc32 < feat_dim / 32; ++fc32) {
                metal::simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
                metal::simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);
                for (int step = 0; step < 4; ++step) {
                    const int k_col = step * 8;
                    metal::simdgroup_float8x8 a0, a1, b_tile;
                    astro_gdn_simdgroup_load_f32(a0, my_s10 + (qr * 16 + 0) * HALF_CHUNK + k_col, HALF_CHUNK, fm, fn);
                    astro_gdn_simdgroup_load_f32(a1, my_s10 + (qr * 16 + 8) * HALF_CHUNK + k_col, HALF_CHUNK, fm, fn);
                    astro_gdn_simdgroup_load_f32(b_tile, src_top + (size_t)k_col * src_stride + (fc32 * 32 + 0), src_stride, fm, fn);
                    metal::simdgroup_multiply_accumulate(c00, a0, b_tile, c00);
                    metal::simdgroup_multiply_accumulate(c10, a1, b_tile, c10);
                    astro_gdn_simdgroup_load_f32(b_tile, src_top + (size_t)k_col * src_stride + (fc32 * 32 + 8), src_stride, fm, fn);
                    metal::simdgroup_multiply_accumulate(c01, a0, b_tile, c01);
                    metal::simdgroup_multiply_accumulate(c11, a1, b_tile, c11);
                    astro_gdn_simdgroup_load_f32(b_tile, src_top + (size_t)k_col * src_stride + (fc32 * 32 + 16), src_stride, fm, fn);
                    metal::simdgroup_multiply_accumulate(c02, a0, b_tile, c02);
                    metal::simdgroup_multiply_accumulate(c12, a1, b_tile, c12);
                    astro_gdn_simdgroup_load_f32(b_tile, src_top + (size_t)k_col * src_stride + (fc32 * 32 + 24), src_stride, fm, fn);
                    metal::simdgroup_multiply_accumulate(c03, a0, b_tile, c03);
                    metal::simdgroup_multiply_accumulate(c13, a1, b_tile, c13);

                    astro_gdn_simdgroup_load_f32(a0, my_s11 + (qr * 16 + 0) * HALF_CHUNK + k_col, HALF_CHUNK, fm, fn);
                    astro_gdn_simdgroup_load_f32(a1, my_s11 + (qr * 16 + 8) * HALF_CHUNK + k_col, HALF_CHUNK, fm, fn);
                    astro_gdn_simdgroup_load_f32(b_tile, src_bot + (size_t)k_col * src_stride + (fc32 * 32 + 0), src_stride, fm, fn);
                    metal::simdgroup_multiply_accumulate(c00, a0, b_tile, c00);
                    metal::simdgroup_multiply_accumulate(c10, a1, b_tile, c10);
                    astro_gdn_simdgroup_load_f32(b_tile, src_bot + (size_t)k_col * src_stride + (fc32 * 32 + 8), src_stride, fm, fn);
                    metal::simdgroup_multiply_accumulate(c01, a0, b_tile, c01);
                    metal::simdgroup_multiply_accumulate(c11, a1, b_tile, c11);
                    astro_gdn_simdgroup_load_f32(b_tile, src_bot + (size_t)k_col * src_stride + (fc32 * 32 + 16), src_stride, fm, fn);
                    metal::simdgroup_multiply_accumulate(c02, a0, b_tile, c02);
                    metal::simdgroup_multiply_accumulate(c12, a1, b_tile, c12);
                    astro_gdn_simdgroup_load_f32(b_tile, src_bot + (size_t)k_col * src_stride + (fc32 * 32 + 24), src_stride, fm, fn);
                    metal::simdgroup_multiply_accumulate(c03, a0, b_tile, c03);
                    metal::simdgroup_multiply_accumulate(c13, a1, b_tile, c13);
                }
                for (int sub16 = 0; sub16 < 2; ++sub16) {
                    metal::simdgroup_store((sub16 == 0) ? c00 : c02, phase3_tile + 0 * 16 + 0, 16);
                    metal::simdgroup_store((sub16 == 0) ? c01 : c03, phase3_tile + 0 * 16 + 8, 16);
                    metal::simdgroup_store((sub16 == 0) ? c10 : c12, phase3_tile + 8 * 16 + 0, 16);
                    metal::simdgroup_store((sub16 == 0) ? c11 : c13, phase3_tile + 8 * 16 + 8, 16);
                    simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                    for (int v_idx = lane; v_idx < 64; v_idx += SG_THREADS) {
                        const int r = qr * 16 + (v_idx >> 2);
                        const int c = fc32 * 32 + sub16 * 16 + (v_idx & 3) * 4;
                        *(device vec<InT, 4>*)(dst_bot + r * feat_dim + c) =
                            vec<InT, 4>(*(const threadgroup float4*)(phase3_tile + v_idx * 4));
                    }
                    simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }
        }
    }
