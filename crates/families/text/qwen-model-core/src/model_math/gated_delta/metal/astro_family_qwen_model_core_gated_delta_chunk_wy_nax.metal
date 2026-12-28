// Stage 1 (Chunkwise WY Factors, `C = 64`, 2 independent `execution_simdgroup`s)
// of the 3-stage M5 NAX Flash Linear Attention Gated DeltaNet prefill (`Dk = 128`, `Dv = 128`).
//
// Contract: `token_count` is a positive multiple of `CHUNK_SIZE = 64` (any
// `< 64`-token remainder is handled by the sequential kernel in Rust).
//
// Why 2 simdgroups (64 threads) per `(chunk, value_head)` using `execution_simdgroup`:
// 1. Total SRAM is `15,360 B` (`<= 16 KiB` -> 2 TGs / 4 simdgroups per GPU core).
// 2. Both simdgroups stay 100% active at every phase with only 2 barriers total:
//    - Phase 1: `sg 0` computes `KK_00` & inverts `T_00` while `sg 1` computes
//      `KK_11` & inverts `T_11` in registers (halving triangular-solve latency).
//    - Phase 2: `sg 0` computes `T_10 = (T_11 @ (-A_10)) @ T_00` while `sg 1`
//      already emits `W_top` and `U_top` (which only depend on `T_00`).
//    - Phase 3: `sg 0` computes `W_bot` while `sg 1` computes `U_bot` in FP32
//      registers (two `32 x 64` halves), eliminating device read-modify-write
//      and `mem_device` barriers completely.
//
// @header astro_primitive_matrix_unit_tensor_ops.h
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
// @compile-with InT=bfloat16_t Dk=128 Dv=128 Hk=16 Hv=32
// @compile-with InT=bfloat16_t Dk=128 Dv=128 Hk=16 Hv=48
// @compile-with InT=float16_t Dk=128 Dv=128 Hk=16 Hv=32
// @compile-with InT=float16_t Dk=128 Dv=128 Hk=16 Hv=48
// @contract qwen3_5_core::model_math::gated_delta::gated_delta_chunkwise_nax::tests
// @probe none, verified on GPU by prove_gated_delta_chunkwise_nax_kernels at model load

    constexpr int CHUNK_SIZE = 64;
    constexpr int HALF_CHUNK = 32;
    constexpr int HALF_DIM = Dk / 2;
    constexpr int SG_THREADS = 32;

    const int thread_index = int(thread_position_in_threadgroup.x);
    const int lane = int(thread_index_in_simdgroup);
    const ushort simdgroup = simdgroup_index_in_threadgroup;

    const int chunk_count = token_count / CHUNK_SIZE;
    const int combined_chunk_head = int(threadgroup_position_in_grid.y);
    const int chunk_index = combined_chunk_head % chunk_count;
    const int value_head_index = combined_chunk_head / chunk_count;
    const int batch_index = int(threadgroup_position_in_grid.z);
    const int key_head_index = value_head_index / (Hv / Hk);
    const int chunk_token_base = chunk_index * CHUNK_SIZE;

    // 15,360 B total threadgroup SRAM (`<= 16 KiB` -> >= 2 TGs per GPU core).
    threadgroup InT t_00[HALF_CHUNK * HALF_CHUNK];      // 2,048 B
    threadgroup InT t_11[HALF_CHUNK * HALF_CHUNK];      // 2,048 B
    threadgroup InT t_10[HALF_CHUNK * HALF_CHUNK];      // 2,048 B
    union SharedSgScratch8KB {
        float a_f32[2][HALF_CHUNK * HALF_CHUNK];        // 8,192 B (4 KiB per simdgroup)
        InT s_bf16[4][HALF_CHUNK * HALF_CHUNK];         // 8,192 B (2 x 2 KiB per simdgroup)
    };
    threadgroup SharedSgScratch8KB scratch;             // 8,192 B
    threadgroup float chunk_decays[CHUNK_SIZE];         // 256 B
    threadgroup float chunk_betas[CHUNK_SIZE];          // 256 B
    threadgroup float chunk_gammas[CHUNK_SIZE];         // 256 B
    threadgroup float half_scales[CHUNK_SIZE];          // 256 B: [0..31]=to_mid, [32..63]=gamma_bot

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

    // Load 64 decays and update_rates (1 element per thread across 64 threads).
    {
        const size_t rate_offset = rate_batch_base
            + (size_t)(chunk_token_base + thread_index) * (size_t)Hv + (size_t)value_head_index;
        chunk_decays[thread_index] = decays[rate_offset];
        chunk_betas[thread_index] = update_rates[rate_offset];
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    tensor<device InT, dextents<int32_t, 2>, tensor_inline> k_top_device(
        (device InT*)keys + key_head_base + (size_t)chunk_token_base * key_row_stride,
        dextents<int32_t, 2>(Dk, HALF_CHUNK),
        array<int32_t, 2>({1, int32_t(key_row_stride)}));
    tensor<device InT, dextents<int32_t, 2>, tensor_inline> k_bot_device(
        (device InT*)keys + key_head_base
            + (size_t)(chunk_token_base + HALF_CHUNK) * key_row_stride,
        dextents<int32_t, 2>(Dk, HALF_CHUNK),
        array<int32_t, 2>({1, int32_t(key_row_stride)}));
    tensor<device InT, dextents<int32_t, 2>, tensor_inline> v_top_device(
        (device InT*)values + value_head_base + (size_t)chunk_token_base * value_row_stride,
        dextents<int32_t, 2>(Dv, HALF_CHUNK),
        array<int32_t, 2>({1, int32_t(value_row_stride)}));

    constexpr auto gram_descriptor = matmul2d_descriptor(
        HALF_CHUNK, HALF_CHUNK, Dk, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto tri_descriptor = matmul2d_descriptor(
        HALF_CHUNK, HALF_CHUNK, HALF_CHUNK, false, false, true,
        matmul2d_descriptor::mode::multiply);
    constexpr auto wy_top_descriptor = matmul2d_descriptor(
        HALF_CHUNK, Dk, HALF_CHUNK, false, false, true, matmul2d_descriptor::mode::multiply);
    constexpr auto wy_half_mul_descriptor = matmul2d_descriptor(
        HALF_CHUNK, HALF_DIM, HALF_CHUNK, false, false, true, matmul2d_descriptor::mode::multiply);
    constexpr auto wy_half_acc_descriptor = matmul2d_descriptor(
        HALF_CHUNK, HALF_DIM, HALF_CHUNK, false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<gram_descriptor, execution_simdgroup> gram_operation;
    matmul2d<tri_descriptor, execution_simdgroup> tri_operation;
    matmul2d<wy_top_descriptor, execution_simdgroup> wy_top_operation;
    matmul2d<wy_half_mul_descriptor, execution_simdgroup> wy_half_mul_operation;
    matmul2d<wy_half_acc_descriptor, execution_simdgroup> wy_half_acc_operation;

    // Phase 1 (Parallel): `sg 0` computes `T_00`, `sg 1` computes `T_11`.
    {
        const bool is_bottom = simdgroup == 1u;
        const int half_token_base = is_bottom ? HALF_CHUNK : 0;
        threadgroup float* my_a = scratch.a_f32[simdgroup];
        threadgroup InT* my_t = is_bottom ? t_11 : t_00;
        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> my_a_tensor(
            my_a, dextents<int32_t, 2>(HALF_CHUNK, HALF_CHUNK));
        if (!is_bottom) {
            gram_operation.run(k_top_device, k_top_device, my_a_tensor);
        } else {
            gram_operation.run(k_bot_device, k_bot_device, my_a_tensor);
        }
        simdgroup_barrier(metal::mem_flags::mem_threadgroup);

        const int row = lane;
        const float row_beta = chunk_betas[half_token_base + row];
        float running_product = 1.0f;
        for (int col = row; col < HALF_CHUNK; ++col) {
            my_a[row * HALF_CHUNK + col] = 0.0f;
        }
        // Store negated strictly lower-triangular entries (-A_{row, col}) directly so both the
        // 8x8 scalar-register diagonal solver and simdgroup_float8x8 block merges read -A in place.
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

        // Stack-free blocked triangular inversion (#3574, arXiv:2605.21325):
        // Step 1: 4-way parallel 8x8 diagonal blocks in explicit scalar registers (0 stack allocas,
        // 28 unrolled FMAs across all 32 lanes instead of 496 divergent stack-spilled loop steps).
        {
            const int diag_block = lane >> 3;
            const int local_col = lane & 7;
            const int block_base = diag_block * 8;
            const threadgroup float* diag_ptr = my_a + block_base * HALF_CHUNK + block_base;

            const float t0 = (local_col == 0) ? 1.0f : 0.0f;
            const float t1 = (local_col == 1) ? 1.0f
                : ((local_col < 1) ? (diag_ptr[1 * HALF_CHUNK + 0] * t0) : 0.0f);
            const float t2 = (local_col == 2) ? 1.0f : ((local_col < 2)
                ? metal::fma(diag_ptr[2 * HALF_CHUNK + 1], t1, diag_ptr[2 * HALF_CHUNK + 0] * t0)
                : 0.0f);
            const float t3 = (local_col == 3) ? 1.0f : ((local_col < 3)
                ? metal::fma(diag_ptr[3 * HALF_CHUNK + 2], t2,
                  metal::fma(diag_ptr[3 * HALF_CHUNK + 1], t1, diag_ptr[3 * HALF_CHUNK + 0] * t0))
                : 0.0f);
            const float t4 = (local_col == 4) ? 1.0f : ((local_col < 4)
                ? metal::fma(diag_ptr[4 * HALF_CHUNK + 3], t3,
                  metal::fma(diag_ptr[4 * HALF_CHUNK + 2], t2,
                  metal::fma(diag_ptr[4 * HALF_CHUNK + 1], t1, diag_ptr[4 * HALF_CHUNK + 0] * t0)))
                : 0.0f);
            const float t5 = (local_col == 5) ? 1.0f : ((local_col < 5)
                ? metal::fma(diag_ptr[5 * HALF_CHUNK + 4], t4,
                  metal::fma(diag_ptr[5 * HALF_CHUNK + 3], t3,
                  metal::fma(diag_ptr[5 * HALF_CHUNK + 2], t2,
                  metal::fma(diag_ptr[5 * HALF_CHUNK + 1], t1, diag_ptr[5 * HALF_CHUNK + 0] * t0))))
                : 0.0f);
            const float t6 = (local_col == 6) ? 1.0f : ((local_col < 6)
                ? metal::fma(diag_ptr[6 * HALF_CHUNK + 5], t5,
                  metal::fma(diag_ptr[6 * HALF_CHUNK + 4], t4,
                  metal::fma(diag_ptr[6 * HALF_CHUNK + 3], t3,
                  metal::fma(diag_ptr[6 * HALF_CHUNK + 2], t2,
                  metal::fma(diag_ptr[6 * HALF_CHUNK + 1], t1, diag_ptr[6 * HALF_CHUNK + 0] * t0)))))
                : 0.0f);
            const float t7 = (local_col == 7) ? 1.0f : (
                  metal::fma(diag_ptr[7 * HALF_CHUNK + 6], t6,
                  metal::fma(diag_ptr[7 * HALF_CHUNK + 5], t5,
                  metal::fma(diag_ptr[7 * HALF_CHUNK + 4], t4,
                  metal::fma(diag_ptr[7 * HALF_CHUNK + 3], t3,
                  metal::fma(diag_ptr[7 * HALF_CHUNK + 2], t2,
                  metal::fma(diag_ptr[7 * HALF_CHUNK + 1], t1, diag_ptr[7 * HALF_CHUNK + 0] * t0)))))));
            simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            threadgroup float* diag_out = my_a + block_base * HALF_CHUNK + block_base + local_col;
            diag_out[0 * HALF_CHUNK] = t0;
            diag_out[1 * HALF_CHUNK] = t1;
            diag_out[2 * HALF_CHUNK] = t2;
            diag_out[3 * HALF_CHUNK] = t3;
            diag_out[4 * HALF_CHUNK] = t4;
            diag_out[5 * HALF_CHUNK] = t5;
            diag_out[6 * HALF_CHUNK] = t6;
            diag_out[7 * HALF_CHUNK] = t7;
        }
        simdgroup_barrier(metal::mem_flags::mem_threadgroup);

        // Step 2 & 3: Block-causal 8 -> 16 -> 32 merges on hardware simdgroup_float8x8 matrix units.
        // Keeping L_0 = [[d0, 0], [t10, d1]] and L_1 = [[d2, 0], [t32, d3]] live in simdgroup
        // registers avoids intermediate SRAM round-trips and barriers between the 16 and 32 merges.
        {
            metal::simdgroup_float8x8 d0, d1, d2, d3, sub_a, prod_tmp, t10_blk, t32_blk;
            metal::simdgroup_load(d0, my_a + 0 * HALF_CHUNK + 0, HALF_CHUNK);
            metal::simdgroup_load(d1, my_a + 8 * HALF_CHUNK + 8, HALF_CHUNK);
            metal::simdgroup_load(sub_a, my_a + 8 * HALF_CHUNK + 0, HALF_CHUNK);
            metal::simdgroup_multiply(prod_tmp, d1, sub_a);
            metal::simdgroup_multiply(t10_blk, prod_tmp, d0);
            metal::simdgroup_store(t10_blk, my_a + 8 * HALF_CHUNK + 0, HALF_CHUNK);

            metal::simdgroup_load(d2, my_a + 16 * HALF_CHUNK + 16, HALF_CHUNK);
            metal::simdgroup_load(d3, my_a + 24 * HALF_CHUNK + 24, HALF_CHUNK);
            metal::simdgroup_load(sub_a, my_a + 24 * HALF_CHUNK + 16, HALF_CHUNK);
            metal::simdgroup_multiply(prod_tmp, d3, sub_a);
            metal::simdgroup_multiply(t32_blk, prod_tmp, d2);
            metal::simdgroup_store(t32_blk, my_a + 24 * HALF_CHUNK + 16, HALF_CHUNK);

            metal::simdgroup_float8x8 n00, n01, n10, n11, m00, m01, m10, m11;
            metal::simdgroup_load(n00, my_a + 16 * HALF_CHUNK + 0, HALF_CHUNK);
            metal::simdgroup_load(n01, my_a + 16 * HALF_CHUNK + 8, HALF_CHUNK);
            metal::simdgroup_load(n10, my_a + 24 * HALF_CHUNK + 0, HALF_CHUNK);
            metal::simdgroup_load(n11, my_a + 24 * HALF_CHUNK + 8, HALF_CHUNK);

            metal::simdgroup_multiply(m00, d2, n00);
            metal::simdgroup_multiply(m01, d2, n01);
            metal::simdgroup_multiply(m10, d3, n10);
            metal::simdgroup_multiply_accumulate(m10, t32_blk, n00, m10);
            metal::simdgroup_multiply(m11, d3, n11);
            metal::simdgroup_multiply_accumulate(m11, t32_blk, n01, m11);

            metal::simdgroup_multiply(prod_tmp, m00, d0);
            metal::simdgroup_multiply_accumulate(prod_tmp, m01, t10_blk, prod_tmp);
            metal::simdgroup_store(prod_tmp, my_a + 16 * HALF_CHUNK + 0, HALF_CHUNK);

            metal::simdgroup_multiply(prod_tmp, m01, d1);
            metal::simdgroup_store(prod_tmp, my_a + 16 * HALF_CHUNK + 8, HALF_CHUNK);

            metal::simdgroup_multiply(prod_tmp, m10, d0);
            metal::simdgroup_multiply_accumulate(prod_tmp, m11, t10_blk, prod_tmp);
            metal::simdgroup_store(prod_tmp, my_a + 24 * HALF_CHUNK + 0, HALF_CHUNK);

            metal::simdgroup_multiply(prod_tmp, m11, d1);
            metal::simdgroup_store(prod_tmp, my_a + 24 * HALF_CHUNK + 8, HALF_CHUNK);
        }
        simdgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (int flat = lane; flat < HALF_CHUNK * HALF_CHUNK; flat += SG_THREADS) {
            my_t[flat] = InT(my_a[flat]);
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    // Phase 2 (Parallel):
    //   - `sg 0` computes `T_10 = (T_11 @ (-A_10)) @ T_00` and emits chunk decay vectors.
    //   - `sg 1` emits `W_top = (T_00 * beta * gamma) @ K_top` and `U_top = (T_00 * beta) @ V_top`.
    const size_t wy_key_chunk_base = chunk_linear_index * (size_t)(CHUNK_SIZE * Dk);
    const size_t wy_val_chunk_base = chunk_linear_index * (size_t)(CHUNK_SIZE * Dv);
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

        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> a_10_f32_tensor(
            scratch.a_f32[0], dextents<int32_t, 2>(HALF_CHUNK, HALF_CHUNK));
        gram_operation.run(k_bot_device, k_top_device, a_10_f32_tensor);
        simdgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (int flat = lane; flat < HALF_CHUNK * HALF_CHUNK; flat += SG_THREADS) {
            const int row_index = flat / HALF_CHUNK;
            const int col_index = flat % HALF_CHUNK;
            t_10[flat] = InT(-(chunk_betas[HALF_CHUNK + row_index]
                * half_scales[HALF_CHUNK + row_index] * half_scales[col_index]
                * scratch.a_f32[0][flat]));
        }
        simdgroup_barrier(metal::mem_flags::mem_threadgroup);

        tensor<threadgroup InT, dextents<int32_t, 2>, tensor_inline> t_00_tensor(
            t_00, dextents<int32_t, 2>(HALF_CHUNK, HALF_CHUNK));
        tensor<threadgroup InT, dextents<int32_t, 2>, tensor_inline> t_11_tensor(
            t_11, dextents<int32_t, 2>(HALF_CHUNK, HALF_CHUNK));
        tensor<threadgroup InT, dextents<int32_t, 2>, tensor_inline> t_10_tensor(
            t_10, dextents<int32_t, 2>(HALF_CHUNK, HALF_CHUNK));
        tensor<threadgroup InT, dextents<int32_t, 2>, tensor_inline> intermediate_t10_tensor(
            scratch.s_bf16[0], dextents<int32_t, 2>(HALF_CHUNK, HALF_CHUNK));
        tri_operation.run(t_11_tensor, t_10_tensor, intermediate_t10_tensor);
        simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        tri_operation.run(intermediate_t10_tensor, t_00_tensor, t_10_tensor);
    } else {
        tensor<threadgroup InT, dextents<int32_t, 2>, tensor_inline> s_k_tensor(
            scratch.s_bf16[2], dextents<int32_t, 2>(HALF_CHUNK, HALF_CHUNK));
        tensor<threadgroup InT, dextents<int32_t, 2>, tensor_inline> s_v_tensor(
            scratch.s_bf16[3], dextents<int32_t, 2>(HALF_CHUNK, HALF_CHUNK));
        for (int flat = lane; flat < HALF_CHUNK * HALF_CHUNK; flat += SG_THREADS) {
            const int c = flat % HALF_CHUNK;
            const float t_val = float(t_00[flat]);
            const float b_val = chunk_betas[c];
            scratch.s_bf16[2][flat] = InT(t_val * b_val * chunk_gammas[c]);
            scratch.s_bf16[3][flat] = InT(t_val * b_val);
        }
        simdgroup_barrier(metal::mem_flags::mem_threadgroup);

        tensor<device InT, dextents<int32_t, 2>, tensor_inline> wy_keys_top_tensor(
            wy_keys + wy_key_chunk_base, dextents<int32_t, 2>(Dk, HALF_CHUNK));
        tensor<device InT, dextents<int32_t, 2>, tensor_inline> wy_values_top_tensor(
            wy_values + wy_val_chunk_base, dextents<int32_t, 2>(Dv, HALF_CHUNK));
        wy_top_operation.run(s_k_tensor, k_top_device, wy_keys_top_tensor);
        wy_top_operation.run(s_v_tensor, v_top_device, wy_values_top_tensor);
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    // Phase 3 (Parallel, zero `mem_device` barriers):
    //   - `sg 0` computes `W_bot = (T_10 * bg) @ K_top + (T_11 * bg) @ K_bot` in registers.
    //   - `sg 1` computes `U_bot = (T_10 * b) @ V_top + (T_11 * b) @ V_bot` in registers.
    {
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

        tensor<threadgroup InT, dextents<int32_t, 2>, tensor_inline> s10_tensor(
            my_s10, dextents<int32_t, 2>(HALF_CHUNK, HALF_CHUNK));
        tensor<threadgroup InT, dextents<int32_t, 2>, tensor_inline> s11_tensor(
            my_s11, dextents<int32_t, 2>(HALF_CHUNK, HALF_CHUNK));
        const device InT* src_base = is_values
            ? (values + value_head_base)
            : (keys + key_head_base);
        const size_t src_stride = is_values ? value_row_stride : key_row_stride;
        device InT* dst_bot = is_values
            ? (wy_values + wy_val_chunk_base + (size_t)(HALF_CHUNK * Dv))
            : (wy_keys + wy_key_chunk_base + (size_t)(HALF_CHUNK * Dk));

        const int dst_feature_stride = is_values ? Dv : Dk;
        for (int col_half = 0; col_half < 2; ++col_half) {
            const int col_base = col_half * HALF_DIM;
            tensor<device InT, dextents<int32_t, 2>, tensor_inline> top_slice(
                (device InT*)src_base + (size_t)chunk_token_base * src_stride + (size_t)col_base,
                dextents<int32_t, 2>(HALF_DIM, HALF_CHUNK),
                array<int32_t, 2>({1, int32_t(src_stride)}));
            tensor<device InT, dextents<int32_t, 2>, tensor_inline> bot_slice(
                (device InT*)src_base
                    + (size_t)(chunk_token_base + HALF_CHUNK) * src_stride + (size_t)col_base,
                dextents<int32_t, 2>(HALF_DIM, HALF_CHUNK),
                array<int32_t, 2>({1, int32_t(src_stride)}));
            auto bot_tile = wy_half_mul_operation.template get_destination_cooperative_tensor<
                decltype(s10_tensor), decltype(top_slice), float>();
            wy_half_mul_operation.run(s10_tensor, top_slice, bot_tile);
            wy_half_acc_operation.run(s11_tensor, bot_slice, bot_tile);
            #pragma unroll
            for (uint16_t element_index = 0; element_index < bot_tile.get_capacity();
                 ++element_index) {
                if (bot_tile.is_valid_element(element_index)) {
                    const auto coord = bot_tile.get_multidimensional_index(element_index);
                    dst_bot[int(coord[1]) * dst_feature_stride + col_base + int(coord[0])] =
                        InT(bot_tile[element_index]);
                }
            }
        }
    }
