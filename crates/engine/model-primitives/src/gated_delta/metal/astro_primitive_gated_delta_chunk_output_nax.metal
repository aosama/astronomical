// Stage 3 (100%-Parallel Chunk Output, `C = 64`, `execution_simdgroup`) of the
// 3-stage M5 NAX Flash Linear Attention Gated DeltaNet prefill (`Dk = 128`, `Dv = 128`).
//
// Why 1 simdgroup (32 threads) per 16-row sub-chunk with strided device tensors:
// 1. Passing `execution_simdgroup` instead of `execution_simdgroups<4>` removes
//    all inter-simdgroup barriers inside `matmul2d` and keeps each threadgroup's
//    SRAM at `4,864 B` (`4.75 KiB`), enabling high concurrent simdgroup
//    occupancy on M5 GPU cores.
// 2. Strided `tensor_inline` views (`array<int32_t, 2>({1, key_row_stride})`)
//    let NAX read `Q`, `K`, `H_c`, and `V'_c` directly from device/L2 without
//    staging tiles in threadgroup memory, and each 16-row sub-chunk only
//    evaluates its causal `kb <= row_block` blocks (1..4 blocks, 2.5 average).
//
// @header astro_primitive_matrix_unit_tensor_ops.h
// @input queries InT
// @input keys InT
// @input decays float
// @input chunk_states InT
// @input corrected_values InT
// @input chunk_gamma float
// @input token_count int32_t scalar
// @output outputs InT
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
    constexpr int ROW_BLOCK_SIZE = 16;
    constexpr int THREAD_COUNT = 32;

    const int lane = int(thread_position_in_threadgroup.x);
    const int row_block = int(threadgroup_position_in_grid.x);
    const int combined_chunk_head = int(threadgroup_position_in_grid.y);
    const int batch_index = int(threadgroup_position_in_grid.z);

    const int chunk_count = token_count / CHUNK_SIZE;
    const int chunk_index = combined_chunk_head % chunk_count;
    const int value_head_index = combined_chunk_head / chunk_count;
    const int key_head_index = value_head_index / (Hv / Hk);
    const int chunk_token_base = chunk_index * CHUNK_SIZE;
    const int row_base = row_block * ROW_BLOCK_SIZE;

    // 4,928 B total threadgroup SRAM (4.81 KiB -> max simdgroup occupancy).
    union SharedDecayOrOutput {
        float decay_rows[ROW_BLOCK_SIZE * CHUNK_SIZE]; // 4,096 B
        InT out_bf16[ROW_BLOCK_SIZE * Dv];             // 4,096 B
    };
    threadgroup SharedDecayOrOutput shared_4kb;
    threadgroup InT p_bf16[ROW_BLOCK_SIZE * ROW_BLOCK_SIZE]; // 512 B
    threadgroup float chunk_decays[CHUNK_SIZE];              // 256 B
    threadgroup float row_gammas[ROW_BLOCK_SIZE];            // 64 B

    const size_t key_row_stride = (size_t)Hk * (size_t)Dk;
    const size_t output_row_stride = (size_t)Hv * (size_t)Dv;
    const size_t key_head_base =
        ((size_t)batch_index * (size_t)token_count * (size_t)Hk + (size_t)key_head_index)
        * (size_t)Dk;
    const size_t output_head_base =
        ((size_t)batch_index * (size_t)token_count * (size_t)Hv + (size_t)value_head_index)
        * (size_t)Dv;
    const size_t rate_batch_base = (size_t)batch_index * (size_t)token_count * (size_t)Hv;
    const size_t chunk_linear_index =
        ((size_t)batch_index * (size_t)Hv + (size_t)value_head_index) * (size_t)chunk_count
        + (size_t)chunk_index;
    const size_t gamma_chunk_base = chunk_linear_index * (size_t)CHUNK_SIZE;
    const size_t chunk_state_base = chunk_linear_index * (size_t)(Dv * Dk);
    const size_t v_prime_chunk_base = chunk_linear_index * (size_t)(CHUNK_SIZE * Dv);

    // 1. Load 64 decays and compute exact causal multiplicative decays for this
    //    simdgroup's 16 rows (`row_base .. row_base + 15`) with zero `log`/`exp`.
    for (int i = lane; i < CHUNK_SIZE; i += THREAD_COUNT) {
        chunk_decays[i] = decays[rate_batch_base
            + (size_t)(chunk_token_base + i) * (size_t)Hv + (size_t)value_head_index];
    }
    simdgroup_barrier(metal::mem_flags::mem_threadgroup);

    if (lane < ROW_BLOCK_SIZE) {
        row_gammas[lane] = chunk_gamma[gamma_chunk_base + (size_t)(row_base + lane)];
        const int local_row = lane;
        const int chunk_row = row_base + local_row;
        float running_product = 1.0f;
        shared_4kb.decay_rows[local_row * CHUNK_SIZE + chunk_row] = 1.0f;
        for (int col = chunk_row + 1; col < CHUNK_SIZE; ++col) {
            shared_4kb.decay_rows[local_row * CHUNK_SIZE + col] = 0.0f;
        }
        for (int col = chunk_row - 1; col >= 0; --col) {
            running_product *= chunk_decays[col + 1];
            shared_4kb.decay_rows[local_row * CHUNK_SIZE + col] = running_product;
        }
    }
    simdgroup_barrier(metal::mem_flags::mem_threadgroup);

    // 2. Inter-chunk contribution: `out_tile = gamma * (Q_s @ H_c^T)` directly
    //    from strided device `queries` and contiguous `chunk_states`.
    tensor<device InT, dextents<int32_t, 2>, tensor_inline> query_rows_tensor(
        (device InT*)queries + key_head_base
            + (size_t)(chunk_token_base + row_base) * key_row_stride,
        dextents<int32_t, 2>(Dk, ROW_BLOCK_SIZE),
        array<int32_t, 2>({1, int32_t(key_row_stride)}));
    tensor<device InT, dextents<int32_t, 2>, tensor_inline> chunk_state_tensor(
        (device InT*)chunk_states + chunk_state_base,
        dextents<int32_t, 2>(Dk, Dv));

    constexpr auto qh_descriptor = matmul2d_descriptor(
        ROW_BLOCK_SIZE, Dv, Dk, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto qk_descriptor = matmul2d_descriptor(
        ROW_BLOCK_SIZE, ROW_BLOCK_SIZE, Dk, false, true, true,
        matmul2d_descriptor::mode::multiply);
    constexpr auto pv_descriptor = matmul2d_descriptor(
        ROW_BLOCK_SIZE, Dv, ROW_BLOCK_SIZE, false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qh_descriptor, execution_simdgroup> qh_operation;
    matmul2d<qk_descriptor, execution_simdgroup> qk_operation;
    matmul2d<pv_descriptor, execution_simdgroup> pv_operation;

    auto out_tile = qh_operation.template get_destination_cooperative_tensor<
        decltype(query_rows_tensor), decltype(chunk_state_tensor), float>();
    qh_operation.run(query_rows_tensor, chunk_state_tensor, out_tile);

    #pragma unroll
    for (uint16_t element_index = 0; element_index < out_tile.get_capacity();
         ++element_index) {
        if (out_tile.is_valid_element(element_index)) {
            const auto coord = out_tile.get_multidimensional_index(element_index);
            out_tile[element_index] *= row_gammas[int(coord[1])];
        }
    }

    // 3. Intra-chunk causal blocks `kb = 0 .. row_block`:
    //    `P_kb = (Q_s @ K_kb^T) * D[s, kb]`, `out_tile += P_kb @ V'_kb`.
    tensor<threadgroup InT, dextents<int32_t, 2>, tensor_inline> p_bf16_tensor(
        p_bf16, dextents<int32_t, 2>(ROW_BLOCK_SIZE, ROW_BLOCK_SIZE));
    for (int key_block = 0; key_block <= row_block; ++key_block) {
        const int key_col_base = key_block * ROW_BLOCK_SIZE;
        tensor<device InT, dextents<int32_t, 2>, tensor_inline> key_rows_tensor(
            (device InT*)keys + key_head_base
                + (size_t)(chunk_token_base + key_col_base) * key_row_stride,
            dextents<int32_t, 2>(Dk, ROW_BLOCK_SIZE),
            array<int32_t, 2>({1, int32_t(key_row_stride)}));
        auto p_tile = qk_operation.template get_destination_cooperative_tensor<
            decltype(query_rows_tensor), decltype(key_rows_tensor), float>();
        qk_operation.run(query_rows_tensor, key_rows_tensor, p_tile);

        #pragma unroll
        for (uint16_t element_index = 0; element_index < p_tile.get_capacity();
             ++element_index) {
            if (p_tile.is_valid_element(element_index)) {
                const auto coord = p_tile.get_multidimensional_index(element_index);
                const int local_col = int(coord[0]);
                const int local_row = int(coord[1]);
                const float decay_factor =
                    shared_4kb.decay_rows[local_row * CHUNK_SIZE + key_col_base + local_col];
                p_bf16[local_row * ROW_BLOCK_SIZE + local_col] =
                    InT(p_tile[element_index] * decay_factor);
            }
        }
        simdgroup_barrier(metal::mem_flags::mem_threadgroup);

        tensor<device InT, dextents<int32_t, 2>, tensor_inline> v_prime_rows_tensor(
            (device InT*)corrected_values + v_prime_chunk_base
                + (size_t)key_col_base * (size_t)Dv,
            dextents<int32_t, 2>(Dv, ROW_BLOCK_SIZE));
        pv_operation.run(p_bf16_tensor, v_prime_rows_tensor, out_tile);
        simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    // 4. Write `out_tile` (`16 x 128`) via 4 KiB BF16 SRAM with coalesced vec4 stores.
    #pragma unroll
    for (uint16_t element_index = 0; element_index < out_tile.get_capacity();
         ++element_index) {
        if (out_tile.is_valid_element(element_index)) {
            const auto coord = out_tile.get_multidimensional_index(element_index);
            shared_4kb.out_bf16[int(coord[1]) * Dv + int(coord[0])] = InT(out_tile[element_index]);
        }
    }
    simdgroup_barrier(metal::mem_flags::mem_threadgroup);

    for (int vec_index = lane; vec_index < ROW_BLOCK_SIZE * (Dv / 4); vec_index += THREAD_COUNT) {
        const int local_row = vec_index / (Dv / 4);
        const int col = (vec_index % (Dv / 4)) * 4;
        const size_t dst_offset = output_head_base
            + (size_t)(chunk_token_base + row_base + local_row) * output_row_stride
            + (size_t)col;
        *(device vec<InT, 4>*)(outputs + dst_offset) =
            *(const threadgroup vec<InT, 4>*)(shared_4kb.out_bf16 + local_row * Dv + col);
    }
