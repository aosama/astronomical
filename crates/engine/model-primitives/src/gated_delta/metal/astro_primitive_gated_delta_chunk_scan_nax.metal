// Stage 2 (Inter-Chunk State Scan, `C = 64`, `DV_TILE = 16`, `execution_simdgroup`)
// of the 3-stage M5 NAX Flash Linear Attention Gated DeltaNet prefill (`Dk = 128`, `Dv = 128`).
//
// Why 1 simdgroup (32 threads) per `DV_TILE = 16` + scaling `V'` instead of `K`:
// 1. Running `execution_simdgroup` with `8,192 B` (`8 KiB`) SRAM allows 4
//    concurrent simdgroups per GPU core (zero `threadgroup_barrier`s across all
//    32 chunks at `T = 2,048`) while keeping `S` in FP32 registers (`64` regs/lane).
// 2. Pushing `to_end_c` onto the tiny `[64, 16]` `V'_c` tile instead of `[64, 128]`
//    `K_c` (`(diag(to_end_c) * V'_c)^T @ K_c`) eliminates `16 KiB` of SRAM and
//    lets NAX read `K_c` directly from strided `device keys` via `tensor_inline`.
//
// @header astro_primitive_matrix_unit_tensor_ops.h
// @input keys InT
// @input wy_keys InT
// @input wy_values InT
// @input chunk_to_end float
// @input chunk_whole_decay float
// @input recurrent_state float
// @input token_count int32_t scalar
// @output chunk_states InT
// @output corrected_values InT
// @output next_recurrent_state float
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
    constexpr int DV_TILE = 16;
    constexpr int THREAD_COUNT = 32;

    const int lane = int(thread_position_in_threadgroup.x);
    const int dv_tile_index = int(threadgroup_position_in_grid.x);
    const int value_head_index = int(threadgroup_position_in_grid.y);
    const int batch_index = int(threadgroup_position_in_grid.z);
    const int key_head_index = value_head_index / (Hv / Hk);
    const int dv_base = dv_tile_index * DV_TILE;
    const int chunk_count = token_count / CHUNK_SIZE;

    // 8,192 B total threadgroup SRAM (8 KiB -> 4 concurrent simdgroups per GPU core;
    // measured 607 us vs 777 us at 10 KiB / 3 simdgroups per core).
    threadgroup InT staged_state_bf16[DV_TILE * Dk];                // 4,096 B
    threadgroup InT staged_v_prime_scaled[CHUNK_SIZE * DV_TILE];    // 2,048 B
    threadgroup float ws_half_f32[HALF_CHUNK * DV_TILE];            // 2,048 B

    const size_t key_row_stride = (size_t)Hk * (size_t)Dk;
    const size_t key_head_base =
        ((size_t)batch_index * (size_t)token_count * (size_t)Hk + (size_t)key_head_index)
        * (size_t)Dk;
    const size_t head_chunk_base =
        ((size_t)batch_index * (size_t)Hv + (size_t)value_head_index) * (size_t)chunk_count;
    const size_t state_tile_offset =
        (((size_t)batch_index * (size_t)Hv + (size_t)value_head_index) * (size_t)Dv
            + (size_t)dv_base)
        * (size_t)Dk;

    tensor<threadgroup InT, dextents<int32_t, 2>, tensor_inline> staged_state_tensor(
        staged_state_bf16, dextents<int32_t, 2>(Dk, DV_TILE));
    tensor<threadgroup InT, dextents<int32_t, 2>, tensor_inline> staged_v_prime_scaled_tensor(
        staged_v_prime_scaled, dextents<int32_t, 2>(DV_TILE, CHUNK_SIZE));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> ws_half_f32_tensor(
        ws_half_f32, dextents<int32_t, 2>(DV_TILE, HALF_CHUNK));

    constexpr auto ws_half_descriptor = matmul2d_descriptor(
        HALF_CHUNK, DV_TILE, Dk, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto state_update_descriptor = matmul2d_descriptor(
        DV_TILE, Dk, CHUNK_SIZE, true, false, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<ws_half_descriptor, execution_simdgroup> ws_half_operation;
    matmul2d<state_update_descriptor, execution_simdgroup> state_update_operation;

    // 0. Load initial FP32 recurrent state `[16, 128]` into FP32 registers and
    //    BF16 SRAM snapshot.
    tensor<device float, dextents<int32_t, 2>, tensor_inline> initial_state_tensor(
        (device float*)recurrent_state + state_tile_offset, dextents<int32_t, 2>(Dk, DV_TILE));
    tensor<device InT, dextents<int32_t, 2>, tensor_inline> k_type_probe(
        (device InT*)keys + key_head_base,
        dextents<int32_t, 2>(Dk, CHUNK_SIZE),
        array<int32_t, 2>({1, int32_t(key_row_stride)}));
    auto state_tile = state_update_operation.template get_destination_cooperative_tensor<
        decltype(staged_v_prime_scaled_tensor), decltype(k_type_probe), float>();
    state_tile.load(initial_state_tensor);
    for (int vec_index = lane; vec_index < (DV_TILE * Dk) / 4; vec_index += THREAD_COUNT) {
        const float4 s_val =
            *(const device float4*)(recurrent_state + state_tile_offset + (size_t)(vec_index * 4));
        *(threadgroup vec<InT, 4>*)(staged_state_bf16 + vec_index * 4) = vec<InT, 4>(s_val);
    }
    simdgroup_barrier(metal::mem_flags::mem_threadgroup);

    for (int chunk_index = 0; chunk_index < chunk_count; ++chunk_index) {
        const size_t chunk_linear_index = head_chunk_base + (size_t)chunk_index;
        const int chunk_token_base = chunk_index * CHUNK_SIZE;
        const size_t to_end_chunk_base = chunk_linear_index * (size_t)CHUNK_SIZE;
        const size_t wy_keys_chunk_base = chunk_linear_index * (size_t)(CHUNK_SIZE * Dk);
        const size_t wy_values_chunk_base = chunk_linear_index * (size_t)(CHUNK_SIZE * Dv);

        // Emit incoming BF16 chunk state `H_c` for Stage 3.
        const size_t chunk_state_dst_base =
            (chunk_linear_index * (size_t)Dv + (size_t)dv_base) * (size_t)Dk;
        for (int vec_index = lane; vec_index < (DV_TILE * Dk) / 4; vec_index += THREAD_COUNT) {
            *(device vec<InT, 4>*)(chunk_states + chunk_state_dst_base + (size_t)(vec_index * 4)) =
                *(const threadgroup vec<InT, 4>*)(staged_state_bf16 + vec_index * 4);
        }

        // 1. Compute `V'_c = U_c - W_c @ S_c^T` in two 32-row halves (keeping SRAM
        //    at 8 KiB for 4 concurrent simdgroups/core), emitting unscaled `V'_c`
        //    to `corrected_values` and storing `to_end_c * V'_c` in `staged_v_prime_scaled`.
        for (int half_index = 0; half_index < 2; ++half_index) {
            const int half_row_base = half_index * HALF_CHUNK;
            tensor<device InT, dextents<int32_t, 2>, tensor_inline> wy_keys_half_tensor(
                (device InT*)wy_keys + wy_keys_chunk_base + (size_t)(half_row_base * Dk),
                dextents<int32_t, 2>(Dk, HALF_CHUNK));
            ws_half_operation.run(wy_keys_half_tensor, staged_state_tensor, ws_half_f32_tensor);
            simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (int vec_index = lane; vec_index < HALF_CHUNK * (DV_TILE / 4);
                 vec_index += THREAD_COUNT) {
                const int local_row = vec_index / (DV_TILE / 4);
                const int local_dv = (vec_index % (DV_TILE / 4)) * 4;
                const int chunk_row = half_row_base + local_row;
                const size_t value_offset = wy_values_chunk_base
                    + (size_t)chunk_row * (size_t)Dv + (size_t)(dv_base + local_dv);
                const vec<InT, 4> u_vec = *(const device vec<InT, 4>*)(wy_values + value_offset);
                const float4 ws_vec = *(const threadgroup float4*)(
                    ws_half_f32 + local_row * DV_TILE + local_dv);
                const float4 v_prime_f32 = float4(u_vec) - ws_vec;
                *(device vec<InT, 4>*)(corrected_values + value_offset) = vec<InT, 4>(v_prime_f32);
                const float to_end_val = chunk_to_end[to_end_chunk_base + (size_t)chunk_row];
                *(threadgroup vec<InT, 4>*)(
                    staged_v_prime_scaled + chunk_row * DV_TILE + local_dv) =
                    vec<InT, 4>(v_prime_f32 * to_end_val);
            }
            simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        // 2. Decay FP32 `state_tile` and accumulate `(to_end_c * V'_c)^T @ K_c`
        //    directly from strided `device keys` (zero `K` staging!).
        const float whole_decay = chunk_whole_decay[chunk_linear_index];
        #pragma unroll
        for (uint16_t element_index = 0; element_index < state_tile.get_capacity();
             ++element_index) {
            if (state_tile.is_valid_element(element_index)) {
                state_tile[element_index] *= whole_decay;
            }
        }
        tensor<device InT, dextents<int32_t, 2>, tensor_inline> key_chunk_tensor(
            (device InT*)keys + key_head_base + (size_t)chunk_token_base * key_row_stride,
            dextents<int32_t, 2>(Dk, CHUNK_SIZE),
            array<int32_t, 2>({1, int32_t(key_row_stride)}));
        state_update_operation.run(staged_v_prime_scaled_tensor, key_chunk_tensor, state_tile);

        if (chunk_index + 1 < chunk_count) {
            #pragma unroll
            for (uint16_t element_index = 0; element_index < state_tile.get_capacity();
                 ++element_index) {
                if (state_tile.is_valid_element(element_index)) {
                    const auto coord = state_tile.get_multidimensional_index(element_index);
                    staged_state_bf16[coord[1] * Dk + coord[0]] = InT(state_tile[element_index]);
                }
            }
            simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }

    // 3. Write final FP32 recurrent state `[16, 128]` to `next_recurrent_state`.
    tensor<device float, dextents<int32_t, 2>, tensor_inline> final_state_tensor(
        next_recurrent_state + state_tile_offset, dextents<int32_t, 2>(Dk, DV_TILE));
    state_tile.store(final_state_tensor);
